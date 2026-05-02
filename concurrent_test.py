#!/usr/bin/env python3
"""
FunASR 多路并发压测与热词干扰安全隔离测试脚本
"""

import asyncio
import json
import wave
import time
import os
import argparse
import threading
from datetime import datetime
from typing import Dict, List, Optional, Any
import psutil

try:
    import websockets
except ImportError:
    print("请安装 websockets: pip install websockets")
    exit(1)

try:
    import psutil
except ImportError:
    print("请安装 psutil: pip install psutil")
    exit(1)


class SystemMonitor:
    """系统资源监控器"""
    
    def __init__(self):
        self.cpu_percent_history: List[float] = []
        self.memory_percent_history: List[float] = []
        self._monitoring = False
        self._monitor_thread: Optional[threading.Thread] = None
    
    def start(self):
        self._monitoring = True
        self._monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._monitor_thread.start()
    
    def stop(self):
        self._monitoring = False
        if self._monitor_thread:
            self._monitor_thread.join(timeout=2.0)
    
    def _monitor_loop(self):
        while self._monitoring:
            try:
                cpu = psutil.cpu_percent(interval=0.5)
                memory = psutil.virtual_memory().percent
                self.cpu_percent_history.append(cpu)
                self.memory_percent_history.append(memory)
            except Exception as e:
                print(f"监控错误: {e}")
                time.sleep(0.5)
    
    def get_stats(self) -> Dict[str, float]:
        if not self.cpu_percent_history:
            return {"cpu_avg": 0.0, "cpu_max": 0.0, "memory_avg": 0.0, "memory_max": 0.0}
        
        return {
            "cpu_avg": sum(self.cpu_percent_history) / len(self.cpu_percent_history),
            "cpu_max": max(self.cpu_percent_history),
            "memory_avg": sum(self.memory_percent_history) / len(self.memory_percent_history),
            "memory_max": max(self.memory_percent_history)
        }
    
    def reset(self):
        self.cpu_percent_history = []
        self.memory_percent_history = []


class ClientConfig:
    """客户端配置"""
    
    def __init__(self, client_id: int, audio_path: str, hotwords: Dict[str, int], 
                 expected_hotword: str, forbidden_hotword: str):
        self.client_id = client_id
        self.audio_path = audio_path
        self.hotwords = hotwords
        self.expected_hotword = expected_hotword
        self.forbidden_hotword = forbidden_hotword


class RecognitionResult:
    """识别结果"""
    
    def __init__(self, client_id: int, run_id: int):
        self.client_id = client_id
        self.run_id = run_id
        self.text: str = ""
        self.raw_response: List[Dict[str, Any]] = []
        self.success: bool = False
        self.error: Optional[str] = None
        self.latency_ms: float = 0.0
        self.has_expected_hotword: bool = False
        self.has_forbidden_hotword: bool = False


class HotwordInterferenceTest:
    """热词干扰测试主类"""
    
    def __init__(self, server_uri: str, num_runs: int = 10, chunk_interval: int = 10):
        self.server_uri = server_uri
        self.num_runs = num_runs
        self.chunk_interval = chunk_interval
        self.chunk_size = [5, 10, 5]
        self.results: List[RecognitionResult] = []
        self.monitor = SystemMonitor()
    
    def _read_wav_file(self, file_path: str) -> bytes:
        """读取 WAV 文件，返回音频数据（去除头信息）"""
        with wave.open(file_path, 'rb') as wf:
            frames = wf.readframes(wf.getnframes())
            return frames
    
    def _calculate_chunk_params(self, audio_bytes: bytes, sample_rate: int = 16000) -> tuple:
        """计算音频分块参数"""
        stride = int(60 * self.chunk_size[1] / self.chunk_interval / 1000 * sample_rate * 2)
        chunk_num = (len(audio_bytes) - 1) // stride + 1
        return stride, chunk_num
    
    async def _send_recognition(self, websocket, client_config: ClientConfig, 
                                 audio_bytes: bytes) -> RecognitionResult:
        """发送识别请求并获取结果"""
        result = RecognitionResult(client_config.client_id, 0)
        start_time = time.time()
        
        try:
            hotwords_json = json.dumps(client_config.hotwords, ensure_ascii=False)
            
            first_message = {
                "mode": "offline",
                "wav_name": f"client_{client_config.client_id}",
                "wav_format": "pcm",
                "is_speaking": True,
                "hotwords": hotwords_json,
                "itn": True
            }
            
            await websocket.send(json.dumps(first_message, ensure_ascii=False))
            
            stride, chunk_num = self._calculate_chunk_params(audio_bytes)
            
            for i in range(chunk_num):
                beg = i * stride
                if i == chunk_num - 1:
                    data = audio_bytes[beg:]
                else:
                    data = audio_bytes[beg:beg + stride]
                
                await websocket.send(data)
                
                if i == chunk_num - 1:
                    end_msg = {"is_speaking": False}
                    await websocket.send(json.dumps(end_msg))
                
                await asyncio.sleep(0.001)
            
            full_text = ""
            raw_responses = []
            
            while True:
                try:
                    message = await asyncio.wait_for(websocket.recv(), timeout=30.0)
                    
                    if isinstance(message, bytes):
                        continue
                    
                    try:
                        response = json.loads(message)
                        raw_responses.append(response)
                        
                        if "text" in response:
                            full_text += response["text"]
                        
                        if response.get("is_final", False) or response.get("mode") == "offline":
                            result.success = True
                            break
                    except json.JSONDecodeError:
                        continue
                        
                except asyncio.TimeoutError:
                    result.error = "接收结果超时"
                    break
        
        except Exception as e:
            result.error = str(e)
            result.success = False
        
        result.latency_ms = (time.time() - start_time) * 1000
        result.text = full_text
        result.raw_response = raw_responses
        
        result.has_expected_hotword = client_config.expected_hotword in full_text
        result.has_forbidden_hotword = client_config.forbidden_hotword in full_text
        
        return result
    
    async def _run_single_client(self, client_config: ClientConfig, run_id: int) -> RecognitionResult:
        """运行单个客户端识别"""
        try:
            audio_bytes = self._read_wav_file(client_config.audio_path)
            
            async with websockets.connect(
                self.server_uri,
                ping_interval=None,
                close_timeout=10
            ) as websocket:
                result = await self._send_recognition(websocket, client_config, audio_bytes)
                result.run_id = run_id
                return result
                
        except Exception as e:
            result = RecognitionResult(client_config.client_id, run_id)
            result.error = f"连接错误: {str(e)}"
            result.success = False
            return result
    
    async def _run_single_iteration(self, client_configs: List[ClientConfig], run_id: int) -> List[RecognitionResult]:
        """运行单次迭代（8路并发）"""
        tasks = []
        for config in client_configs:
            task = self._run_single_client(config, run_id)
            tasks.append(task)
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                error_result = RecognitionResult(client_configs[i].client_id, run_id)
                error_result.error = str(result)
                error_result.success = False
                processed_results.append(error_result)
            else:
                processed_results.append(result)
        
        return processed_results
    
    def _setup_client_configs(self, audio_dir: str) -> List[ClientConfig]:
        """设置客户端配置"""
        client_configs = []
        
        ali_hotwords = {"阿里云": 4}
        tencent_hotwords = {"腾讯云": 4}
        
        for i in range(1, 5):
            audio_path = os.path.join(audio_dir, f"A{i}.wav")
            if not os.path.exists(audio_path):
                print(f"警告: 音频文件不存在: {audio_path}")
            config = ClientConfig(
                client_id=i,
                audio_path=audio_path,
                hotwords=ali_hotwords,
                expected_hotword="阿里云",
                forbidden_hotword="腾讯云"
            )
            client_configs.append(config)
        
        for i in range(1, 5):
            audio_path = os.path.join(audio_dir, f"B{i}.wav")
            if not os.path.exists(audio_path):
                print(f"警告: 音频文件不存在: {audio_path}")
            config = ClientConfig(
                client_id=i + 4,
                audio_path=audio_path,
                hotwords=tencent_hotwords,
                expected_hotword="腾讯云",
                forbidden_hotword="阿里云"
            )
            client_configs.append(config)
        
        return client_configs
    
    async def run_test(self, audio_dir: str) -> Dict[str, Any]:
        """运行完整测试"""
        print(f"=== 热词干扰安全隔离测试开始 ===")
        print(f"服务器地址: {self.server_uri}")
        print(f"压测次数: {self.num_runs}")
        print(f"音频目录: {audio_dir}")
        print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print()
        
        client_configs = self._setup_client_configs(audio_dir)
        
        print("客户端配置:")
        for config in client_configs:
            print(f"  客户端 {config.client_id}: 音频={os.path.basename(config.audio_path)}, "
                  f"热词={config.hotwords}, 期望={config.expected_hotword}, 禁止={config.forbidden_hotword}")
        print()
        
        self.monitor.start()
        
        all_results = []
        total_start_time = time.time()
        
        for run_id in range(1, self.num_runs + 1):
            print(f"--- 第 {run_id}/{self.num_runs} 轮测试 ---")
            iteration_start = time.time()
            
            results = await self._run_single_iteration(client_configs, run_id)
            all_results.extend(results)
            
            success_count = sum(1 for r in results if r.success)
            interference_count = sum(1 for r in results if r.has_forbidden_hotword)
            
            print(f"  成功: {success_count}/8, 干扰: {interference_count}/8")
            print(f"  耗时: {(time.time() - iteration_start):.2f}秒")
            print()
        
        self.monitor.stop()
        total_time = time.time() - total_start_time
        self.results = all_results
        
        stats = self._generate_statistics(all_results, total_time)
        
        return stats
    
    def _generate_statistics(self, results: List[RecognitionResult], total_time: float) -> Dict[str, Any]:
        """生成统计信息"""
        total_tests = len(results)
        success_count = sum(1 for r in results if r.success)
        interference_count = sum(1 for r in results if r.has_forbidden_hotword)
        
        client_stats = {}
        for client_id in range(1, 9):
            client_results = [r for r in results if r.client_id == client_id]
            client_success = sum(1 for r in client_results if r.success)
            client_interference = sum(1 for r in client_results if r.has_forbidden_hotword)
            client_latencies = [r.latency_ms for r in client_results if r.success]
            
            client_stats[client_id] = {
                "total": len(client_results),
                "success": client_success,
                "interference": client_interference,
                "success_rate": client_success / len(client_results) * 100 if client_results else 0,
                "interference_rate": client_interference / len(client_results) * 100 if client_results else 0,
                "avg_latency_ms": sum(client_latencies) / len(client_latencies) if client_latencies else 0,
                "max_latency_ms": max(client_latencies) if client_latencies else 0,
                "min_latency_ms": min(client_latencies) if client_latencies else 0
            }
        
        system_stats = self.monitor.get_stats()
        
        detailed_errors = []
        for r in results:
            if not r.success and r.error:
                detailed_errors.append({
                    "client_id": r.client_id,
                    "run_id": r.run_id,
                    "error": r.error
                })
        
        detailed_interferences = []
        for r in results:
            if r.has_forbidden_hotword:
                detailed_interferences.append({
                    "client_id": r.client_id,
                    "run_id": r.run_id,
                    "text": r.text
                })
        
        return {
            "summary": {
                "total_tests": total_tests,
                "success_count": success_count,
                "failure_count": total_tests - success_count,
                "interference_count": interference_count,
                "success_rate": success_count / total_tests * 100 if total_tests > 0 else 0,
                "interference_rate": interference_count / total_tests * 100 if total_tests > 0 else 0,
                "total_time_seconds": total_time,
                "avg_time_per_iteration": total_time / self.num_runs if self.num_runs > 0 else 0
            },
            "client_stats": client_stats,
            "system_stats": system_stats,
            "detailed_errors": detailed_errors,
            "detailed_interferences": detailed_interferences
        }
    
    def generate_report(self, stats: Dict[str, Any], output_path: str):
        """生成测试报告"""
        report_lines = []
        report_lines.append("=" * 70)
        report_lines.append("            FunASR 热词干扰安全隔离测试报告")
        report_lines.append("=" * 70)
        report_lines.append("")
        report_lines.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append(f"服务器地址: {self.server_uri}")
        report_lines.append(f"测试轮次: {self.num_runs} 轮 (每轮 8 路并发)")
        report_lines.append("")
        
        s = stats["summary"]
        report_lines.append("-" * 70)
        report_lines.append("一、总体统计")
        report_lines.append("-" * 70)
        report_lines.append("")
        report_lines.append(f"  总测试次数: {s['total_tests']}")
        report_lines.append(f"  成功次数: {s['success_count']}")
        report_lines.append(f"  失败次数: {s['failure_count']}")
        report_lines.append(f"  热词干扰次数: {s['interference_count']}")
        report_lines.append("")
        report_lines.append(f"  成功率: {s['success_rate']:.2f}%")
        report_lines.append(f"  热词干扰率: {s['interference_rate']:.2f}%")
        report_lines.append("")
        report_lines.append(f"  总耗时: {s['total_time_seconds']:.2f} 秒")
        report_lines.append(f"  平均每轮耗时: {s['avg_time_per_iteration']:.2f} 秒")
        report_lines.append("")
        
        report_lines.append("-" * 70)
        report_lines.append("二、各客户端详细统计")
        report_lines.append("-" * 70)
        report_lines.append("")
        
        for client_id in sorted(stats["client_stats"].keys()):
            cs = stats["client_stats"][client_id]
            
            if client_id <= 4:
                client_type = "A类 (阿里云热词)"
            else:
                client_type = "B类 (腾讯云热词)"
            
            report_lines.append(f"客户端 {client_id} ({client_type}):")
            report_lines.append(f"  总次数: {cs['total']}, 成功: {cs['success']}, 干扰: {cs['interference']}")
            report_lines.append(f"  成功率: {cs['success_rate']:.2f}%, 干扰率: {cs['interference_rate']:.2f}%")
            report_lines.append(f"  延迟: 平均 {cs['avg_latency_ms']:.2f}ms, 最大 {cs['max_latency_ms']:.2f}ms, 最小 {cs['min_latency_ms']:.2f}ms")
            report_lines.append("")
        
        report_lines.append("-" * 70)
        report_lines.append("三、系统资源使用统计")
        report_lines.append("-" * 70)
        report_lines.append("")
        
        sys_stats = stats["system_stats"]
        report_lines.append(f"  CPU 使用率: 平均 {sys_stats['cpu_avg']:.2f}%, 最大 {sys_stats['cpu_max']:.2f}%")
        report_lines.append(f"  内存使用率: 平均 {sys_stats['memory_avg']:.2f}%, 最大 {sys_stats['memory_max']:.2f}%")
        report_lines.append("")
        
        if stats["detailed_interferences"]:
            report_lines.append("-" * 70)
            report_lines.append("四、热词干扰详情")
            report_lines.append("-" * 70)
            report_lines.append("")
            
            for interference in stats["detailed_interferences"]:
                report_lines.append(f"  客户端 {interference['client_id']}, 第 {interference['run_id']} 轮")
                report_lines.append(f"  识别文本: {interference['text']}")
                report_lines.append("")
        
        if stats["detailed_errors"]:
            report_lines.append("-" * 70)
            report_lines.append("五、错误详情")
            report_lines.append("-" * 70)
            report_lines.append("")
            
            for error in stats["detailed_errors"]:
                report_lines.append(f"  客户端 {error['client_id']}, 第 {error['run_id']} 轮")
                report_lines.append(f"  错误: {error['error']}")
                report_lines.append("")
        
        report_lines.append("-" * 70)
        report_lines.append("六、测试结论")
        report_lines.append("-" * 70)
        report_lines.append("")
        
        if s["interference_count"] == 0 and s["success_rate"] >= 90:
            report_lines.append("  [通过] 热词隔离性良好，未检测到跨客户端热词干扰。")
            report_lines.append("  [通过] 识别成功率满足要求。")
        elif s["interference_count"] == 0:
            report_lines.append("  [通过] 热词隔离性良好，未检测到跨客户端热词干扰。")
            report_lines.append("  [警告] 识别成功率较低，请检查服务稳定性。")
        else:
            report_lines.append("  [失败] 检测到热词干扰！存在安全隔离问题。")
            report_lines.append(f"  干扰次数: {s['interference_count']}, 干扰率: {s['interference_rate']:.2f}%")
        
        report_lines.append("")
        report_lines.append("=" * 70)
        report_lines.append("报告结束")
        report_lines.append("=" * 70)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(report_lines))
        
        print(f"报告已生成: {output_path}")
        
        return '\n'.join(report_lines)


async def main():
    parser = argparse.ArgumentParser(description="FunASR 多路并发压测与热词干扰安全隔离测试")
    parser.add_argument("--server", type=str, default="ws://127.0.0.1:10095/",
                        help="FunASR WebSocket 服务地址 (默认: ws://127.0.0.1:10095/)")
    parser.add_argument("--audio_dir", type=str, default="./audio",
                        help="音频文件目录，应包含 A1-A4.wav 和 B1-B4.wav (默认: ./audio)")
    parser.add_argument("--runs", type=int, default=10,
                        help="压测轮次 (默认: 10)")
    parser.add_argument("--output", type=str, default="interference_report.txt",
                        help="报告输出路径 (默认: interference_report.txt)")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.audio_dir):
        print(f"错误: 音频目录不存在: {args.audio_dir}")
        print("请确保音频文件 A1-A4.wav (含'阿里云') 和 B1-B4.wav (含'腾讯云') 存在。")
        return
    
    tester = HotwordInterferenceTest(
        server_uri=args.server,
        num_runs=args.runs
    )
    
    stats = await tester.run_test(args.audio_dir)
    
    print("=" * 70)
    print("测试完成，正在生成报告...")
    print("=" * 70)
    print()
    
    report = tester.generate_report(stats, args.output)
    
    print()
    print("=" * 70)
    print("报告摘要:")
    print("=" * 70)
    print()
    print(f"总测试次数: {stats['summary']['total_tests']}")
    print(f"成功率: {stats['summary']['success_rate']:.2f}%")
    print(f"热词干扰率: {stats['summary']['interference_rate']:.2f}%")
    print(f"总耗时: {stats['summary']['total_time_seconds']:.2f} 秒")
    print()
    
    if stats['summary']['interference_count'] == 0:
        print("✅ 热词隔离性测试通过！")
    else:
        print("❌ 检测到热词干扰！请检查报告详情。")


if __name__ == "__main__":
    asyncio.run(main())
