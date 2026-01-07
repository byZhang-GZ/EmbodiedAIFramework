#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
慢系统模拟器 (Mock Cognitive Worker)
=====================================

本模块实现具身智能端云协同架构中的"慢系统"模拟器。
作为后台守护线程运行，模拟大模型（VLM）的异步语义验证过程。

系统架构位置：
    ┌─────────────────────────────────────────────────────────────────┐
    │                         Cloud System                            │
    │  ┌─────────────────────────────────────────────────────────┐   │
    │  │              MockCognitiveWorker (Daemon Thread)         │   │
    │  │                                                          │   │
    │  │   ┌──────────────┐    ┌───────────────┐    ┌─────────┐  │   │
    │  │   │ Verification │ -> │ VLM Inference │ -> │ Result  │  │   │
    │  │   │    Queue     │    │  (Simulated)  │    │ Callback│  │   │
    │  │   └──────────────┘    └───────────────┘    └────┬────┘  │   │
    │  └─────────────────────────────────────────────────│───────┘   │
    │                                                    │            │
    │                                                    ▼            │
    │                                         tracker.tracks_state    │
    │                                         (异步状态挂载)          │
    └─────────────────────────────────────────────────────────────────┘

核心功能：
    1. 后台守护线程运行
    2. 从验证队列获取待验证目标
    3. 模拟 VLM 推理延迟（0.5-2.0秒）
    4. 随机生成验证结果（80% CONFIRMED, 20% EXCLUDED）
    5. 异步更新追踪器状态

Author: EmbodiedAI Framework
Date: 2026-01-07
"""

import time
import random
import threading
from queue import Queue, Empty
from typing import Any, Dict, Optional, Protocol, Callable
from dataclasses import dataclass


# ============================================================================
# 协议定义
# ============================================================================
class TrackerProtocol(Protocol):
    """
    追踪器协议
    
    定义 MockCognitiveWorker 期望的追踪器接口。
    任何实现了 tracks_state 属性的对象都可以使用。
    """
    tracks_state: Dict[int, str]


@dataclass
class VerificationResult:
    """
    验证结果数据类
    
    Attributes:
        track_id: 追踪 ID
        result: 验证结果 ('CONFIRMED' 或 'EXCLUDED')
        confidence: 置信度
        reasoning: 推理原因（模拟）
        processing_time: 处理耗时（秒）
    """
    track_id: int
    result: str
    confidence: float
    reasoning: str
    processing_time: float


class MockCognitiveWorker:
    """
    慢系统模拟器
    
    作为后台守护线程运行，模拟云端大模型（VLM）的语义验证过程。
    
    工作流程：
        1. 从共享验证队列获取待验证数据包
        2. 模拟 VLM 推理延迟
        3. 生成随机验证结果
        4. 异步更新追踪器状态（状态回调）
    
    Attributes:
        verification_queue: 验证队列（与 TerminalAgent 共享）
        tracker: 追踪器实例（用于状态回调）
        _thread: 工作线程
        _running: 运行状态标志
        _processed_count: 已处理数据包计数
        confirm_probability: CONFIRMED 结果的概率
        min_delay: 最小模拟延迟（秒）
        max_delay: 最大模拟延迟（秒）
    """
    
    def __init__(
        self,
        verification_queue: Queue,
        tracker_instance: Any,
        confirm_probability: float = 0.8,
        min_delay: float = 0.5,
        max_delay: float = 2.0,
        callback: Optional[Callable[[VerificationResult], None]] = None
    ):
        """
        初始化认知工作器
        
        Args:
            verification_queue: 验证队列（Queue 实例）
            tracker_instance: 追踪器实例（需要有 tracks_state 字典）
            confirm_probability: CONFIRMED 结果的概率，默认 0.8 (80%)
            min_delay: 最小模拟延迟，默认 0.5 秒
            max_delay: 最大模拟延迟，默认 2.0 秒
            callback: 可选的结果回调函数
        """
        self.verification_queue = verification_queue
        self.tracker = tracker_instance
        self.confirm_probability = confirm_probability
        self.min_delay = min_delay
        self.max_delay = max_delay
        self.callback = callback
        
        # 运行状态
        self._running = False
        self._processed_count = 0
        self._confirmed_count = 0
        self._excluded_count = 0
        
        # 创建守护线程
        self._thread = threading.Thread(
            target=self._worker_loop,
            name="MockCognitiveWorker",
            daemon=True  # 设置为守护线程，主线程退出时自动终止
        )
        
        print(f"[MockCognitiveWorker] 初始化完成")
        print(f"  - confirm_probability: {confirm_probability:.0%}")
        print(f"  - delay_range: [{min_delay:.1f}s, {max_delay:.1f}s]")
        print(f"  - daemon: True")

    def _worker_loop(self) -> None:
        """
        工作线程主循环
        
        持续从验证队列获取数据包，模拟 VLM 推理，并更新追踪器状态。
        """
        print(f"[MockCognitiveWorker] 工作线程启动")
        
        while self._running:
            try:
                # ============================================================
                # Step 1: 从队列获取数据包
                # ============================================================
                # 设置 timeout 以允许检查 _running 状态，实现优雅退出
                packet = self.verification_queue.get(timeout=1.0)
                
                # 获取数据包信息
                track_id = packet.track_id
                label = packet.label
                
                print(f"[MockCognitiveWorker] 开始推理: Track ID={track_id}, Label={label}")
                
                # ============================================================
                # Step 2: 模拟 VLM 推理延迟
                # ============================================================
                delay = random.uniform(self.min_delay, self.max_delay)
                time.sleep(delay)
                
                # ============================================================
                # Step 3: 模拟决策
                # ============================================================
                # 80% 概率 CONFIRMED，20% 概率 EXCLUDED
                if random.random() < self.confirm_probability:
                    result = "CONFIRMED"
                    self._confirmed_count += 1
                    reasoning = "目标特征与检测标签匹配，确认为有效目标"
                else:
                    result = "EXCLUDED"
                    self._excluded_count += 1
                    reasoning = "目标特征与检测标签不符，判定为误检"
                
                # 生成模拟置信度
                confidence = random.uniform(0.7, 0.99)
                
                # 创建验证结果
                verification_result = VerificationResult(
                    track_id=track_id,
                    result=result,
                    confidence=confidence,
                    reasoning=reasoning,
                    processing_time=delay
                )
                
                # ============================================================
                # Step 4: 状态回调（异步语义验证结果挂载）
                # ============================================================
                # 直接修改追踪器的状态字典
                if hasattr(self.tracker, 'tracks_state'):
                    self.tracker.tracks_state[track_id] = result
                
                self._processed_count += 1
                
                print(f"[MockCognitiveWorker] 完成推理: Track ID={track_id} -> {result} "
                      f"(耗时: {delay:.2f}s, 置信度: {confidence:.2f})")
                
                # 调用可选的回调函数
                if self.callback is not None:
                    try:
                        self.callback(verification_result)
                    except Exception as e:
                        print(f"[MockCognitiveWorker] 回调执行错误: {e}")
                
                # 标记任务完成
                self.verification_queue.task_done()
                
            except Empty:
                # 队列为空，继续等待
                continue
            except Exception as e:
                print(f"[MockCognitiveWorker] 处理错误: {e}")
                continue
        
        print(f"[MockCognitiveWorker] 工作线程退出")

    def start(self) -> None:
        """启动工作线程"""
        if self._running:
            print(f"[MockCognitiveWorker] 警告: 线程已在运行")
            return
        
        self._running = True
        self._thread.start()
        print(f"[MockCognitiveWorker] 线程已启动")

    def stop(self) -> None:
        """停止工作线程"""
        if not self._running:
            return
        
        print(f"[MockCognitiveWorker] 正在停止线程...")
        self._running = False
        
        # 等待线程退出（最多等待 3 秒）
        self._thread.join(timeout=3.0)
        
        if self._thread.is_alive():
            print(f"[MockCognitiveWorker] 警告: 线程未能在超时内退出")
        else:
            print(f"[MockCognitiveWorker] 线程已停止")

    def is_running(self) -> bool:
        """检查线程是否在运行"""
        return self._running and self._thread.is_alive()

    def get_stats(self) -> Dict[str, Any]:
        """
        获取处理统计信息
        
        Returns:
            Dict: 包含以下键：
                - processed: 已处理数量
                - confirmed: CONFIRMED 数量
                - excluded: EXCLUDED 数量
                - queue_size: 当前队列大小
                - is_running: 是否运行中
        """
        return {
            'processed': self._processed_count,
            'confirmed': self._confirmed_count,
            'excluded': self._excluded_count,
            'queue_size': self.verification_queue.qsize(),
            'is_running': self.is_running()
        }


# ============================================================================
# 单元测试
# ============================================================================
if __name__ == "__main__":
    """
    MockCognitiveWorker 测试
    
    测试场景：
    1. 创建模拟 Queue 和 Tracker
    2. 启动 Worker
    3. 向队列添加测试数据
    4. 观察处理结果
    """
    from dataclasses import dataclass
    import numpy as np
    
    print("=" * 70)
    print("MockCognitiveWorker 单元测试")
    print("=" * 70)
    
    # ========================================================================
    # 1. 创建模拟组件
    # ========================================================================
    
    # 模拟验证数据包
    @dataclass
    class MockVerificationPacket:
        track_id: int
        label: str
        roi_image: np.ndarray = None
        
        def __post_init__(self):
            if self.roi_image is None:
                self.roi_image = np.zeros((100, 100, 3), dtype=np.uint8)
    
    # 模拟追踪器
    class MockTracker:
        def __init__(self):
            self.tracks_state: Dict[int, str] = {}
        
        def get_state(self, track_id: int) -> str:
            return self.tracks_state.get(track_id, "UNKNOWN")
    
    # 创建队列和追踪器
    queue = Queue()
    tracker = MockTracker()
    
    print("\n[测试 1] 创建模拟组件...")
    print(f"  ✓ Queue 已创建")
    print(f"  ✓ MockTracker 已创建")
    
    # ========================================================================
    # 2. 创建并启动 Worker
    # ========================================================================
    print("\n[测试 2] 创建并启动 MockCognitiveWorker...")
    
    # 定义回调函数
    def on_result(result: VerificationResult):
        print(f"  [回调] Track {result.track_id}: {result.result} "
              f"({result.reasoning[:20]}...)")
    
    worker = MockCognitiveWorker(
        verification_queue=queue,
        tracker_instance=tracker,
        confirm_probability=0.8,
        min_delay=0.3,  # 测试时使用较短的延迟
        max_delay=0.8,
        callback=on_result
    )
    
    worker.start()
    print(f"  ✓ Worker 已启动，运行状态: {worker.is_running()}")
    
    # ========================================================================
    # 3. 向队列添加测试数据
    # ========================================================================
    print("\n[测试 3] 向队列添加测试数据...")
    
    test_packets = [
        MockVerificationPacket(track_id=1, label="person"),
        MockVerificationPacket(track_id=2, label="car"),
        MockVerificationPacket(track_id=3, label="bicycle"),
        MockVerificationPacket(track_id=4, label="dog"),
        MockVerificationPacket(track_id=5, label="person"),
    ]
    
    for packet in test_packets:
        queue.put(packet)
        print(f"  → 已添加: Track ID={packet.track_id}, Label={packet.label}")
    
    print(f"  当前队列大小: {queue.qsize()}")
    
    # ========================================================================
    # 4. 等待处理完成
    # ========================================================================
    print("\n[测试 4] 等待 Worker 处理...")
    print("-" * 70)
    
    # 等待队列处理完毕或超时
    max_wait = 10  # 最大等待 10 秒
    start_time = time.time()
    
    while queue.qsize() > 0 and (time.time() - start_time) < max_wait:
        time.sleep(0.5)
    
    # 额外等待一小段时间确保最后一个任务完成
    time.sleep(1.0)
    
    print("-" * 70)
    
    # ========================================================================
    # 5. 检查结果
    # ========================================================================
    print("\n[测试 5] 检查处理结果...")
    
    stats = worker.get_stats()
    print(f"  处理统计:")
    print(f"    - 已处理: {stats['processed']}")
    print(f"    - CONFIRMED: {stats['confirmed']}")
    print(f"    - EXCLUDED: {stats['excluded']}")
    print(f"    - 队列剩余: {stats['queue_size']}")
    
    print(f"\n  追踪器状态:")
    for track_id in sorted(tracker.tracks_state.keys()):
        state = tracker.tracks_state[track_id]
        print(f"    - Track {track_id}: {state}")
    
    # ========================================================================
    # 6. 停止 Worker
    # ========================================================================
    print("\n[测试 6] 停止 Worker...")
    worker.stop()
    print(f"  Worker 运行状态: {worker.is_running()}")
    
    # ========================================================================
    # 7. 验证结果
    # ========================================================================
    print("\n" + "=" * 70)
    print("测试结果")
    print("=" * 70)
    
    all_processed = stats['processed'] == len(test_packets)
    all_states_updated = len(tracker.tracks_state) == len(test_packets)
    
    if all_processed and all_states_updated:
        print("  ✓ 所有测试通过!")
    else:
        print("  ✗ 部分测试失败:")
        if not all_processed:
            print(f"    - 处理数量不匹配: {stats['processed']} / {len(test_packets)}")
        if not all_states_updated:
            print(f"    - 状态更新不完整: {len(tracker.tracks_state)} / {len(test_packets)}")
    
    print("=" * 70)
