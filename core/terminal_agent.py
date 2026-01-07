#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
端侧快系统主程序 (Terminal Agent)
==================================

本模块实现具身智能端云协同架构中的"端侧快系统"（Fast System），
负责视频流的实时处理、目标检测、多目标追踪和语义RoI提取。

系统架构：
    ┌─────────────────────────────────────────────────────────────────┐
    │                        Terminal Agent                           │
    │  ┌───────────┐   ┌────────────┐   ┌─────────────────┐         │
    │  │  Visual   │ → │   YOLO     │ → │   ByteTrack    │         │
    │  │  Router   │   │   World    │   │   Tracker      │         │
    │  └───────────┘   └────────────┘   └────────┬────────┘         │
    │       ↑                                     │                   │
    │       │                                     ↓                   │
    │  ┌────┴─────┐                    ┌─────────────────┐           │
    │  │ Video    │                    │ RoI Extraction  │           │
    │  │ Stream   │                    │ (Context 20%)   │           │
    │  └──────────┘                    └────────┬────────┘           │
    │                                           │                     │
    │                                           ↓                     │
    │                              ┌────────────────────┐            │
    │                              │ Verification Queue │ ─────────→ │ Cloud SVLM
    │                              └────────────────────┘            │
    └─────────────────────────────────────────────────────────────────┘

核心功能：
    1. 视觉路由：过滤静态帧，降低计算负载
    2. 开放词汇检测：基于任务描述的目标检测
    3. 多目标追踪：跨帧ID关联与轨迹管理
    4. 语义RoI提取：为新目标生成带上下文的裁剪图像
    5. 验证队列：缓冲待云端验证的目标

Author: EmbodiedAI Framework
Date: 2026-01-07
"""

import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass, field
from queue import Queue
from threading import Thread, Lock

import cv2
import numpy as np

# ============================================================================
# 路径配置
# ============================================================================
_CURRENT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _CURRENT_DIR.parent  # EmbodiedAIFramework 根目录

# 将项目根目录添加到 sys.path，确保可以导入 core 模块
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# ============================================================================
# 导入内部模块
# ============================================================================
from core.perception.visual_router import MotionBasedRouter
from core.perception.detector_wrapper import YOLOWorldWrapper
from core.tracking.byte_tracker_wrapper import ByteTrackerWrapper, TrackedObject
from core.cognitive.mock_worker import MockCognitiveWorker


# ============================================================================
# 数据结构定义
# ============================================================================
@dataclass
class VerificationPacket:
    """
    待验证数据包
    
    封装新出现目标的信息，用于发送至云端 SVLM 进行精细验证。
    
    Attributes:
        track_id: 追踪 ID
        roi_image: 裁剪的 RoI 图像（包含上下文扩展）
        label: 检测器预测的类别标签
        label_id: 类别标签 ID
        bbox: 原始边界框 [x1, y1, x2, y2]
        confidence: 检测置信度
        frame_id: 帧号
        timestamp: 时间戳
    """
    track_id: int
    roi_image: np.ndarray
    label: str
    label_id: int
    bbox: List[float]
    confidence: float
    frame_id: int
    timestamp: float = field(default_factory=time.time)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式（不含图像数据）"""
        return {
            'track_id': self.track_id,
            'label': self.label,
            'label_id': self.label_id,
            'bbox': self.bbox,
            'confidence': self.confidence,
            'frame_id': self.frame_id,
            'timestamp': self.timestamp,
            'roi_shape': self.roi_image.shape if self.roi_image is not None else None
        }


@dataclass
class AgentConfig:
    """
    Terminal Agent 配置
    
    Attributes:
        # 视觉路由配置
        motion_threshold: 运动检测阈值
        min_area_ratio: 最小变化面积比例
        
        # 检测器配置
        detector_config_path: YOLO-World 配置文件路径
        detector_checkpoint_path: YOLO-World 权重文件路径
        detector_device: 计算设备
        conf_threshold: 检测置信度阈值
        
        # 追踪器配置
        track_thresh: 追踪置信度阈值
        track_buffer: 丢失目标缓存帧数
        match_thresh: 匹配阈值
        
        # RoI 提取配置
        context_expand_ratio: 上下文扩展比例
        
        # 默认检测提示词
        default_prompts: 默认检测类别
    """
    # 视觉路由
    motion_threshold: int = 25
    min_area_ratio: float = 0.01
    
    # 检测器
    detector_config_path: str = "configs/pretrain/yolo_world_v2_x_vlpan_bn_2e-3_100e_4x8gpus_obj365v1_goldg_train_1280ft_lvis_minival.py"
    detector_checkpoint_path: str = "weights/yolo_world_v2_x_obj365v1_goldg_cc3mlite_pretrain_1280ft-14996a36.pth"
    detector_device: str = "cuda:0"
    conf_threshold: float = 0.15
    
    # 追踪器
    track_thresh: float = 0.5
    track_buffer: int = 30
    match_thresh: float = 0.8
    frame_rate: int = 30
    
    # RoI 提取
    context_expand_ratio: float = 0.2  # 20% 上下文扩展
    
    # 默认提示词
    default_prompts: List[str] = field(default_factory=lambda: [
        "person", "car", "bicycle", "dog", "cat", "bottle", "cup", "bag"
    ])


class TerminalAgent:
    """
    端侧快系统主控类
    
    实现具身智能架构中的端侧感知处理流水线：
    1. 视觉路由 - 过滤静态帧
    2. 目标检测 - YOLO-World 开放词汇检测
    3. 多目标追踪 - ByteTrack 跨帧关联
    4. RoI 提取 - 带上下文的目标裁剪
    5. 验证队列 - 新目标缓冲
    
    Attributes:
        config: Agent 配置
        router: 视觉路由器
        detector: 目标检测器
        tracker: 多目标追踪器
        verification_queue: 待验证数据包队列
    """
    
    def __init__(
        self,
        config: Optional[Union[AgentConfig, Dict[str, Any]]] = None,
        enable_detector: bool = True
    ):
        """
        初始化 Terminal Agent
        
        Args:
            config: Agent 配置，可以是 AgentConfig 实例或配置字典
            enable_detector: 是否启用检测器（用于测试模式）
        """
        # ====================================================================
        # 配置处理
        # ====================================================================
        if config is None:
            self.config = AgentConfig()
        elif isinstance(config, dict):
            self.config = AgentConfig(**config)
        else:
            self.config = config
        
        self.enable_detector = enable_detector
        
        print("=" * 70)
        print("Terminal Agent 初始化")
        print("=" * 70)
        
        # ====================================================================
        # 初始化视觉路由器
        # ====================================================================
        print("\n[1/4] 初始化视觉路由器...")
        self.router = MotionBasedRouter(
            threshold=self.config.motion_threshold,
            min_area_ratio=self.config.min_area_ratio
        )
        print(f"  ✓ MotionBasedRouter (threshold={self.config.motion_threshold}, "
              f"min_area_ratio={self.config.min_area_ratio})")
        
        # ====================================================================
        # 初始化目标检测器
        # ====================================================================
        print("\n[2/4] 初始化目标检测器...")
        if enable_detector:
            detector_config = {
                'config_path': self.config.detector_config_path,
                'checkpoint_path': self.config.detector_checkpoint_path,
                'device': self.config.detector_device,
                'conf_threshold': self.config.conf_threshold,
            }
            self.detector = YOLOWorldWrapper(detector_config)
            print(f"  ✓ YOLOWorldWrapper 已加载")
        else:
            self.detector = None
            print(f"  ⚠ 检测器未启用（测试模式）")
        
        # ====================================================================
        # 初始化多目标追踪器
        # ====================================================================
        print("\n[3/4] 初始化多目标追踪器...")
        tracker_config = {
            'track_thresh': self.config.track_thresh,
            'track_buffer': self.config.track_buffer,
            'match_thresh': self.config.match_thresh,
            'frame_rate': self.config.frame_rate,
        }
        self.tracker = ByteTrackerWrapper(tracker_config)
        print(f"  ✓ ByteTrackerWrapper 已加载")
        
        # ====================================================================
        # 初始化验证队列
        # ====================================================================
        print("\n[4/5] 初始化验证队列...")
        self.verification_queue: Queue = Queue()
        print(f"  ✓ 验证队列已创建")
        
        # ====================================================================
        # 初始化认知后台线程（慢系统模拟器）
        # ====================================================================
        print("\n[5/5] 初始化认知后台线程...")
        self.cognitive_worker = MockCognitiveWorker(
            verification_queue=self.verification_queue,
            tracker_instance=self.tracker,
            confirm_probability=0.8,
            min_delay=0.5,
            max_delay=2.0
        )
        self.cognitive_worker.start()
        print(f"  ✓ MockCognitiveWorker 已启动")
        
        # ====================================================================
        # 状态变量
        # ====================================================================
        self.frame_count = 0
        self.processed_count = 0
        self.skipped_count = 0
        self.current_prompts = self.config.default_prompts.copy()
        self.is_running = False
        
        # 类别名称映射缓存
        self._label_names: Dict[int, str] = {}
        
        print("\n" + "=" * 70)
        print("Terminal Agent 初始化完成")
        print("[TerminalAgent] 认知后台线程已启动")
        print("=" * 70)

    def set_prompts(self, prompts: List[str]) -> None:
        """
        设置检测提示词
        
        Args:
            prompts: 检测类别列表
        """
        self.current_prompts = prompts.copy()
        # 更新类别名称映射
        self._label_names = {i: name for i, name in enumerate(prompts)}
        print(f"[TerminalAgent] 检测提示词已更新: {prompts}")

    def _extract_roi_with_context(
        self,
        image: np.ndarray,
        bbox: np.ndarray,
        expand_ratio: float = 0.2
    ) -> Optional[np.ndarray]:
        """
        提取带上下文扩展的 RoI 区域
        
        根据论文要求，裁剪时将 BBox 向外扩大指定比例以保留环境信息。
        
        Args:
            image: 原始图像
            bbox: 边界框 [x1, y1, x2, y2]
            expand_ratio: 扩展比例，默认 0.2 (20%)
            
        Returns:
            Optional[np.ndarray]: 裁剪的 RoI 图像，如果裁剪区域无效则返回 None
        """
        img_h, img_w = image.shape[:2]
        
        x1, y1, x2, y2 = bbox
        
        # ====================================================================
        # 首先将原始 bbox 裁剪到图像边界内
        # ====================================================================
        x1 = np.clip(x1, 0, img_w)
        y1 = np.clip(y1, 0, img_h)
        x2 = np.clip(x2, 0, img_w)
        y2 = np.clip(y2, 0, img_h)
        
        # 计算边界框的宽高
        bbox_w = x2 - x1
        bbox_h = y2 - y1
        
        # 检查 bbox 是否有效
        if bbox_w <= 0 or bbox_h <= 0:
            return None
        
        # 计算扩展量
        expand_w = bbox_w * expand_ratio
        expand_h = bbox_h * expand_ratio
        
        # 扩展边界框并裁剪到图像边界
        new_x1 = max(0, int(x1 - expand_w))
        new_y1 = max(0, int(y1 - expand_h))
        new_x2 = min(img_w, int(x2 + expand_w))
        new_y2 = min(img_h, int(y2 + expand_h))
        
        # 计算最终 RoI 的宽高
        roi_w = new_x2 - new_x1
        roi_h = new_y2 - new_y1
        
        # 检查 RoI 是否有效
        if roi_w <= 0 or roi_h <= 0:
            return None
        
        # 裁剪 RoI
        roi = image[new_y1:new_y2, new_x1:new_x2].copy()
        
        return roi

    def _create_verification_packet(
        self,
        track: TrackedObject,
        image: np.ndarray,
        frame_id: int
    ) -> Optional[VerificationPacket]:
        """
        创建待验证数据包
        
        Args:
            track: 追踪目标对象
            image: 原始图像
            frame_id: 帧号
            
        Returns:
            Optional[VerificationPacket]: 待验证数据包，如果 RoI 无效则返回 None
        """
        # 提取带上下文的 RoI
        roi_image = self._extract_roi_with_context(
            image,
            track.bbox,
            expand_ratio=self.config.context_expand_ratio
        )
        
        # 检查 RoI 是否有效
        if roi_image is None:
            return None
        
        # 获取类别名称
        label_name = self._label_names.get(track.label_id, f"class_{track.label_id}")
        
        # 创建数据包
        packet = VerificationPacket(
            track_id=track.track_id,
            roi_image=roi_image,
            label=label_name,
            label_id=track.label_id,
            bbox=track.bbox.tolist(),
            confidence=track.score,
            frame_id=frame_id
        )
        
        return packet

    def _draw_visualization(
        self,
        frame: np.ndarray,
        tracked_objects: List[TrackedObject],
        fps: float = 0.0
    ) -> np.ndarray:
        """
        在画面上绘制可视化信息
        
        颜色映射（根据后台线程的异步验证结果动态变化）：
        - PENDING_VERIFICATION: 黄色 - 正在分析中
        - CONFIRMED: 绿色 - SVLM 确认为目标
        - EXCLUDED: 红色 - SVLM 判定为干扰项
        
        Args:
            frame: 原始图像
            tracked_objects: 追踪目标列表
            fps: 当前帧率
            
        Returns:
            np.ndarray: 绘制后的图像
        """
        vis_frame = frame.copy()
        
        # 定义状态颜色（根据 SVLM 验证结果动态变化）
        STATE_COLORS = {
            'PENDING_VERIFICATION': (0, 255, 255),  # 黄色 - 正在分析中
            'CONFIRMED': (0, 255, 0),                # 绿色 - 确认为目标
            'EXCLUDED': (0, 0, 255),                 # 红色 - 判定为干扰项
        }
        
        for obj in tracked_objects:
            # 获取边界框坐标
            x1, y1, x2, y2 = map(int, obj.bbox)
            
            # ================================================================
            # 关键：从追踪器状态字典获取最新状态（异步更新）
            # 这实现了后台线程验证结果的实时可视化反馈
            # ================================================================
            current_state = self.tracker.tracks_state.get(
                obj.track_id, 'PENDING_VERIFICATION'
            )
            
            # 根据状态选择颜色
            color = STATE_COLORS.get(current_state, (255, 255, 255))
            
            # 绘制边界框
            cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, 2)
            
            # 获取类别名称
            label_name = self._label_names.get(obj.label_id, f"cls_{obj.label_id}")
            
            # 构建标签文本：ID: {id} {Label} [{State}]
            state_short = current_state.replace('_', ' ')
            label_text = f"ID:{obj.track_id} {label_name} [{state_short}]"
            
            # 计算文本尺寸
            (text_w, text_h), baseline = cv2.getTextSize(
                label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            
            # 绘制标签背景
            cv2.rectangle(
                vis_frame,
                (x1, y1 - text_h - 10),
                (x1 + text_w + 5, y1),
                color,
                -1
            )
            
            # 绘制标签文本
            cv2.putText(
                vis_frame,
                label_text,
                (x1 + 2, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )
            
            # 绘制置信度文本
            cv2.putText(
                vis_frame,
                f"{obj.score:.2f}",
                (x1, y2 + 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                color,
                1
            )
        
        # 绘制全局信息
        info_texts = [
            f"Frame: {self.frame_count}",
            f"FPS: {fps:.1f}",
            f"Tracked: {len(tracked_objects)}",
            f"Queue: {self.verification_queue.qsize()}",
            f"Skip Rate: {self.skipped_count / max(1, self.frame_count) * 100:.1f}%"
        ]
        
        for i, text in enumerate(info_texts):
            cv2.putText(
                vis_frame,
                text,
                (10, 25 + i * 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )
        
        return vis_frame

    def process_frame(
        self,
        frame: np.ndarray,
        prompts: Optional[List[str]] = None
    ) -> Tuple[List[TrackedObject], List[VerificationPacket]]:
        """
        处理单帧图像
        
        Args:
            frame: 输入图像帧
            prompts: 检测提示词（可选，默认使用当前提示词）
            
        Returns:
            Tuple[List[TrackedObject], List[VerificationPacket]]:
                - 当前帧的追踪目标列表
                - 新增的待验证数据包列表
        """
        self.frame_count += 1
        
        if prompts is not None:
            self.set_prompts(prompts)
        
        # ====================================================================
        # Step 1: 视觉路由
        # ====================================================================
        should_process = self.router.should_process(frame)
        
        if not should_process:
            self.skipped_count += 1
            print(f"[Frame {self.frame_count}] Skipping frame... (no motion detected)")
            return [], []
        
        self.processed_count += 1
        
        # ====================================================================
        # Step 2: 目标检测
        # ====================================================================
        if self.detector is not None:
            detection_results = self.detector.detect(frame, self.current_prompts)
            
            # 转换为 ByteTracker 需要的格式 [x1, y1, x2, y2, score, label_id]
            if len(detection_results) > 0:
                detections = np.array([
                    [
                        d['bbox'][0], d['bbox'][1], d['bbox'][2], d['bbox'][3],
                        d['score'], d['label_id']
                    ]
                    for d in detection_results
                ], dtype=np.float32)
            else:
                detections = np.empty((0, 6), dtype=np.float32)
        else:
            # 测试模式：返回空检测
            detections = np.empty((0, 6), dtype=np.float32)
        
        # ====================================================================
        # Step 3: 多目标追踪
        # ====================================================================
        img_h, img_w = frame.shape[:2]
        img_info = (img_h, img_w)
        img_size = (640, 640)  # YOLO 输入尺寸
        
        tracked_objects = self.tracker.update(detections, img_info, img_size)
        
        # 处理生命周期
        lifecycle_result = self.tracker.process_track_lifecycle(tracked_objects)
        current_tracks = lifecycle_result['current_tracks']
        new_tracks = lifecycle_result['new_tracks']
        
        # ====================================================================
        # Step 4: 语义 RoI 提取（针对新目标）
        # ====================================================================
        new_packets = []
        
        for track in new_tracks:
            packet = self._create_verification_packet(
                track, frame, self.frame_count
            )
            
            # 检查 RoI 是否有效
            if packet is None:
                print(f"[Frame {self.frame_count}] ⚠ 跳过无效 RoI: "
                      f"Track ID={track.track_id}, "
                      f"BBox={track.bbox.tolist()}")
                continue
            
            new_packets.append(packet)
            
            # 放入验证队列
            self.verification_queue.put(packet)
            
            print(f"[Frame {self.frame_count}] 新目标入队: "
                  f"Track ID={track.track_id}, "
                  f"Label={packet.label}, "
                  f"RoI Shape={packet.roi_image.shape}")
        
        return current_tracks, new_packets

    def run_loop(
        self,
        video_source: Union[str, int],
        prompts: Optional[List[str]] = None,
        show_visualization: bool = True,
        max_frames: Optional[int] = None
    ) -> None:
        """
        运行视频流处理主循环
        
        Args:
            video_source: 视频源，可以是视频文件路径或摄像头索引
            prompts: 检测提示词
            show_visualization: 是否显示可视化窗口
            max_frames: 最大处理帧数（用于测试）
        """
        if prompts is not None:
            self.set_prompts(prompts)
        
        # ====================================================================
        # 打开视频源
        # ====================================================================
        print(f"\n[TerminalAgent] 打开视频源: {video_source}")
        cap = cv2.VideoCapture(video_source)
        
        if not cap.isOpened():
            raise RuntimeError(f"无法打开视频源: {video_source}")
        
        # 获取视频信息
        video_fps = cap.get(cv2.CAP_PROP_FPS) or 30
        video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"  - 分辨率: {video_width}x{video_height}")
        print(f"  - 帧率: {video_fps:.1f} FPS")
        print(f"  - 总帧数: {total_frames}")
        print(f"  - 检测类别: {self.current_prompts}")
        
        # ====================================================================
        # 主处理循环
        # ====================================================================
        self.is_running = True
        self.frame_count = 0
        self.processed_count = 0
        self.skipped_count = 0
        
        fps_timer = time.time()
        fps = 0.0
        
        print("\n[TerminalAgent] 开始处理... (按 'q' 退出)")
        print("-" * 70)
        
        try:
            while self.is_running:
                ret, frame = cap.read()
                
                if not ret:
                    print("\n[TerminalAgent] 视频读取完毕")
                    break
                
                # 处理帧
                start_time = time.time()
                tracked_objects, new_packets = self.process_frame(frame)
                process_time = time.time() - start_time
                
                # 计算 FPS
                if self.frame_count % 10 == 0:
                    fps = 10.0 / (time.time() - fps_timer + 1e-6)
                    fps_timer = time.time()
                
                # 可视化
                if show_visualization:
                    vis_frame = self._draw_visualization(
                        frame, tracked_objects, fps
                    )
                    cv2.imshow("Terminal Agent", vis_frame)
                    
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        print("\n[TerminalAgent] 用户退出")
                        break
                
                # 检查最大帧数限制
                if max_frames is not None and self.frame_count >= max_frames:
                    print(f"\n[TerminalAgent] 达到最大帧数限制: {max_frames}")
                    break
        
        finally:
            # ================================================================
            # 清理资源
            # ================================================================
            self.is_running = False
            cap.release()
            if show_visualization:
                cv2.destroyAllWindows()
        
        # ====================================================================
        # 打印统计信息
        # ====================================================================
        print("\n" + "=" * 70)
        print("处理统计")
        print("=" * 70)
        print(f"  总帧数: {self.frame_count}")
        print(f"  处理帧数: {self.processed_count}")
        print(f"  跳过帧数: {self.skipped_count}")
        print(f"  跳过率: {self.skipped_count / max(1, self.frame_count) * 100:.1f}%")
        print(f"  验证队列大小: {self.verification_queue.qsize()}")
        print("=" * 70)

    def get_queue_size(self) -> int:
        """获取验证队列大小"""
        return self.verification_queue.qsize()

    def get_next_verification_packet(self) -> Optional[VerificationPacket]:
        """从队列中获取下一个待验证数据包"""
        if not self.verification_queue.empty():
            return self.verification_queue.get()
        return None

    def stop(self) -> None:
        """停止处理循环"""
        self.is_running = False

    def reset(self) -> None:
        """重置 Agent 状态"""
        self.router.reset()
        self.tracker.reset()
        self.frame_count = 0
        self.processed_count = 0
        self.skipped_count = 0
        # 清空队列
        while not self.verification_queue.empty():
            self.verification_queue.get()
        print("[TerminalAgent] Agent 已重置")


# ============================================================================
# 单元测试
# ============================================================================
if __name__ == "__main__":
    """
    Terminal Agent 测试
    
    测试场景：
    1. 模拟模式（不加载检测器）
    2. 验证视觉路由和追踪器集成
    3. 验证队列机制
    """
    import argparse
    
    parser = argparse.ArgumentParser(description="Terminal Agent 测试")
    parser.add_argument(
        "--video", "-v",
        type=str,
        default="0",
        help="视频源：文件路径或摄像头索引"
    )
    parser.add_argument(
        "--enable-detector",
        action="store_true",
        help="启用 YOLO-World 检测器"
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="最大处理帧数"
    )
    args = parser.parse_args()
    
    # 处理视频源参数
    video_source = int(args.video) if args.video.isdigit() else args.video
    
    print("=" * 70)
    print("Terminal Agent 测试")
    print("=" * 70)
    
    # ========================================================================
    # 测试 1: 基础初始化
    # ========================================================================
    print("\n[测试 1] 初始化 Agent...")
    
    config = AgentConfig(
        motion_threshold=25,
        min_area_ratio=0.005,
        track_thresh=0.4,
    )
    
    agent = TerminalAgent(config=config, enable_detector=args.enable_detector)
    
    # ========================================================================
    # 测试 2: 模拟帧处理（如果未启用检测器）
    # ========================================================================
    if not args.enable_detector:
        print("\n[测试 2] 模拟帧处理...")
        
        # 创建模拟帧
        dummy_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        # 处理帧
        tracked, packets = agent.process_frame(dummy_frame)
        print(f"  追踪目标: {len(tracked)}, 新数据包: {len(packets)}")
        print(f"  队列大小: {agent.get_queue_size()}")
    
    # ========================================================================
    # 测试 3: 运行视频流处理
    # ========================================================================
    print("\n[测试 3] 运行视频流处理...")
    
    prompts = ["person", "car", "bicycle", "dog", "cat"]
    
    try:
        agent.run_loop(
            video_source=video_source,
            prompts=prompts,
            show_visualization=True,
            max_frames=args.max_frames
        )
    except Exception as e:
        print(f"错误: {e}")
    
    # ========================================================================
    # 测试 4: 检查队列内容
    # ========================================================================
    print("\n[测试 4] 检查验证队列...")
    queue_size = agent.get_queue_size()
    print(f"  队列中的数据包数量: {queue_size}")
    
    if queue_size > 0:
        print("  队列内容预览:")
        count = 0
        while count < min(5, queue_size):
            packet = agent.get_next_verification_packet()
            if packet:
                print(f"    - {packet.to_dict()}")
                count += 1
    
    print("\n" + "=" * 70)
    print("测试完成!")
    print("=" * 70)
