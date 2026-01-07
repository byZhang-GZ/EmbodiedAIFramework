#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ByteTrack 追踪器封装类

本模块提供了对 ByteTrack 多目标追踪算法的高级封装，支持：
1. 与上游 YOLO-World 检测器的无缝集成
2. 类别标签的保留与恢复（解决 ByteTrack 类别无关的问题）
3. Track ID 生命周期状态管理（支持端云协同逻辑）

Author: EmbodiedAI Framework
Date: 2026-01-07
"""

import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from enum import Enum
import numpy as np

# ============================================================================
# 路径注入：必须在导入 yolox 模块之前完成
# ============================================================================
# 获取当前文件所在目录，计算 ByteTrack 源码的绝对路径
_CURRENT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _CURRENT_DIR.parent.parent  # EmbodiedAIFramework 根目录
_BYTETRACK_PATH = _PROJECT_ROOT / "ExternalParts" / "ByteTrack"

# 将 ByteTrack 路径添加到 sys.path
if str(_BYTETRACK_PATH) not in sys.path:
    sys.path.insert(0, str(_BYTETRACK_PATH))

# 现在可以安全导入 yolox 模块
from yolox.tracker.byte_tracker import BYTETracker, STrack


# ============================================================================
# 状态枚举与数据结构定义
# ============================================================================
class TrackLifecycleState(Enum):
    """Track ID 的生命周期状态枚举"""
    PENDING_VERIFICATION = "PENDING_VERIFICATION"  # 首现，等待 SVLM 验证
    CONFIRMED = "CONFIRMED"                        # 已确认
    EXCLUDED = "EXCLUDED"                          # 已排除（如误检）


@dataclass
class TrackedObject:
    """追踪目标的数据结构"""
    track_id: int
    bbox: np.ndarray        # [x1, y1, x2, y2]
    score: float
    label_id: int           # 类别 ID
    lifecycle_state: str    # 生命周期状态
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            'track_id': self.track_id,
            'bbox': self.bbox.tolist(),
            'score': self.score,
            'label_id': self.label_id,
            'lifecycle_state': self.lifecycle_state
        }


class ByteTrackerArgs:
    """
    ByteTracker 参数封装类
    
    BYTETracker 需要一个具有特定属性的 args 对象，
    这里我们创建一个简单的类来模拟 argparse.Namespace
    """
    def __init__(self, config: dict):
        self.track_thresh = config.get('track_thresh', 0.5)
        self.track_buffer = config.get('track_buffer', 30)
        self.match_thresh = config.get('match_thresh', 0.8)
        self.mot20 = config.get('mot20', False)


# ============================================================================
# 核心封装类
# ============================================================================
class ByteTrackerWrapper:
    """
    ByteTrack 追踪器的高级封装类
    
    功能特性：
    1. 接收 YOLO-World 格式的检测结果 [x1, y1, x2, y2, score, label_id]
    2. 执行多目标追踪并保留类别标签
    3. 管理每个 Track ID 的生命周期状态
    4. 识别新出现和消失的目标，支持端云协同触发
    
    Attributes:
        tracker (BYTETracker): 底层 ByteTrack 追踪器实例
        tracks_state (dict): Track ID -> 生命周期状态的映射
        frame_rate (int): 视频帧率
        previous_track_ids (set): 上一帧的 Track ID 集合
    """
    
    def __init__(self, config: dict):
        """
        初始化追踪器
        
        Args:
            config (dict): 配置字典，支持以下参数：
                - track_thresh (float): 追踪置信度阈值，默认 0.5
                - track_buffer (int): 丢失目标的缓存帧数，默认 30
                - match_thresh (float): 匹配阈值，默认 0.8
                - mot20 (bool): 是否使用 MOT20 模式，默认 False
                - frame_rate (int): 视频帧率，默认 30
        """
        # 解析配置参数
        self.config = config
        self.frame_rate = config.get('frame_rate', 30)
        
        # 创建 ByteTracker 参数对象
        args = ByteTrackerArgs(config)
        
        # 初始化底层追踪器
        self.tracker = BYTETracker(args, frame_rate=self.frame_rate)
        
        # 初始化生命周期状态字典
        # key: track_id (int), value: lifecycle_state (str)
        self.tracks_state: Dict[int, str] = {}
        
        # 记录上一帧的 Track ID 集合，用于识别新目标和消失目标
        self.previous_track_ids: set = set()
        
        # 类别标签缓存：用于跨帧保持标签一致性
        self.track_labels: Dict[int, int] = {}
        
        print(f"[ByteTrackerWrapper] 初始化完成")
        print(f"  - track_thresh: {args.track_thresh}")
        print(f"  - track_buffer: {args.track_buffer}")
        print(f"  - match_thresh: {args.match_thresh}")
        print(f"  - mot20: {args.mot20}")
        print(f"  - frame_rate: {self.frame_rate}")

    def update(
        self,
        detection_results: np.ndarray,
        img_info: Tuple[int, int],
        img_size: Tuple[int, int]
    ) -> List[TrackedObject]:
        """
        执行追踪更新
        
        Args:
            detection_results (np.ndarray): 检测结果，形状为 (N, 6)
                格式：[x1, y1, x2, y2, score, label_id]
            img_info (tuple): 原始图像尺寸 (height, width)
            img_size (tuple): 模型输入尺寸 (height, width)
            
        Returns:
            List[TrackedObject]: 追踪到的目标列表，每个目标包含：
                - track_id: 追踪 ID
                - bbox: 边界框 [x1, y1, x2, y2]
                - score: 置信度
                - label_id: 类别标签
                - lifecycle_state: 生命周期状态
        """
        if detection_results is None or len(detection_results) == 0:
            # 无检测结果时，仍需调用 tracker.update 以更新内部状态
            empty_detections = np.empty((0, 5), dtype=np.float32)
            self.tracker.update(empty_detections, img_info, img_size)
            return []
        
        # 确保输入是 numpy 数组
        if not isinstance(detection_results, np.ndarray):
            detection_results = np.array(detection_results, dtype=np.float32)
        
        # ====================================================================
        # 格式适配：提取 ByteTrack 需要的数据
        # ====================================================================
        # ByteTrack 只需要 [x1, y1, x2, y2, score]
        detections_for_tracker = detection_results[:, :5].copy()
        
        # 保存原始检测的类别标签，用于后续恢复
        detection_labels = detection_results[:, 5].astype(int) if detection_results.shape[1] > 5 else np.zeros(len(detection_results), dtype=int)
        detection_bboxes_original = detection_results[:, :4].copy()
        
        # 计算缩放因子：ByteTrack 内部会将检测框从 img_size 缩放到 img_info
        # scale = min(img_size[0] / img_h, img_size[1] / img_w)
        # 输出的 track.tlbr 是原始图像坐标（已经除以 scale）
        img_h, img_w = img_info[0], img_info[1]
        scale = min(img_size[0] / float(img_h), img_size[1] / float(img_w))
        
        # 将检测框也转换到原始图像坐标系，用于后续 IOU 匹配
        detection_bboxes_scaled = detection_bboxes_original / scale
        
        # ====================================================================
        # 执行追踪
        # ====================================================================
        online_tracks: List[STrack] = self.tracker.update(
            detections_for_tracker, img_info, img_size
        )
        
        # ====================================================================
        # 类别找回 (Critical): 将 label_id 重新映射回 Track 对象
        # ====================================================================
        tracked_objects = []
        
        for track in online_tracks:
            track_id = track.track_id
            track_bbox = track.tlbr.copy()  # [x1, y1, x2, y2]，已在原始图像坐标系
            track_score = track.score
            
            # ================================================================
            # 关键修复：将 bbox 裁剪到图像边界内
            # ByteTrack 的卡尔曼滤波器预测可能产生超界坐标
            # ================================================================
            track_bbox[0] = np.clip(track_bbox[0], 0, img_w)  # x1
            track_bbox[1] = np.clip(track_bbox[1], 0, img_h)  # y1
            track_bbox[2] = np.clip(track_bbox[2], 0, img_w)  # x2
            track_bbox[3] = np.clip(track_bbox[3], 0, img_h)  # y2
            
            # 尝试通过 IOU 匹配找回类别标签
            # 注意：track_bbox 和 detection_bboxes_scaled 都是原始图像坐标系
            label_id = self._recover_label(
                track_bbox, detection_bboxes_scaled, detection_labels, track_id
            )
            
            # 获取生命周期状态（如果不存在则标记为 PENDING）
            lifecycle_state = self.tracks_state.get(
                track_id, TrackLifecycleState.PENDING_VERIFICATION.value
            )
            
            tracked_obj = TrackedObject(
                track_id=track_id,
                bbox=track_bbox,
                score=track_score,
                label_id=label_id,
                lifecycle_state=lifecycle_state
            )
            tracked_objects.append(tracked_obj)
        
        return tracked_objects

    def _recover_label(
        self,
        track_bbox: np.ndarray,
        detection_bboxes: np.ndarray,
        detection_labels: np.ndarray,
        track_id: int
    ) -> int:
        """
        通过坐标匹配恢复类别标签
        
        使用 IOU（交并比）计算找到与 track 最匹配的检测框，
        并将其类别标签赋给该 track。如果匹配失败，则使用缓存的历史标签。
        
        Args:
            track_bbox: Track 的边界框 [x1, y1, x2, y2]
            detection_bboxes: 所有检测框 (N, 4)
            detection_labels: 所有检测的类别标签 (N,)
            track_id: 当前 Track 的 ID
            
        Returns:
            int: 恢复的类别标签 ID
        """
        if len(detection_bboxes) == 0:
            # 无检测框，使用缓存的历史标签
            return self.track_labels.get(track_id, -1)
        
        # 计算 IOU
        ious = self._compute_iou(track_bbox, detection_bboxes)
        
        # 找到最大 IOU 对应的检测
        best_idx = np.argmax(ious)
        best_iou = ious[best_idx]
        
        # IOU 阈值：只有足够高的 IOU 才认为是同一目标
        IOU_THRESHOLD = 0.3
        
        if best_iou >= IOU_THRESHOLD:
            label_id = detection_labels[best_idx]
            # 更新标签缓存
            self.track_labels[track_id] = label_id
            return label_id
        else:
            # IOU 不够高，使用缓存的历史标签
            return self.track_labels.get(track_id, -1)

    def _compute_iou(
        self,
        box: np.ndarray,
        boxes: np.ndarray
    ) -> np.ndarray:
        """
        计算一个框与多个框的 IOU
        
        Args:
            box: 单个边界框 [x1, y1, x2, y2]
            boxes: 多个边界框 (N, 4)
            
        Returns:
            np.ndarray: IOU 值数组 (N,)
        """
        # 计算交集区域
        x1 = np.maximum(box[0], boxes[:, 0])
        y1 = np.maximum(box[1], boxes[:, 1])
        x2 = np.minimum(box[2], boxes[:, 2])
        y2 = np.minimum(box[3], boxes[:, 3])
        
        # 计算交集面积
        inter_width = np.maximum(0, x2 - x1)
        inter_height = np.maximum(0, y2 - y1)
        inter_area = inter_width * inter_height
        
        # 计算各自面积
        box_area = (box[2] - box[0]) * (box[3] - box[1])
        boxes_area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        
        # 计算 IOU
        union_area = box_area + boxes_area - inter_area
        iou = np.where(union_area > 0, inter_area / union_area, 0)
        
        return iou

    def process_track_lifecycle(
        self,
        current_tracks: List[TrackedObject]
    ) -> Dict[str, Any]:
        """
        处理 Track 生命周期，识别新目标和消失目标
        
        这是业务逻辑的核心方法。对比上一帧和当前帧的 Track ID：
        - 新目标 (New)：首次出现的 ID，状态设为 PENDING_VERIFICATION
        - 消失目标 (Lost)：不再存在的 ID，从状态字典中移除
        
        Args:
            current_tracks (List[TrackedObject]): 当前帧的追踪目标列表
            
        Returns:
            Dict[str, Any]: 包含以下键：
                - current_tracks: 当前所有目标（已更新状态）
                - new_tracks: 本帧新出现的目标列表（需要触发 SVLM 验证）
                - lost_track_ids: 本帧消失的 Track ID 列表
        """
        # 获取当前帧的 Track ID 集合
        current_track_ids = {track.track_id for track in current_tracks}
        
        # ====================================================================
        # 识别新目标 (New Tracks)
        # ====================================================================
        new_track_ids = current_track_ids - self.previous_track_ids
        new_tracks = []
        
        for track in current_tracks:
            if track.track_id in new_track_ids:
                # 首次出现的目标，设置为 PENDING_VERIFICATION
                self.tracks_state[track.track_id] = TrackLifecycleState.PENDING_VERIFICATION.value
                track.lifecycle_state = TrackLifecycleState.PENDING_VERIFICATION.value
                new_tracks.append(track)
            else:
                # 已存在的目标，更新其状态
                track.lifecycle_state = self.tracks_state.get(
                    track.track_id, 
                    TrackLifecycleState.CONFIRMED.value
                )
        
        # ====================================================================
        # 识别消失目标 (Lost Tracks)
        # ====================================================================
        lost_track_ids = self.previous_track_ids - current_track_ids
        
        # 从状态字典中移除消失的 Track
        for track_id in lost_track_ids:
            if track_id in self.tracks_state:
                del self.tracks_state[track_id]
            # 同时清理标签缓存
            if track_id in self.track_labels:
                del self.track_labels[track_id]
        
        # ====================================================================
        # 更新上一帧的 Track ID 集合
        # ====================================================================
        self.previous_track_ids = current_track_ids.copy()
        
        return {
            'current_tracks': current_tracks,
            'new_tracks': new_tracks,
            'lost_track_ids': list(lost_track_ids)
        }

    def confirm_track(self, track_id: int) -> bool:
        """
        确认一个 Track（由 SVLM 验证通过后调用）
        
        Args:
            track_id (int): 要确认的 Track ID
            
        Returns:
            bool: 是否成功确认
        """
        if track_id in self.tracks_state:
            self.tracks_state[track_id] = TrackLifecycleState.CONFIRMED.value
            return True
        return False

    def exclude_track(self, track_id: int) -> bool:
        """
        排除一个 Track（由 SVLM 判定为误检后调用）
        
        Args:
            track_id (int): 要排除的 Track ID
            
        Returns:
            bool: 是否成功排除
        """
        if track_id in self.tracks_state:
            self.tracks_state[track_id] = TrackLifecycleState.EXCLUDED.value
            return True
        return False

    def get_track_state(self, track_id: int) -> Optional[str]:
        """
        获取指定 Track 的生命周期状态
        
        Args:
            track_id (int): Track ID
            
        Returns:
            Optional[str]: 生命周期状态，如果不存在则返回 None
        """
        return self.tracks_state.get(track_id)

    def get_all_states(self) -> Dict[int, str]:
        """
        获取所有 Track 的生命周期状态
        
        Returns:
            Dict[int, str]: Track ID -> 状态 的映射
        """
        return self.tracks_state.copy()

    def reset(self):
        """重置追踪器状态"""
        # 重新初始化底层追踪器
        args = ByteTrackerArgs(self.config)
        self.tracker = BYTETracker(args, frame_rate=self.frame_rate)
        
        # 清空状态
        self.tracks_state.clear()
        self.previous_track_ids.clear()
        self.track_labels.clear()
        
        print("[ByteTrackerWrapper] 追踪器已重置")


# ============================================================================
# 单元测试
# ============================================================================
if __name__ == "__main__":
    print("=" * 70)
    print("ByteTrackerWrapper 单元测试")
    print("=" * 70)
    
    # ========================================================================
    # 1. 配置初始化
    # ========================================================================
    config = {
        'track_thresh': 0.5,
        'track_buffer': 30,
        'match_thresh': 0.8,
        'mot20': False,
        'frame_rate': 30
    }
    
    print("\n[测试 1] 初始化追踪器...")
    wrapper = ByteTrackerWrapper(config)
    print("✓ 追踪器初始化成功")
    
    # ========================================================================
    # 2. 模拟 5 帧连续的 YOLO 检测数据
    # ========================================================================
    # 模拟场景：
    # - 人（label=0）从左向右移动
    # - 车（label=2）静止
    # - 狗（label=16）在第3帧出现并持续到第5帧
    # - 人在第5帧消失
    
    # 图像信息
    img_info = (720, 1280)  # 原始图像尺寸 (H, W)
    img_size = (640, 640)   # 模型输入尺寸
    
    # Frame 1: 人和车
    frame1_detections = np.array([
        [100, 200, 200, 400, 0.95, 0],   # 人
        [500, 300, 600, 400, 0.88, 2],   # 车
    ], dtype=np.float32)
    
    # Frame 2: 人向右移动，车静止
    frame2_detections = np.array([
        [120, 200, 220, 400, 0.93, 0],   # 人移动
        [500, 300, 600, 400, 0.87, 2],   # 车静止
    ], dtype=np.float32)
    
    # Frame 3: 人继续移动，车静止，新增狗
    frame3_detections = np.array([
        [140, 200, 240, 400, 0.92, 0],   # 人
        [500, 300, 600, 400, 0.86, 2],   # 车
        [300, 350, 380, 420, 0.75, 16],  # 新增：狗
    ], dtype=np.float32)
    
    # Frame 4: 狗继续出现（会被激活为正式 Track）
    frame4_detections = np.array([
        [160, 200, 260, 400, 0.91, 0],   # 人
        [500, 300, 600, 400, 0.85, 2],   # 车
        [310, 350, 390, 420, 0.78, 16],  # 狗（移动一点）
    ], dtype=np.float32)
    
    # Frame 5: 人消失，车和狗继续
    frame5_detections = np.array([
        [500, 300, 600, 400, 0.84, 2],   # 车
        [320, 350, 400, 420, 0.80, 16],  # 狗
    ], dtype=np.float32)
    
    all_frames = [
        ("Frame 1", frame1_detections),
        ("Frame 2", frame2_detections),
        ("Frame 3", frame3_detections),
        ("Frame 4", frame4_detections),
        ("Frame 5", frame5_detections),
    ]
    
    # ========================================================================
    # 3. 运行追踪测试
    # ========================================================================
    print("\n[测试 2] 运行多帧追踪...")
    print("-" * 70)
    
    for frame_name, detections in all_frames:
        print(f"\n>>> {frame_name}")
        print(f"  输入检测数量: {len(detections)}")
        
        # 执行追踪
        tracked_objects = wrapper.update(detections, img_info, img_size)
        print(f"  追踪到目标数: {len(tracked_objects)}")
        
        # 处理生命周期
        lifecycle_result = wrapper.process_track_lifecycle(tracked_objects)
        
        # 输出当前追踪结果
        print(f"  当前追踪目标:")
        for obj in lifecycle_result['current_tracks']:
            print(f"    - Track ID: {obj.track_id}, "
                  f"Label: {obj.label_id}, "
                  f"Score: {obj.score:.2f}, "
                  f"State: {obj.lifecycle_state}, "
                  f"BBox: [{obj.bbox[0]:.0f}, {obj.bbox[1]:.0f}, {obj.bbox[2]:.0f}, {obj.bbox[3]:.0f}]")
        
        # 输出新出现的目标
        if lifecycle_result['new_tracks']:
            print(f"  ★ 新出现目标 (需触发 SVLM 验证):")
            for new_track in lifecycle_result['new_tracks']:
                print(f"    - Track ID: {new_track.track_id}, "
                      f"Label: {new_track.label_id}, "
                      f"State: {new_track.lifecycle_state}")
        
        # 输出消失的目标
        if lifecycle_result['lost_track_ids']:
            print(f"  ✗ 消失目标: {lifecycle_result['lost_track_ids']}")
    
    # ========================================================================
    # 4. 测试状态管理
    # ========================================================================
    print("\n[测试 3] 测试状态管理...")
    print("-" * 70)
    
    # 获取所有状态
    all_states = wrapper.get_all_states()
    print(f"当前所有 Track 状态: {all_states}")
    
    # 模拟 SVLM 确认某个 Track
    if all_states:
        first_track_id = list(all_states.keys())[0]
        wrapper.confirm_track(first_track_id)
        print(f"已确认 Track {first_track_id}, 新状态: {wrapper.get_track_state(first_track_id)}")
    
    # ========================================================================
    # 5. 测试重置
    # ========================================================================
    print("\n[测试 4] 测试追踪器重置...")
    print("-" * 70)
    wrapper.reset()
    print(f"重置后状态数量: {len(wrapper.get_all_states())}")
    
    print("\n" + "=" * 70)
    print("所有测试完成!")
    print("=" * 70)
