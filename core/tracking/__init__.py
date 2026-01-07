"""
Tracking 模块

提供多目标追踪相关的封装和工具类。
"""

from .byte_tracker_wrapper import (
    ByteTrackerWrapper,
    TrackedObject,
    TrackLifecycleState,
)

__all__ = [
    'ByteTrackerWrapper',
    'TrackedObject',
    'TrackLifecycleState',
]
