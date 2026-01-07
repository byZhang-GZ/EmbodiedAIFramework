"""
Cognitive 模块

提供慢系统（云端认知）相关的组件。
"""

from .mock_worker import (
    MockCognitiveWorker,
    VerificationResult,
)

__all__ = [
    'MockCognitiveWorker',
    'VerificationResult',
]
