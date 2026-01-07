"""
目标检测器封装模块 (Detector Wrapper Module)
=============================================

本模块为具身智能端云协同分层感知架构提供统一的目标检测接口。
封装 YOLO-World 开放词汇检测器，实现任务驱动的零样本目标检测。

核心功能：
    - 抽象基类定义标准检测接口
    - YOLO-World 封装，支持动态文本提示词
    - 内存图像输入（无需保存到磁盘）
    - 统一的检测结果格式

架构位置：
    本模块位于感知层的最前端，作为"视觉初筛网"，
    接收来自视觉路由器筛选后的图像帧，
    根据边缘端下发的检测提示词进行广义目标搜索。

作者: Boyuan
日期: 2024-12
"""

import sys
import os
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch

# 添加 YOLO-World 到 Python 路径
# 注意：实际部署时应通过环境变量或配置文件设置
YOLO_WORLD_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "ExternalParts", "YOLO-World"
)
if YOLO_WORLD_PATH not in sys.path:
    sys.path.insert(0, YOLO_WORLD_PATH)

# 导入 yolo_world 模块以注册自定义模型到 mmyolo registry
# 必须在导入 mmengine/mmdet 之前完成
import yolo_world  # noqa: F401

# MMDetection 相关导入
from mmengine.config import Config
from mmengine.dataset import Compose
from mmengine.runner import load_checkpoint
from mmyolo.registry import MODELS  # 使用 mmyolo 的 registry
from mmdet.utils import get_test_pipeline_cfg


class BaseDetector(ABC):
    """
    目标检测器抽象基类
    
    定义目标检测器的标准接口，所有具体检测器实现都应继承此类。
    遵循依赖倒置原则（Dependency Inversion Principle），
    上层模块依赖抽象而非具体实现。
    
    这种设计便于：
        - 切换不同的检测器后端（YOLO-World, GroundingDINO 等）
        - 单元测试时使用 Mock 检测器
        - 未来扩展新的检测算法
    """
    
    @abstractmethod
    def detect(
        self, 
        image: np.ndarray, 
        prompts: List[str]
    ) -> List[Dict[str, Any]]:
        """
        对图像进行目标检测
        
        Args:
            image: 输入图像，OpenCV 格式的 numpy 数组
                   形状为 (H, W, C)，颜色空间为 BGR
            prompts: 检测提示词列表，如 ["cup", "bottle", "medicine"]
                    这些提示词由边缘端 LVLM 根据任务动态生成
        
        Returns:
            List[Dict[str, Any]]: 检测结果列表，每个元素包含：
                - 'bbox': List[float] - 边界框 [x1, y1, x2, y2]
                - 'score': float - 置信度分数 (0-1)
                - 'label': str - 检测到的类别标签
                - 'label_id': int - 类别在 prompts 中的索引
        
        Example:
            >>> detector = YOLOWorldWrapper(config)
            >>> results = detector.detect(image, ["person", "bottle"])
            >>> print(results[0])
            {'bbox': [100.5, 200.3, 300.1, 400.7], 'score': 0.85, 'label': 'bottle', 'label_id': 1}
        """
        pass
    
    @abstractmethod
    def update_prompts(self, prompts: List[str]) -> None:
        """
        更新检测提示词（用于优化多帧检测时的效率）
        
        某些检测器（如 YOLO-World）支持预编码文本特征，
        当提示词不变时，可以复用编码结果，提高效率。
        
        Args:
            prompts: 新的检测提示词列表
        """
        pass


class YOLOWorldWrapper(BaseDetector):
    """
    YOLO-World 开放词汇检测器封装
    
    YOLO-World 是一种高效的开放词汇目标检测器，
    能够根据自然语言提示词进行零样本（Zero-Shot）检测。
    
    核心特性：
        - 开放词汇：无需预定义类别，支持任意文本描述
        - 高效推理：相比 GroundingDINO 等模型速度更快
        - 文本重参数化：支持将文本编码"烘焙"到模型中
    
    在本架构中的作用：
        作为"视觉初筛网"，快速扫描全视野，
        根据边缘端下发的任务描述提取候选目标区域。
        后续由 ByteTrack 进行轨迹关联，
        再由 SVLM 进行精细语义验证。
    
    Attributes:
        model: YOLO-World 模型实例
        test_pipeline: 数据预处理流水线
        device: 计算设备
        conf_threshold: 置信度阈值
        iou_threshold: NMS IoU 阈值
        max_detections: 最大检测数量
        current_prompts: 当前已加载的提示词
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化 YOLO-World 检测器
        
        Args:
            config: 检测器配置字典，应包含以下键：
                - config_path: str - YOLO-World 配置文件路径
                - checkpoint_path: str - 模型权重文件路径
                - conf_threshold: float - 置信度阈值（默认 0.1）
                - iou_threshold: float - NMS IoU 阈值（默认 0.5）
                - max_detections: int - 最大检测数量（默认 100）
                - device: str - 计算设备（默认 "cuda:0"）
        
        Raises:
            FileNotFoundError: 配置文件或权重文件不存在
            RuntimeError: 模型初始化失败
        """
        # ========== 读取配置参数 ==========
        self.config_path = config.get('config_path', '')
        self.checkpoint_path = config.get('checkpoint_path', '')
        self.conf_threshold = config.get('conf_threshold', 0.1)
        self.iou_threshold = config.get('iou_threshold', 0.5)
        self.max_detections = config.get('max_detections', 100)
        self.device = config.get('device', 'cuda:0')
        
        # 处理相对路径（相对于 YOLO-World 目录）
        if not os.path.isabs(self.config_path):
            self.config_path = os.path.join(YOLO_WORLD_PATH, self.config_path)
        if not os.path.isabs(self.checkpoint_path):
            self.checkpoint_path = os.path.join(YOLO_WORLD_PATH, self.checkpoint_path)
        
        # 验证文件存在性
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(
                f"YOLO-World 配置文件未找到: '{self.config_path}'\n"
                f"请检查 config_path 配置是否正确。"
            )
        if not os.path.exists(self.checkpoint_path):
            raise FileNotFoundError(
                f"YOLO-World 权重文件未找到: '{self.checkpoint_path}'\n"
                f"请检查 checkpoint_path 配置是否正确，或下载对应的预训练权重。"
            )
        
        # ========== 加载 MMEngine 配置 ==========
        print(f"[YOLOWorldWrapper] 加载配置文件: {self.config_path}")
        self.mm_config = Config.fromfile(self.config_path)
        self.mm_config.load_from = self.checkpoint_path
        
        # ========== 初始化模型 ==========
        print(f"[YOLOWorldWrapper] 初始化模型，设备: {self.device}")
        
        # 保存当前工作目录
        original_cwd = os.getcwd()
        
        try:
            # 切换到 YOLO-World 目录（某些相对路径依赖需要）
            os.chdir(YOLO_WORLD_PATH)
            
            # 使用 init_detector 初始化模型
            # 需要提供一个假的 test_dataloader 配置来绕过数据集加载
            from mmdet.apis import init_detector
            
            # 创建一个简化的配置副本，移除数据集依赖
            # 使用 merge_from_dict 来覆盖数据集配置
            simple_test_dataset = dict(
                type='CocoDataset',
                data_root='.',
                ann_file='.',
                data_prefix=dict(img='.'),
                test_mode=True,
                pipeline=[]
            )
            
            # 尝试直接用 init_detector
            self.model = init_detector(
                self.mm_config,
                checkpoint=self.checkpoint_path,
                device=self.device
            )
        finally:
            # 恢复原始工作目录
            os.chdir(original_cwd)
        
        # ========== 构建数据预处理流水线 ==========
        # 获取测试流水线配置
        test_pipeline_cfg = get_test_pipeline_cfg(cfg=self.mm_config)
        
        # 关键修改：将图像加载方式改为从 numpy 数组加载
        # 原始配置使用 LoadImageFromFile，需要图像路径
        # 修改为 LoadImageFromNDArray，支持直接传入内存中的图像数组
        test_pipeline_cfg[0].type = 'mmdet.LoadImageFromNDArray'
        
        # 编译预处理流水线
        self.test_pipeline = Compose(test_pipeline_cfg)
        
        # ========== 初始化状态变量 ==========
        # 缓存当前提示词，用于检测提示词是否变化
        self.current_prompts: Optional[List[str]] = None
        # 格式化后的文本（用于模型输入）
        self._texts: Optional[List[List[str]]] = None
        
        print(f"[YOLOWorldWrapper] 初始化完成")
        print(f"  - 置信度阈值: {self.conf_threshold}")
        print(f"  - IoU 阈值: {self.iou_threshold}")
        print(f"  - 最大检测数: {self.max_detections}")
    
    def _format_prompts(self, prompts: List[str]) -> List[List[str]]:
        """
        将用户提示词转换为 YOLO-World 需要的格式
        
        YOLO-World 要求文本格式为 [[text1], [text2], ..., [' ']]
        最后的 [' '] 是一个特殊的背景类占位符
        
        Args:
            prompts: 原始提示词列表，如 ["cup", "bottle"]
        
        Returns:
            格式化后的文本列表，如 [["cup"], ["bottle"], [" "]]
        """
        # 将每个提示词包装为单元素列表，并添加背景类
        texts = [[t.strip()] for t in prompts] + [[' ']]
        return texts
    
    def update_prompts(self, prompts: List[str]) -> None:
        """
        更新检测提示词并重新参数化模型
        
        YOLO-World 的 reparameterize 方法会将文本特征"烘焙"到模型中，
        这样在后续推理时无需重复编码文本，提高效率。
        
        当检测同一组目标的多帧图像时，只需调用一次此方法。
        
        Args:
            prompts: 新的检测提示词列表
        """
        # 检查提示词是否变化
        if prompts == self.current_prompts:
            return  # 提示词未变，无需更新
        
        # 格式化提示词
        self._texts = self._format_prompts(prompts)
        
        # 重参数化模型（将文本特征编码到模型权重中）
        # 这是 YOLO-World 的核心优化，使得推理时无需运行文本编码器
        print(f"[YOLOWorldWrapper] 更新提示词: {prompts}")
        self.model.reparameterize(self._texts)
        
        # 缓存当前提示词
        self.current_prompts = prompts.copy()
    
    def detect(
        self, 
        image: np.ndarray, 
        prompts: List[str]
    ) -> List[Dict[str, Any]]:
        """
        对图像进行开放词汇目标检测
        
        检测流程：
            1. 检查并更新提示词（如有变化则重新参数化）
            2. 预处理图像（缩放、归一化等）
            3. 模型推理
            4. 后处理（置信度过滤、Top-K 筛选）
            5. 格式化输出
        
        Args:
            image: 输入图像，OpenCV 格式 (H, W, C)，BGR 颜色空间
            prompts: 检测提示词列表，如 ["medicine bottle", "white cup"]
        
        Returns:
            检测结果列表，每个元素是一个字典：
            {
                'bbox': [x1, y1, x2, y2],  # 边界框坐标
                'score': 0.85,              # 置信度
                'label': 'medicine bottle', # 类别标签
                'label_id': 0               # 类别索引
            }
        
        Note:
            - 图像应为 BGR 格式（OpenCV 默认格式）
            - 返回的边界框坐标是原始图像尺度上的像素坐标
            - 结果已按置信度降序排列
        """
        # ========== Step 1: 更新提示词 ==========
        # 如果提示词发生变化，需要重新参数化模型
        self.update_prompts(prompts)
        
        # ========== Step 2: 预处理图像 ==========
        # YOLO-World/simple_demo.py 中的处理方式：
        # image = image[:, :, [2, 1, 0]]  # BGR -> RGB
        # 但是 LoadImageFromNDArray 可能已经处理了这个转换
        # 为了安全，我们显式转换为 RGB
        image_rgb = image[:, :, ::-1]  # BGR -> RGB
        
        # 构建数据信息字典
        data_info = dict(
            img=image_rgb,       # RGB 图像
            img_id=0,           # 图像 ID（用于批处理时区分）
            texts=self._texts   # 格式化后的文本提示词
        )
        
        # 执行预处理流水线（缩放、填充、归一化等）
        data_info = self.test_pipeline(data_info)
        
        # 构建模型输入批次
        # inputs: 预处理后的图像张量
        # data_samples: 包含元信息的数据样本
        data_batch = dict(
            inputs=data_info['inputs'].unsqueeze(0),  # 添加 batch 维度
            data_samples=[data_info['data_samples']]
        )
        
        # ========== Step 3: 模型推理 ==========
        # 使用 torch.no_grad() 禁用梯度计算，节省显存
        with torch.no_grad():
            output = self.model.test_step(data_batch)[0]
        
        # 获取预测实例
        pred_instances = output.pred_instances
        
        # ========== Step 4: 后处理 ==========
        # 4.1 置信度过滤
        # 过滤掉分数低于阈值的检测框
        # 注意：初筛阈值设置较低以保证召回率
        score_mask = pred_instances.scores.float() > self.conf_threshold
        pred_instances = pred_instances[score_mask]
        
        # 4.2 Top-K 筛选
        # 如果检测数量超过最大限制，只保留置信度最高的
        if len(pred_instances.scores) > self.max_detections:
            topk_indices = pred_instances.scores.float().topk(self.max_detections)[1]
            pred_instances = pred_instances[topk_indices]
        
        # 4.3 转移到 CPU 并转为 numpy
        pred_instances = pred_instances.cpu().numpy()
        
        # ========== Step 5: 格式化输出 ==========
        results = []
        
        # 提取检测结果
        bboxes = pred_instances['bboxes']   # 边界框 (N, 4)
        labels = pred_instances['labels']    # 类别索引 (N,)
        scores = pred_instances['scores']    # 置信度 (N,)
        
        for i in range(len(bboxes)):
            label_id = int(labels[i])
            
            # 将类别索引映射回原始文本
            # 注意：_texts 最后一个是背景类 [' ']，需要排除
            if label_id < len(prompts):
                label_text = prompts[label_id]
            else:
                label_text = "unknown"
            
            result = {
                'bbox': bboxes[i].tolist(),      # 转为 Python list
                'score': float(scores[i]),        # 转为 Python float
                'label': label_text,              # 类别文本
                'label_id': label_id              # 类别索引
            }
            results.append(result)
        
        # 按置信度降序排列
        results.sort(key=lambda x: x['score'], reverse=True)
        
        return results
    
    def detect_batch(
        self, 
        images: List[np.ndarray], 
        prompts: List[str]
    ) -> List[List[Dict[str, Any]]]:
        """
        批量检测多张图像（用于多摄像头场景）
        
        Args:
            images: 图像列表，每个图像为 BGR 格式的 numpy 数组
            prompts: 检测提示词列表
        
        Returns:
            List[List[Dict]]: 每张图像的检测结果列表
        
        Note:
            当前实现为简单循环，未来可优化为真正的批处理
        """
        # TODO: 实现真正的批量推理以提高效率
        results = []
        for image in images:
            result = self.detect(image, prompts)
            results.append(result)
        return results
    
    def warmup(self, image_size: tuple = (640, 480)) -> None:
        """
        模型预热
        
        在正式推理前进行预热，确保 CUDA 初始化完成，
        使后续推理时间更稳定。
        
        Args:
            image_size: 预热图像尺寸 (width, height)
        """
        print("[YOLOWorldWrapper] 模型预热中...")
        
        # 创建随机图像
        dummy_image = np.random.randint(
            0, 255, 
            (image_size[1], image_size[0], 3), 
            dtype=np.uint8
        )
        
        # 执行一次推理
        _ = self.detect(dummy_image, ["person", "object"])
        
        print("[YOLOWorldWrapper] 预热完成")


# ==================== 工厂函数 ====================
def create_detector(detector_type: str, config: Dict[str, Any]) -> BaseDetector:
    """
    检测器工厂函数
    
    根据类型字符串创建对应的检测器实例。
    便于配置文件驱动的动态实例化。
    
    Args:
        detector_type: 检测器类型，支持 "yolo_world"
        config: 检测器配置字典
    
    Returns:
        BaseDetector: 检测器实例
    
    Raises:
        ValueError: 不支持的检测器类型
    """
    detectors = {
        'yolo_world': YOLOWorldWrapper,
        'yolo_world_s': YOLOWorldWrapper,
        'yolo_world_m': YOLOWorldWrapper,
        'yolo_world_l': YOLOWorldWrapper,
        'yolo_world_x': YOLOWorldWrapper,
    }
    
    if detector_type.lower() not in detectors:
        raise ValueError(
            f"不支持的检测器类型: '{detector_type}'\n"
            f"支持的类型: {list(detectors.keys())}"
        )
    
    return detectors[detector_type.lower()](config)


# ==================== 测试代码 ====================
if __name__ == "__main__":
    """
    检测器封装测试
    
    验证 YOLO-World 封装是否正常工作
    """
    import cv2
    
    print("=" * 60)
    print("YOLO-World 检测器封装测试")
    print("=" * 60)
    
    # 测试配置
    config = {
        'config_path': 'configs/pretrain/yolo_world_v2_l_vlpan_bn_2e-3_100e_4x8gpus_obj365v1_goldg_train_1280ft_lvis_minival.py',
        'checkpoint_path': 'weights/yolo_world_v2_l_obj365v1_goldg_cc3mlite_pretrain_1280ft-ca93cc83.pth',
        'conf_threshold': 0.1,
        'iou_threshold': 0.5,
        'max_detections': 100,
        'device': 'cuda:0'
    }
    
    # 测试图像路径
    test_image_path = os.path.join(YOLO_WORLD_PATH, 'demo', 'sample_images', 'bus.jpg')
    
    if not os.path.exists(test_image_path):
        print(f"测试图像不存在: {test_image_path}")
        print("请确保 YOLO-World 目录结构完整")
        exit(1)
    
    try:
        # 初始化检测器
        print("\n[1] 初始化检测器...")
        detector = YOLOWorldWrapper(config)
        
        # 模型预热
        print("\n[2] 模型预热...")
        detector.warmup()
        
        # 加载测试图像
        print(f"\n[3] 加载测试图像: {test_image_path}")
        image = cv2.imread(test_image_path)
        print(f"    图像尺寸: {image.shape}")
        
        # 执行检测
        print("\n[4] 执行检测...")
        prompts = ["person", "bus", "car"]
        results = detector.detect(image, prompts)
        
        # 打印结果
        print(f"\n[5] 检测结果 (共 {len(results)} 个目标):")
        for i, det in enumerate(results):
            print(f"    [{i+1}] {det['label']}: score={det['score']:.3f}, bbox={det['bbox']}")
        
        print("\n" + "=" * 60)
        print("✓ YOLO-World 检测器测试通过!")
        print("=" * 60)
        
    except FileNotFoundError as e:
        print(f"✗ 文件未找到: {e}")
    except Exception as e:
        import traceback
        print(f"✗ 发生异常: {type(e).__name__}: {e}")
        traceback.print_exc()
