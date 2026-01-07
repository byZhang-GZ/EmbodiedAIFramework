"""
YOLO-World 模型加载与检测测试
==============================

本测试脚本用于验证 YOLOWorldWrapper 封装类的正确性，
包括模型加载、目标检测、结果可视化等功能。

测试流程：
    1. 加载配置文件
    2. 初始化 YOLO-World 检测器
    3. 读取测试图像
    4. 执行目标检测
    5. 可视化检测结果
    6. 保存输出图像

作者: Boyuan
日期: 2024-12
"""

import os
import sys

# ========== 添加项目根目录到 Python 路径 ==========
# 获取当前脚本所在目录
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# 项目根目录（test 目录的上一级）
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
# 添加到 sys.path
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import cv2
import numpy as np

# 导入项目模块
from utils.config_loader import load_config, get_nested_value
from core.perception.detector_wrapper import YOLOWorldWrapper


def draw_detections(
    image: np.ndarray, 
    detections: list, 
    color: tuple = (0, 255, 0),
    thickness: int = 2,
    font_scale: float = 0.6
) -> np.ndarray:
    """
    在图像上绘制检测结果
    
    Args:
        image: 输入图像 (BGR 格式)
        detections: 检测结果列表，每个元素包含 bbox, score, label
        color: 边界框颜色 (B, G, R)
        thickness: 边界框线宽
        font_scale: 文字大小
    
    Returns:
        绘制了检测框的图像
    """
    # 复制图像，避免修改原图
    output = image.copy()
    
    for det in detections:
        # 获取边界框坐标
        bbox = det['bbox']
        x1, y1, x2, y2 = [int(coord) for coord in bbox]
        
        # 获取标签和置信度
        label = det['label']
        score = det['score']
        
        # 绘制边界框
        cv2.rectangle(output, (x1, y1), (x2, y2), color, thickness)
        
        # 准备标签文本
        label_text = f"{label}: {score:.2f}"
        
        # 计算文本大小
        (text_width, text_height), baseline = cv2.getTextSize(
            label_text, 
            cv2.FONT_HERSHEY_SIMPLEX, 
            font_scale, 
            thickness
        )
        
        # 绘制标签背景（提高文字可读性）
        cv2.rectangle(
            output,
            (x1, y1 - text_height - 10),
            (x1 + text_width + 5, y1),
            color,
            -1  # 填充
        )
        
        # 绘制标签文本
        cv2.putText(
            output,
            label_text,
            (x1 + 2, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 0),  # 黑色文字
            thickness
        )
    
    return output


def main():
    """
    主测试函数
    """
    print("=" * 60)
    print("YOLO-World 模型加载与检测测试")
    print("=" * 60)
    
    # ========== Step 1: 定义路径 ==========
    # 输入图像路径
    input_image_path = os.path.join(SCRIPT_DIR, "Test_Yolo_Demo.jpeg")
    
    # 输出目录
    output_dir = os.path.join(PROJECT_ROOT, "Test_result")
    
    # 输出文件路径
    output_image_path = os.path.join(output_dir, "result.jpg")
    
    # 配置文件路径
    config_path = os.path.join(PROJECT_ROOT, "configs", "terminal_config.yaml")
    
    print(f"\n[路径配置]")
    print(f"  输入图像: {input_image_path}")
    print(f"  输出目录: {output_dir}")
    print(f"  输出文件: {output_image_path}")
    print(f"  配置文件: {config_path}")
    
    # ========== Step 2: 创建输出目录 ==========
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"\n[INFO] 创建输出目录: {output_dir}")
    
    # ========== Step 3: 加载配置 ==========
    print(f"\n[Step 1] 加载配置文件...")
    
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    
    config = load_config(config_path)
    
    # 获取检测器配置
    detector_config = config['perception']['detector']
    
    # 添加 device 配置（从 system 中获取）
    detector_config['device'] = config['system']['device']
    
    print(f"  配置加载成功")
    print(f"  设备: {detector_config['device']}")
    print(f"  置信度阈值: {detector_config['conf_threshold']}")
    
    # ========== Step 4: 初始化检测器 ==========
    print(f"\n[Step 2] 初始化 YOLO-World 检测器...")
    
    try:
        detector = YOLOWorldWrapper(detector_config)
        print(f"  检测器初始化成功")
    except FileNotFoundError as e:
        print(f"  [ERROR] 模型文件未找到: {e}")
        print(f"  请确保已下载 YOLO-World 权重文件")
        raise
    
    # 模型预热
    print(f"\n[Step 3] 模型预热...")
    detector.warmup()
    print(f"  预热完成")
    
    # ========== Step 5: 读取测试图像 ==========
    print(f"\n[Step 4] 读取测试图像...")
    
    if not os.path.exists(input_image_path):
        raise FileNotFoundError(
            f"测试图像不存在: {input_image_path}\n"
            f"请确保 test/ 目录下有 Test_Yolo_Demo.jpeg 文件"
        )
    
    image = cv2.imread(input_image_path)
    
    if image is None:
        raise ValueError(
            f"图像读取失败: {input_image_path}\n"
            f"请检查图像文件是否损坏或格式不支持"
        )
    
    print(f"  图像尺寸: {image.shape[1]} x {image.shape[0]} (宽 x 高)")
    print(f"  通道数: {image.shape[2]}")
    
    # ========== Step 6: 定义检测提示词 ==========
    # 根据测试图像内容定义提示词
    prompts = ['person', 'bicycle', 'car', 'bus', 'motorcycle', 'dog', 'cat']
    
    print(f"\n[Step 5] 检测提示词: {prompts}")
    
    # ========== Step 7: 执行检测 ==========
    print(f"\n[Step 6] 执行目标检测...")
    
    import time
    start_time = time.time()
    
    detections = detector.detect(image, prompts)
    
    elapsed_time = time.time() - start_time
    
    print(f"  检测完成，耗时: {elapsed_time:.3f} 秒")
    print(f"  检测到 {len(detections)} 个目标")
    
    # 打印检测结果详情
    if len(detections) > 0:
        print(f"\n[检测结果详情]")
        for i, det in enumerate(detections):
            bbox = det['bbox']
            print(f"  [{i+1}] {det['label']}")
            print(f"      置信度: {det['score']:.3f}")
            print(f"      边界框: [{bbox[0]:.1f}, {bbox[1]:.1f}, {bbox[2]:.1f}, {bbox[3]:.1f}]")
    else:
        print(f"\n[WARN] 未检测到任何目标，请检查:")
        print(f"  1. 提示词是否与图像内容匹配")
        print(f"  2. 置信度阈值是否设置过高")
    
    # ========== Step 8: 可视化绘制 ==========
    print(f"\n[Step 7] 绘制可视化结果...")
    
    # 绘制检测框
    result_image = draw_detections(image, detections)
    
    # 在图像上添加统计信息
    info_text = f"Detected: {len(detections)} objects | Time: {elapsed_time:.2f}s"
    cv2.putText(
        result_image,
        info_text,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),  # 黄色
        2
    )
    
    print(f"  绘制完成")
    
    # ========== Step 9: 保存结果 ==========
    print(f"\n[Step 8] 保存结果图像...")
    
    success = cv2.imwrite(output_image_path, result_image)
    
    if success:
        print(f"  保存成功: {output_image_path}")
    else:
        raise RuntimeError(f"图像保存失败: {output_image_path}")
    
    # ========== 测试完成 ==========
    print("\n" + "=" * 60)
    print(f"✓ 测试完成！结果已保存至 {output_image_path}")
    print("=" * 60)
    
    return detections


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n[ERROR] 测试失败: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
