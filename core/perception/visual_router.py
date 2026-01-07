"""
视觉路由模块 (Visual Router Module)
===================================

本模块实现端云协同分层感知架构中的"视觉路由"功能。

核心思想：
    在运行高算力的 YOLO 等目标检测模型之前，先通过简单的图像处理
    判断画面是否发生变化。如果画面静止（无运动），则跳过检测，
    从而节省计算资源，提高系统整体效率。

适用场景：
    - 监控系统中的静态场景过滤
    - 机器人视觉系统中的注意力机制
    - 边缘计算场景下的算力优化

作者: Boyuan
日期: 2024-12
"""

from abc import ABC, abstractmethod
import cv2
import numpy as np


class BaseVisualRouter(ABC):
    """
    视觉路由器抽象基类
    
    定义视觉路由器的标准接口，所有具体的路由策略都应继承此类。
    这种设计遵循开闭原则（Open-Closed Principle），便于后续扩展
    新的路由策略（如基于光流、基于深度学习的路由等）。
    """
    
    @abstractmethod
    def should_process(self, frame: np.ndarray) -> bool:
        """
        判断当前帧是否需要进行后续处理（如目标检测）
        
        Args:
            frame: 输入的图像帧，格式为 BGR 颜色空间的 numpy 数组
                   形状为 (H, W, C)，其中 C=3
        
        Returns:
            bool: True 表示需要处理（画面有变化）
                  False 表示跳过处理（画面静止）
        """
        pass


class MotionBasedRouter(BaseVisualRouter):
    """
    基于运动检测的视觉路由器
    
    算法原理：
        1. 帧差法（Frame Differencing）：比较连续两帧之间的差异
        2. 通过高斯模糊去除噪声，避免细微抖动导致的误判
        3. 二值化处理提取显著变化区域
        4. 根据变化区域面积占比判断是否存在有效运动
    
    优点：
        - 计算量小，适合边缘设备实时运行
        - 对光照变化有一定鲁棒性（通过高斯模糊）
        - 参数可调，适应不同场景
    
    局限性：
        - 对缓慢运动不敏感
        - 全局光照突变可能导致误判
    """
    
    def __init__(self, threshold: int = 25, min_area_ratio: float = 0.01):
        """
        初始化运动检测路由器
        
        Args:
            threshold: 像素差异阈值，默认 25
                      - 值越小，对微小变化越敏感
                      - 值越大，只检测显著变化
                      - 建议范围：15-50
            
            min_area_ratio: 变化面积占比阈值，默认 0.01 (1%)
                           - 当变化区域超过图像总面积的此比例时，认为有运动
                           - 值越小，对局部运动越敏感
                           - 建议范围：0.005-0.05
        """
        self.threshold = threshold
        self.min_area_ratio = min_area_ratio
        
        # 存储上一帧的预处理结果（灰度+模糊）
        # 初始为 None，表示尚未接收到第一帧
        self.prev_frame: np.ndarray = None
    
    def should_process(self, frame: np.ndarray) -> bool:
        """
        判断当前帧是否存在运动，决定是否需要进行目标检测
        
        算法流程：
            ┌─────────────┐
            │  输入帧     │
            └──────┬──────┘
                   ▼
            ┌─────────────┐
            │ 灰度转换    │  减少计算量，从3通道降为1通道
            └──────┬──────┘
                   ▼
            ┌─────────────┐
            │ 高斯模糊    │  去除高频噪声，提高鲁棒性
            └──────┬──────┘
                   ▼
            ┌─────────────┐
            │ 是否首帧？  │──是──▶ 保存当前帧，返回 True
            └──────┬──────┘
                   │否
                   ▼
            ┌─────────────┐
            │ 帧差计算    │  计算与上一帧的绝对差
            └──────┬──────┘
                   ▼
            ┌─────────────┐
            │ 二值化      │  提取显著变化区域
            └──────┬──────┘
                   ▼
            ┌─────────────┐
            │ 面积判断    │  变化面积是否超过阈值
            └──────┬──────┘
                   ▼
            ┌─────────────┐
            │ 更新上一帧  │  保存当前帧用于下次比较
            └──────┬──────┘
                   ▼
            ┌─────────────┐
            │ 返回结果    │
            └─────────────┘
        
        Args:
            frame: BGR 格式的输入图像帧
        
        Returns:
            bool: True 表示检测到运动，需要处理
                  False 表示画面静止，可跳过
        """
        # ========== Step 1: 灰度转换 ==========
        # 将 BGR 彩色图像转换为灰度图像
        # 原理：灰度图只有1个通道，计算量降为原来的 1/3
        # 公式：Gray = 0.299*R + 0.587*G + 0.114*B
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # ========== Step 2: 高斯模糊 ==========
        # 应用高斯模糊以去除高频噪声
        # 核大小 21x21：较大的核能更好地平滑噪声，但会损失一些细节
        # 0 表示根据核大小自动计算标准差 σ = 0.3*((ksize-1)*0.5 - 1) + 0.8
        blurred = cv2.GaussianBlur(gray, (21, 21), 0)
        
        # ========== Step 3: 首帧处理 ==========
        # 如果是第一帧，没有参考帧可比较
        # 保存当前帧作为参考，并返回 True 表示需要处理
        if self.prev_frame is None:
            self.prev_frame = blurred
            return True
        
        # ========== Step 4: 帧差计算 ==========
        # 计算当前帧与上一帧的绝对差
        # 结果：每个像素位置的差异值（0-255）
        # 差值大的位置表示该处发生了变化
        frame_diff = cv2.absdiff(self.prev_frame, blurred)
        
        # ========== Step 5: 二值化处理 ==========
        # 将差异图二值化，提取显著变化区域
        # - 差异 >= threshold 的像素置为 255（白色，表示变化）
        # - 差异 < threshold 的像素置为 0（黑色，表示无变化）
        # cv2.THRESH_BINARY：基本二值化模式
        _, thresh = cv2.threshold(
            frame_diff, 
            self.threshold, 
            255, 
            cv2.THRESH_BINARY
        )
        
        # ========== Step 6: 变化面积计算 ==========
        # 统计白色像素（变化点）的数量
        # np.count_nonzero：统计非零元素个数，比 sum 更高效
        changed_pixels = np.count_nonzero(thresh)
        
        # 计算图像总像素数
        total_pixels = frame.shape[0] * frame.shape[1]
        
        # 计算变化面积占比
        change_ratio = changed_pixels / total_pixels
        
        # 判断是否存在有效运动
        # 当变化面积超过设定的阈值比例时，认为发生了运动
        has_motion = change_ratio > self.min_area_ratio
        
        # ========== Step 7: 更新参考帧 ==========
        # 无论是否检测到运动，都更新参考帧
        # 这确保了下一次比较使用最新的帧作为基准
        # 注意：这里保存的是预处理后的帧（灰度+模糊），避免重复计算
        self.prev_frame = blurred
        
        return has_motion
    
    def reset(self) -> None:
        """
        重置路由器状态
        
        当需要重新开始检测时调用（如切换摄像头、场景变化等）
        """
        self.prev_frame = None
    
    def get_debug_info(self, frame: np.ndarray) -> dict:
        """
        获取调试信息，用于可视化和参数调优
        
        Args:
            frame: 输入图像帧
        
        Returns:
            dict: 包含以下调试信息：
                - 'gray': 灰度图
                - 'blurred': 模糊后的图像
                - 'diff': 帧差图（如果有上一帧）
                - 'thresh': 二值化图（如果有上一帧）
                - 'change_ratio': 变化面积占比
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (21, 21), 0)
        
        debug_info = {
            'gray': gray,
            'blurred': blurred,
            'diff': None,
            'thresh': None,
            'change_ratio': 0.0
        }
        
        if self.prev_frame is not None:
            frame_diff = cv2.absdiff(self.prev_frame, blurred)
            _, thresh = cv2.threshold(
                frame_diff, 
                self.threshold, 
                255, 
                cv2.THRESH_BINARY
            )
            
            changed_pixels = np.count_nonzero(thresh)
            total_pixels = frame.shape[0] * frame.shape[1]
            
            debug_info['diff'] = frame_diff
            debug_info['thresh'] = thresh
            debug_info['change_ratio'] = changed_pixels / total_pixels
        
        return debug_info


# ==================== 使用示例 ====================
if __name__ == "__main__":
    """
    模块测试代码
    
    演示如何使用 MotionBasedRouter 进行视觉路由
    """
    # 创建路由器实例
    # threshold=25: 像素差异阈值
    # min_area_ratio=0.01: 1% 的面积变化即认为有运动
    router = MotionBasedRouter(threshold=25, min_area_ratio=0.01)
    
    # 打开摄像头
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("错误：无法打开摄像头")
        exit(1)
    
    print("视觉路由器测试 - 按 'q' 退出")
    print("绿色边框：检测到运动，需要处理")
    print("红色边框：画面静止，跳过处理")
    
    frame_count = 0
    process_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # 使用路由器判断是否需要处理
        should_process = router.should_process(frame)
        
        if should_process:
            process_count += 1
            # 绿色边框表示需要处理
            cv2.rectangle(frame, (0, 0), (frame.shape[1]-1, frame.shape[0]-1), 
                         (0, 255, 0), 3)
            status = "PROCESS"
        else:
            # 红色边框表示跳过
            cv2.rectangle(frame, (0, 0), (frame.shape[1]-1, frame.shape[0]-1), 
                         (0, 0, 255), 3)
            status = "SKIP"
        
        # 显示统计信息
        skip_ratio = (1 - process_count / frame_count) * 100
        cv2.putText(frame, f"Status: {status}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(frame, f"Skip Rate: {skip_ratio:.1f}%", (10, 70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        cv2.imshow("Visual Router Test", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    print(f"\n统计结果：")
    print(f"  总帧数：{frame_count}")
    print(f"  处理帧数：{process_count}")
    print(f"  跳过帧数：{frame_count - process_count}")
    print(f"  跳过率：{(1 - process_count / frame_count) * 100:.1f}%")
