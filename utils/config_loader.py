"""
配置加载器模块 (Configuration Loader Module)
=============================================

本模块提供统一的配置文件加载接口，支持 YAML 格式的配置文件读取。

功能特性：
    - 加载 YAML 配置文件并解析为 Python 字典
    - 完善的错误处理与中文提示
    - 支持配置验证与默认值合并
    - 支持嵌套配置的点号访问

作者: Boyuan
日期: 2024-12
"""

import os
import yaml
from typing import Any, Dict, Optional


def load_config(config_path: str) -> Dict[str, Any]:
    """
    加载 YAML 配置文件
    
    Args:
        config_path: 配置文件的路径（绝对路径或相对路径）
    
    Returns:
        Dict[str, Any]: 解析后的配置字典
    
    Raises:
        FileNotFoundError: 当配置文件不存在时抛出
        yaml.YAMLError: 当 YAML 格式错误时抛出
    
    Example:
        >>> config = load_config("configs/terminal_config.yaml")
        >>> print(config["system"]["device"])
        'cuda:0'
    """
    # 检查文件是否存在
    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"配置文件未找到: '{config_path}'\n"
            f"请检查文件路径是否正确，或确认配置文件是否已创建。"
        )
    
    # 检查文件扩展名
    if not config_path.endswith(('.yaml', '.yml')):
        print(f"警告: 文件 '{config_path}' 可能不是有效的 YAML 文件")
    
    # 读取并解析 YAML 文件
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise yaml.YAMLError(
            f"YAML 解析错误: 配置文件 '{config_path}' 格式不正确\n"
            f"详细信息: {str(e)}"
        )
    except Exception as e:
        raise RuntimeError(
            f"读取配置文件时发生未知错误: '{config_path}'\n"
            f"详细信息: {str(e)}"
        )
    
    # 检查配置是否为空
    if config is None:
        print(f"警告: 配置文件 '{config_path}' 为空，返回空字典")
        return {}
    
    return config


def get_nested_value(config: Dict[str, Any], key_path: str, default: Any = None) -> Any:
    """
    通过点号分隔的路径获取嵌套配置值
    
    Args:
        config: 配置字典
        key_path: 点号分隔的键路径，如 "perception.detector.conf_threshold"
        default: 当键不存在时返回的默认值
    
    Returns:
        配置值或默认值
    
    Example:
        >>> config = load_config("configs/terminal_config.yaml")
        >>> threshold = get_nested_value(config, "perception.detector.conf_threshold", 0.5)
        >>> print(threshold)
        0.1
    """
    keys = key_path.split('.')
    value = config
    
    try:
        for key in keys:
            value = value[key]
        return value
    except (KeyError, TypeError):
        return default


def merge_configs(base_config: Dict[str, Any], override_config: Dict[str, Any]) -> Dict[str, Any]:
    """
    递归合并两个配置字典，override_config 中的值会覆盖 base_config
    
    Args:
        base_config: 基础配置（如默认配置）
        override_config: 覆盖配置（如用户自定义配置）
    
    Returns:
        Dict[str, Any]: 合并后的配置字典
    
    Example:
        >>> base = {"a": 1, "b": {"c": 2, "d": 3}}
        >>> override = {"b": {"c": 10}}
        >>> merged = merge_configs(base, override)
        >>> print(merged)
        {'a': 1, 'b': {'c': 10, 'd': 3}}
    """
    result = base_config.copy()
    
    for key, value in override_config.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            # 递归合并嵌套字典
            result[key] = merge_configs(result[key], value)
        else:
            # 直接覆盖
            result[key] = value
    
    return result


def validate_config(config: Dict[str, Any], required_keys: list) -> bool:
    """
    验证配置是否包含所有必需的键
    
    Args:
        config: 待验证的配置字典
        required_keys: 必需的键路径列表（支持点号分隔）
    
    Returns:
        bool: 验证是否通过
    
    Raises:
        ValueError: 当缺少必需键时抛出
    """
    missing_keys = []
    
    for key_path in required_keys:
        if get_nested_value(config, key_path) is None:
            missing_keys.append(key_path)
    
    if missing_keys:
        raise ValueError(
            f"配置验证失败: 缺少以下必需的配置项:\n"
            + "\n".join(f"  - {key}" for key in missing_keys)
        )
    
    return True


class ConfigManager:
    """
    配置管理器类
    
    提供配置的加载、访问、修改等功能的封装。
    支持通过属性访问和字典访问两种方式获取配置值。
    
    Example:
        >>> manager = ConfigManager("configs/terminal_config.yaml")
        >>> print(manager.get("system.device"))
        'cuda:0'
        >>> print(manager["perception"]["detector"]["conf_threshold"])
        0.1
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        初始化配置管理器
        
        Args:
            config_path: 配置文件路径（可选，可后续通过 load 方法加载）
        """
        self._config: Dict[str, Any] = {}
        self._config_path: Optional[str] = None
        
        if config_path:
            self.load(config_path)
    
    def load(self, config_path: str) -> None:
        """
        加载配置文件
        
        Args:
            config_path: 配置文件路径
        """
        self._config = load_config(config_path)
        self._config_path = config_path
        print(f"配置文件加载成功: '{config_path}'")
    
    def get(self, key_path: str, default: Any = None) -> Any:
        """
        获取配置值（支持点号路径）
        
        Args:
            key_path: 点号分隔的键路径
            default: 默认值
        
        Returns:
            配置值
        """
        return get_nested_value(self._config, key_path, default)
    
    def __getitem__(self, key: str) -> Any:
        """支持字典式访问"""
        return self._config[key]
    
    def __contains__(self, key: str) -> bool:
        """支持 in 操作符"""
        return key in self._config
    
    @property
    def config(self) -> Dict[str, Any]:
        """返回完整配置字典"""
        return self._config
    
    def reload(self) -> None:
        """重新加载配置文件"""
        if self._config_path:
            self.load(self._config_path)
        else:
            raise RuntimeError("无法重新加载: 未指定配置文件路径")


# ==================== 测试代码 ====================
if __name__ == "__main__":
    """
    配置加载器测试
    
    验证配置文件的读取是否成功
    """
    import json
    
    # 获取项目根目录（假设此脚本在 utils/ 目录下）
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    
    # 配置文件路径
    config_path = os.path.join(project_root, "configs", "terminal_config.yaml")
    
    print("=" * 60)
    print("配置加载器测试")
    print("=" * 60)
    print(f"配置文件路径: {config_path}")
    print()
    
    try:
        # 方式1：使用函数直接加载
        print("【方式1】使用 load_config() 函数加载:")
        config = load_config(config_path)
        
        # 打印配置结构
        print(f"\n配置文件顶层键: {list(config.keys())}")
        print()
        
        # 打印部分配置
        print("【系统配置】")
        print(f"  设备: {config['system']['device']}")
        print(f"  摄像头 ID: {config['system']['camera_id']}")
        print()
        
        print("【感知层配置】")
        print(f"  视觉路由 - 启用: {config['perception']['visual_router']['enable']}")
        print(f"  视觉路由 - 差异阈值: {config['perception']['visual_router']['diff_threshold']}")
        print(f"  检测器 - 置信度阈值: {config['perception']['detector']['conf_threshold']}")
        print(f"  追踪器 - 匹配阈值: {config['perception']['tracker']['match_thresh']}")
        print()
        
        print("【通信配置】")
        print(f"  服务器 IP: {config['communication']['server_ip']}")
        print(f"  端口: {config['communication']['port']}")
        print()
        
        # 方式2：使用点号路径获取嵌套值
        print("【方式2】使用 get_nested_value() 获取嵌套配置:")
        threshold = get_nested_value(config, "perception.detector.conf_threshold")
        print(f"  perception.detector.conf_threshold = {threshold}")
        
        # 方式3：使用 ConfigManager 类
        print()
        print("【方式3】使用 ConfigManager 类:")
        manager = ConfigManager(config_path)
        print(f"  manager.get('system.device') = {manager.get('system.device')}")
        print(f"  manager['perception']['tracker']['track_buffer'] = {manager['perception']['tracker']['track_buffer']}")
        
        print()
        print("=" * 60)
        print("✓ 配置加载测试通过!")
        print("=" * 60)
        
    except FileNotFoundError as e:
        print(f"✗ 错误: {e}")
    except Exception as e:
        print(f"✗ 发生异常: {type(e).__name__}: {e}")
