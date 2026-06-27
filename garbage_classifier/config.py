"""
青净校园 — 核心模型配置中心

定义模型超参数、类别枚举、路径配置。所有硬编码集中于此，
保证参数可追溯、可复现。
"""

from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Optional


# ============================================================
# 类别枚举
# ============================================================

class MaterialClass(IntEnum):
    """材质属性类别 — MobileNetV3 material head 输出"""
    PAPER = 0           # 纸类
    PLASTIC = 1         # 塑料
    METAL = 2           # 金属
    GLASS = 3           # 玻璃
    FABRIC = 4          # 织物
    FOOD_WASTE = 5      # 厨余 / 食物
    HAZARDOUS_ITEM = 6  # 有害物品（电池、灯管、化学品）
    OTHER = 7           # 其他材质


class ContaminationClass(IntEnum):
    """污染状态类别 — MobileNetV3 contamination head 输出"""
    CLEAN = 0           # 干净 / 无污染
    OILY = 1            # 油污
    WITH_RESIDUE = 2    # 有残渣 / 残留液
    HAZARDOUS = 3       # 有害状态（如破损灯管、漏液电池）


class GarbageCategory(IntEnum):
    """最终投放四分类 — 规则引擎输出"""
    RECYCLABLE = 0      # 可回收物   🔵 蓝色
    HAZARDOUS = 1       # 有害垃圾   🔴 红色
    KITCHEN_WASTE = 2   # 厨余垃圾   🟢 绿色
    OTHER = 3           # 其他垃圾   ⚫ 灰色


class DetectionClass(IntEnum):
    """YOLOv11 检测类别"""
    GARBAGE = 0         # 通用垃圾目标（单类检测）


# ============================================================
# 模型配置
# ============================================================

@dataclass
class ModelConfig:
    """核心模型配置，所有路径和超参数集中管理"""

    # ---------- YOLOv11 检测 ----------
    yolo_model_name: str = "yolo11n"               # ultralytics 模型名
    yolo_model_path: Optional[str] = None           # 本地权重路径，None 则自动下载
    yolo_conf_threshold: float = 0.25               # 置信度阈值
    yolo_iou_threshold: float = 0.45                # NMS IoU 阈值
    yolo_max_det: int = 20                          # 单图最大检测数
    yolo_input_size: int = 640                      # 检测输入尺寸

    # ---------- MobileNetV3 属性网络 ----------
    mobilenet_version: str = "small"                # "small" | "large"
    attr_input_size: int = 224                      # 属性网络输入尺寸
    num_material_classes: int = 8                   # 材质类别数
    num_contamination_classes: int = 4              # 污染状态类别数
    attr_model_path: Optional[str] = None           # 训练好的属性网络权重路径

    # ---------- 推理管线 ----------
    device: str = "cpu"                             # "cpu" | "cuda" | "cuda:0"
    use_onnx: bool = False                          # 是否使用 ONNX Runtime 推理
    onnx_yolo_path: Optional[str] = None            # YOLO ONNX 模型路径
    onnx_attr_path: Optional[str] = None            # 属性网络 ONNX 模型路径

    # ---------- 类别名称（中文） ----------
    material_names: dict = field(default_factory=lambda: {
        0: "纸类", 1: "塑料", 2: "金属", 3: "玻璃",
        4: "织物", 5: "厨余", 6: "有害品", 7: "其他",
    })

    contamination_names: dict = field(default_factory=lambda: {
        0: "干净", 1: "油污", 2: "有残渣", 3: "有害状态",
    })

    category_names: dict = field(default_factory=lambda: {
        0: "可回收物", 1: "有害垃圾", 2: "厨余垃圾", 3: "其他垃圾",
    })

    # ---------- 颜色（BGR 格式，用于可视化） ----------
    category_colors: dict = field(default_factory=lambda: {
        0: (255, 144, 30),    # 蓝色 — 可回收
        1: (60, 20, 220),     # 红色 — 有害
        2: (60, 180, 70),     # 绿色 — 厨余
        3: (128, 128, 128),   # 灰色 — 其他
    })


# ============================================================
# 默认配置实例
# ============================================================

_default_cfg = ModelConfig()


def get_default_config() -> ModelConfig:
    """获取默认配置（只读副本）"""
    return _default_cfg
