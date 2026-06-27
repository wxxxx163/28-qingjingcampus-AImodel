"""
青净校园 (QingJing Campus) — 生活垃圾智能分类与投放辅助系统

核心 AI 推理管线:
    YOLOv11 目标检测 → MobileNetV3 多任务属性识别 → 规则引擎 → 四大类

四大垃圾类别:
    0 — 可回收物 (Recyclable)   🔵
    1 — 有害垃圾 (Hazardous)    🔴
    2 — 厨余垃圾 (Kitchen)      🟢
    3 — 其他垃圾 (Other)        ⚫

使用方式:
    >>> from garbage_classifier import GarbageClassificationPipeline
    >>> pipeline = GarbageClassificationPipeline()
    >>> results = pipeline(image)  # image: np.ndarray (H,W,3) RGB
    >>> for r in results:
    ...     print(f"{r.category_name} | {r.material_name} | {r.contamination_name}")
"""

__version__ = "0.1.0"
__author__ = "青净校园项目组"

from garbage_classifier.config import (
    ModelConfig,
    MaterialClass,
    ContaminationClass,
    GarbageCategory,
    get_default_config,
)

from garbage_classifier.models import (
    GarbageDetector,
    AttributeNet,
    AttributeClassifier,
    GarbageClassificationPipeline,
)

from garbage_classifier.engine import (
    RuleEngine,
    classify,
    get_default_engine,
)

__all__ = [
    # 管线
    "GarbageClassificationPipeline",
    # 模型
    "GarbageDetector",
    "AttributeNet",
    "AttributeClassifier",
    # 规则
    "RuleEngine",
    "classify",
    "get_default_engine",
    # 配置
    "ModelConfig",
    "MaterialClass",
    "ContaminationClass",
    "GarbageCategory",
    "get_default_config",
]
