from garbage_classifier.engine.rule_engine import RuleEngine, classify, get_default_engine
from garbage_classifier.engine.label_mapping import (
    MATERIAL_CN, MATERIAL_EN,
    CONTAMINATION_CN, CONTAMINATION_EN,
    CATEGORY_CN, CATEGORY_EN,
    CATEGORY_COLOR,
    DISPOSAL_TIPS,
    MATERIAL_EXAMPLES,
    CONTAMINATION_EXAMPLES,
)

__all__ = [
    "RuleEngine", "classify", "get_default_engine",
    "MATERIAL_CN", "MATERIAL_EN",
    "CONTAMINATION_CN", "CONTAMINATION_EN",
    "CATEGORY_CN", "CATEGORY_EN",
    "CATEGORY_COLOR",
    "DISPOSAL_TIPS",
    "MATERIAL_EXAMPLES",
    "CONTAMINATION_EXAMPLES",
]
