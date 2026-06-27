"""
青净校园 — 标签映射与中文名称定义

集中管理所有类别标签的中英文名称、颜色、投放指引，
供规则引擎和前端展示统一引用。
"""

from garbage_classifier.config import (
    MaterialClass,
    ContaminationClass,
    GarbageCategory,
)

# ============================================================
# 材质标签
# ============================================================

MATERIAL_CN: dict[int, str] = {
    MaterialClass.PAPER:          "纸类",
    MaterialClass.PLASTIC:        "塑料",
    MaterialClass.METAL:          "金属",
    MaterialClass.GLASS:          "玻璃",
    MaterialClass.FABRIC:         "织物",
    MaterialClass.FOOD_WASTE:     "厨余",
    MaterialClass.HAZARDOUS_ITEM: "有害品",
    MaterialClass.OTHER:          "其他",
}

MATERIAL_EN: dict[int, str] = {
    MaterialClass.PAPER:          "paper",
    MaterialClass.PLASTIC:        "plastic",
    MaterialClass.METAL:          "metal",
    MaterialClass.GLASS:          "glass",
    MaterialClass.FABRIC:         "fabric",
    MaterialClass.FOOD_WASTE:     "food_waste",
    MaterialClass.HAZARDOUS_ITEM: "hazardous_item",
    MaterialClass.OTHER:          "other",
}

# ============================================================
# 污染状态标签
# ============================================================

CONTAMINATION_CN: dict[int, str] = {
    ContaminationClass.CLEAN:         "干净",
    ContaminationClass.OILY:          "油污",
    ContaminationClass.WITH_RESIDUE:  "有残渣",
    ContaminationClass.HAZARDOUS:     "有害状态",
}

CONTAMINATION_EN: dict[int, str] = {
    ContaminationClass.CLEAN:         "clean",
    ContaminationClass.OILY:          "oily",
    ContaminationClass.WITH_RESIDUE:  "with_residue",
    ContaminationClass.HAZARDOUS:     "hazardous_state",
}

# ============================================================
# 四大类标签
# ============================================================

CATEGORY_CN: dict[int, str] = {
    GarbageCategory.RECYCLABLE:    "可回收物",
    GarbageCategory.HAZARDOUS:     "有害垃圾",
    GarbageCategory.KITCHEN_WASTE: "厨余垃圾",
    GarbageCategory.OTHER:         "其他垃圾",
}

CATEGORY_EN: dict[int, str] = {
    GarbageCategory.RECYCLABLE:    "recyclable",
    GarbageCategory.HAZARDOUS:     "hazardous",
    GarbageCategory.KITCHEN_WASTE: "kitchen_waste",
    GarbageCategory.OTHER:         "other_waste",
}

# 分类颜色 (BGR 格式 — OpenCV 使用)
CATEGORY_COLOR: dict[int, tuple[int, int, int]] = {
    GarbageCategory.RECYCLABLE:    (255, 144, 30),   # 蓝
    GarbageCategory.HAZARDOUS:     (60, 20, 220),    # 红
    GarbageCategory.KITCHEN_WASTE: (60, 180, 70),    # 绿
    GarbageCategory.OTHER:         (128, 128, 128),  # 灰
}

# 投放指引（简短提示语）
DISPOSAL_TIPS: dict[int, str] = {
    GarbageCategory.RECYCLABLE:    "请投放至可回收物桶（蓝色）",
    GarbageCategory.HAZARDOUS:     "请投放至有害垃圾桶（红色）",
    GarbageCategory.KITCHEN_WASTE: "请投放至厨余垃圾桶（绿色）",
    GarbageCategory.OTHER:         "请投放至其他垃圾桶（灰色）",
}

# ============================================================
# 材质 + 污染的常见举例（用于前端展示）
# ============================================================

MATERIAL_EXAMPLES: dict[int, list[str]] = {
    MaterialClass.PAPER:          ["书本", "报纸", "纸箱", "披萨盒", "纸杯"],
    MaterialClass.PLASTIC:        ["塑料瓶", "塑料袋", "外卖餐盒", "塑料吸管"],
    MaterialClass.METAL:          ["易拉罐", "铁钉", "铝箔", "金属瓶盖"],
    MaterialClass.GLASS:          ["玻璃瓶", "镜子", "灯泡", "玻璃杯"],
    MaterialClass.FABRIC:         ["旧衣服", "毛巾", "布包", "床单"],
    MaterialClass.FOOD_WASTE:     ["剩饭", "果皮", "菜叶", "骨头", "蛋壳"],
    MaterialClass.HAZARDOUS_ITEM: ["电池", "灯管", "药品", "农药瓶", "温度计"],
    MaterialClass.OTHER:          ["陶瓷碗", "烟蒂", "一次性餐具", "卫生纸"],
}

CONTAMINATION_EXAMPLES: dict[int, list[str]] = {
    ContaminationClass.CLEAN:         ["干净纸箱", "空塑料瓶", "洗净玻璃瓶"],
    ContaminationClass.OILY:          ["油污披萨盒", "带油食品袋", "油渍纸"],
    ContaminationClass.WITH_RESIDUE:  ["残液饮料瓶", "带食物残渣餐盒", "半满易拉罐"],
    ContaminationClass.HAZARDOUS:     ["破损灯管", "漏液电池", "碎裂温度计"],
}
