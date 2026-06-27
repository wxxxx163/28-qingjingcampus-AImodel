"""
青净校园 — 规则引擎

将 MobileNetV3 输出的 (material, contamination) 中间属性
映射为四大标准垃圾类别。规则表可配置，支持不同地方法规。

核心映射逻辑：
  - 有害物品 (hazardous_item) → 有害垃圾（无论污染状态）
  - 厨余 (food_waste) → 厨余垃圾（无论污染状态）
  - 干净的可回收材质 → 可回收物
  - 被污染的原本可回收材质 → 其他垃圾
  - 其他材质 → 其他垃圾
"""

from garbage_classifier.config import MaterialClass, ContaminationClass, GarbageCategory
from garbage_classifier.engine.label_mapping import (
    MATERIAL_EN, CONTAMINATION_EN, CATEGORY_CN,
)


# ============================================================
# 规则映射表
# 键: (material_id, contamination_id)
# 值: GarbageCategory
# ============================================================

# ---- 纸类 (PAPER) ----
# 干净纸 → 可回收；油污 / 残渣 → 其他
_RULES_PAPER = {
    ContaminationClass.CLEAN:         GarbageCategory.RECYCLABLE,
    ContaminationClass.OILY:          GarbageCategory.OTHER,
    ContaminationClass.WITH_RESIDUE:  GarbageCategory.OTHER,
    ContaminationClass.HAZARDOUS:     GarbageCategory.OTHER,
}

# ---- 塑料 (PLASTIC) ----
_RULES_PLASTIC = {
    ContaminationClass.CLEAN:         GarbageCategory.RECYCLABLE,
    ContaminationClass.OILY:          GarbageCategory.OTHER,
    ContaminationClass.WITH_RESIDUE:  GarbageCategory.OTHER,
    ContaminationClass.HAZARDOUS:     GarbageCategory.OTHER,
}

# ---- 金属 (METAL) ----
_RULES_METAL = {
    ContaminationClass.CLEAN:         GarbageCategory.RECYCLABLE,
    ContaminationClass.OILY:          GarbageCategory.OTHER,
    ContaminationClass.WITH_RESIDUE:  GarbageCategory.OTHER,
    ContaminationClass.HAZARDOUS:     GarbageCategory.OTHER,
}

# ---- 玻璃 (GLASS) ----
_RULES_GLASS = {
    ContaminationClass.CLEAN:         GarbageCategory.RECYCLABLE,
    ContaminationClass.OILY:          GarbageCategory.OTHER,
    ContaminationClass.WITH_RESIDUE:  GarbageCategory.OTHER,
    ContaminationClass.HAZARDOUS:     GarbageCategory.OTHER,
}

# ---- 织物 (FABRIC) ----
_RULES_FABRIC = {
    ContaminationClass.CLEAN:         GarbageCategory.RECYCLABLE,
    ContaminationClass.OILY:          GarbageCategory.OTHER,
    ContaminationClass.WITH_RESIDUE:  GarbageCategory.OTHER,
    ContaminationClass.HAZARDOUS:     GarbageCategory.OTHER,
}

# ---- 厨余 (FOOD_WASTE) ----
# 厨余始终 → 厨余垃圾
_RULES_FOOD_WASTE = {
    ContaminationClass.CLEAN:         GarbageCategory.KITCHEN_WASTE,
    ContaminationClass.OILY:          GarbageCategory.KITCHEN_WASTE,
    ContaminationClass.WITH_RESIDUE:  GarbageCategory.KITCHEN_WASTE,
    ContaminationClass.HAZARDOUS:     GarbageCategory.KITCHEN_WASTE,
}

# ---- 有害物品 (HAZARDOUS_ITEM) ----
# 有害品始终 → 有害垃圾
_RULES_HAZARDOUS = {
    ContaminationClass.CLEAN:         GarbageCategory.HAZARDOUS,
    ContaminationClass.OILY:          GarbageCategory.HAZARDOUS,
    ContaminationClass.WITH_RESIDUE:  GarbageCategory.HAZARDOUS,
    ContaminationClass.HAZARDOUS:     GarbageCategory.HAZARDOUS,
}

# ---- 其他 (OTHER) ----
_RULES_OTHER = {
    ContaminationClass.CLEAN:         GarbageCategory.OTHER,
    ContaminationClass.OILY:          GarbageCategory.OTHER,
    ContaminationClass.WITH_RESIDUE:  GarbageCategory.OTHER,
    ContaminationClass.HAZARDOUS:     GarbageCategory.OTHER,
}

# 完整规则表
RULE_TABLE: dict[int, dict[int, GarbageCategory]] = {
    MaterialClass.PAPER:          _RULES_PAPER,
    MaterialClass.PLASTIC:        _RULES_PLASTIC,
    MaterialClass.METAL:          _RULES_METAL,
    MaterialClass.GLASS:          _RULES_GLASS,
    MaterialClass.FABRIC:         _RULES_FABRIC,
    MaterialClass.FOOD_WASTE:     _RULES_FOOD_WASTE,
    MaterialClass.HAZARDOUS_ITEM: _RULES_HAZARDOUS,
    MaterialClass.OTHER:          _RULES_OTHER,
}


# ============================================================
# RuleEngine 类
# ============================================================

class RuleEngine:
    """
    规则引擎：将 (material, contamination) 映射为四大类。

    使用方式:
        engine = RuleEngine()
        category = engine.classify(material_id=0, contamination_id=0)
        # → GarbageCategory.RECYCLABLE

    支持从外部规则表注入以适配不同地方法规:
        engine = RuleEngine(custom_rules=my_rules)
    """

    def __init__(self, rule_table: dict | None = None):
        """
        Args:
            rule_table: 自定义规则表，键为 (material, contamination) 的嵌套字典。
                        为 None 时使用内置 RULE_TABLE。
        """
        self._table = rule_table if rule_table is not None else RULE_TABLE
        self._validate_table()

    def classify(
        self,
        material_id: int,
        contamination_id: int,
    ) -> GarbageCategory:
        """
        将 (材质, 污染状态) 映射为四大类。

        Args:
            material_id: MaterialClass 枚举值
            contamination_id: ContaminationClass 枚举值

        Returns:
            GarbageCategory 枚举值

        Raises:
            KeyError: 材质或污染状态未在规则表中定义
        """
        try:
            return self._table[material_id][contamination_id]
        except KeyError as e:
            mat_name = MATERIAL_EN.get(material_id, f"unknown({material_id})")
            cont_name = CONTAMINATION_EN.get(contamination_id, f"unknown({contamination_id})")
            raise KeyError(
                f"规则表未找到映射: material={mat_name}, contamination={cont_name}. "
                f"请检查 rule_table 是否包含该组合。"
            ) from e

    def classify_batch(
        self,
        materials: list[int],
        contaminations: list[int],
    ) -> list[GarbageCategory]:
        """批量映射"""
        if len(materials) != len(contaminations):
            raise ValueError(
                f"materials 与 contaminations 长度不匹配: "
                f"{len(materials)} vs {len(contaminations)}"
            )
        return [
            self.classify(m, c)
            for m, c in zip(materials, contaminations)
        ]

    @property
    def rule_table(self) -> dict:
        """只读访问规则表"""
        return self._table

    def _validate_table(self) -> None:
        """校验规则表完整性"""
        for mat in MaterialClass:
            if mat not in self._table:
                raise ValueError(f"规则表缺少材质类别: {MATERIAL_EN.get(mat, mat)}")

            for cont in ContaminationClass:
                if cont not in self._table[mat]:
                    raise ValueError(
                        f"规则表缺少组合: material={MATERIAL_EN.get(mat, mat)}, "
                        f"contamination={CONTAMINATION_EN.get(cont, cont)}"
                    )

    def explain(self, material_id: int, contamination_id: int) -> str:
        """生成分类解释文本"""
        category = self.classify(material_id, contamination_id)
        mat_cn = MATERIAL_EN.get(material_id, "未知")
        cont_cn = CONTAMINATION_EN.get(contamination_id, "未知")
        cat_cn = CATEGORY_CN.get(category, "未知")
        return f"[{mat_cn} + {cont_cn}] → {cat_cn}"


# ============================================================
# 便捷函数
# ============================================================

_default_engine = RuleEngine()


def classify(material_id: int, contamination_id: int) -> GarbageCategory:
    """快捷调用：使用默认规则引擎"""
    return _default_engine.classify(material_id, contamination_id)


def get_default_engine() -> RuleEngine:
    """获取默认规则引擎实例"""
    return _default_engine
