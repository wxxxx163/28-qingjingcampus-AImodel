"""
青净校园 — 规则引擎

将 ConvNeXt 层级分类输出的 fineCategory 映射为：
  - garbageCategory（四大类）
  - disposalAdvice（投放建议）

规则表可配置，支持不同地方法规（如上海 vs 北京）。

核心映射逻辑：
  fineCategory → 查表 → (GarbageCategory, disposal_advice)
"""

from typing import Optional

from garbage_classifier.config import (
    GarbageCategory,
    get_registry,
)
from garbage_classifier.engine.label_mapping import (
    get_fine_category_display_name,
    get_disposal_advice,
    CATEGORY_CN,
    CATEGORY_DISPOSAL_TIPS,
)


# ============================================================
# 默认规则表: fineCategory → (category, advice)
# ============================================================

def _build_default_rule_table() -> dict[int, tuple[int, str]]:
    """从 CategoryRegistry 动态构建默认规则表"""
    r = get_registry()
    if not r.is_loaded():
        return {}

    table = {}
    for fine in r.fine_categories:
        advice = get_disposal_advice(fine.id)
        table[fine.id] = (fine.category_id, advice)
    return table


DEFAULT_RULE_TABLE: dict[int, tuple[int, str]] = {}


def _init_rule_table() -> dict:
    global DEFAULT_RULE_TABLE
    if not DEFAULT_RULE_TABLE:
        DEFAULT_RULE_TABLE = _build_default_rule_table()
    return DEFAULT_RULE_TABLE


# ============================================================
# 规则表校验
# ============================================================

def _validate_rule_table(table: dict) -> None:
    """校验规则表完整性：确保所有注册的细类都有规则"""
    r = get_registry()
    if not r.is_loaded():
        # mapping.json 加载失败属于严重错误，不应静默跳过校验
        raise RuntimeError(
            "CategoryRegistry 未加载，无法校验规则表。"
            "请检查 datasets/classification/train/mapping.json 是否存在且格式正确。"
        )

    for fine in r.fine_categories:
        if fine.id not in table:
            raise ValueError(
                f"规则表缺少细类: {fine.display_name} (ID={fine.id})"
            )
        entry = table[fine.id]
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            raise ValueError(
                f"规则表条目格式错误: fine_id={fine.id}, "
                f"期望 (category_id, advice_str)"
            )
        cat_id = entry[0]
        valid_cats = [int(c) for c in GarbageCategory]
        if cat_id not in valid_cats:
            raise ValueError(
                f"无效的垃圾类别ID: {cat_id} (细类={fine.display_name})"
            )


# ============================================================
# RuleEngine 类
# ============================================================

class RuleEngine:
    """
    规则引擎：fineCategory → (GarbageCategory, disposalAdvice)

    使用方式:
        engine = RuleEngine()
        category, advice = engine.classify(fine_id=0)
        # → (GarbageCategory.RECYCLABLE, "1. 倒空内容物...")

    支持自定义规则表以适配不同地方法规:
        custom_rules = {
            0: (0, "北京规则：投入可回收物桶"),
            ...
        }
        engine = RuleEngine(rule_table=custom_rules)
    """

    def __init__(self, rule_table: Optional[dict] = None):
        """
        Args:
            rule_table: 自定义规则表 {fine_id: (category_id, advice_str)}
                        为 None 时使用内置 DEFAULT_RULE_TABLE。
        """
        if rule_table is not None:
            self._table = rule_table
        else:
            self._table = _init_rule_table()
        _validate_rule_table(self._table)

    def classify(self, fine_id: int) -> tuple[int, str]:
        """
        细类 → 四大类 + 投放建议

        Args:
            fine_id: 全局细类ID

        Returns:
            (category_id, disposal_advice)

        Raises:
            KeyError: 细类ID未在规则表中定义
        """
        try:
            cat_id, advice = self._table[fine_id]
            return cat_id, advice
        except KeyError:
            name = get_fine_category_display_name(fine_id)
            raise KeyError(
                f"规则表未找到细类别映射: {name} (ID={fine_id}). 请检查 rule_table."
            )

    def classify_batch(
        self, fine_ids: list[int]
    ) -> list[tuple[int, str]]:
        """批量映射"""
        return [self.classify(fid) for fid in fine_ids]

    @property
    def rule_table(self) -> dict:
        """只读访问规则表"""
        return self._table

    def explain(self, fine_id: int) -> str:
        """生成分类解释文本"""
        cat_id, advice = self.classify(fine_id)
        fine_name = get_fine_category_display_name(fine_id)
        cat_name = CATEGORY_CN.get(cat_id, "未知类别")
        return f"[{fine_name}] → {cat_name}\n投放建议: {advice}"


# ============================================================
# 便捷函数
# ============================================================

_default_engine: Optional[RuleEngine] = None


def get_default_engine() -> RuleEngine:
    """获取默认规则引擎实例（延迟初始化）"""
    global _default_engine
    if _default_engine is None:
        _default_engine = RuleEngine()
    return _default_engine


def classify(fine_id: int) -> tuple[int, str]:
    """快捷调用：使用默认规则引擎"""
    return get_default_engine().classify(fine_id)
