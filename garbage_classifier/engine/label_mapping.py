"""
青净校园 — 标签映射与投放建议

集中管理细分类别的中英文名称、四大类颜色、投放指引文案，
供规则引擎和前端展示统一引用。

注意：细分类别现在从 CategoryRegistry 动态加载，
不再使用硬编码的 SubCategory 枚举。
"""

from typing import Optional

from garbage_classifier.config import GarbageCategory, get_registry, get_default_config


# ============================================================
# 细分类别名称 (动态)
# ============================================================

def get_fine_category_name(fine_id: int) -> str:
    """获取细类中文名（文件夹名，如 "可回收物_充电宝"）"""
    r = get_registry()
    fine = r.get_fine(fine_id)
    if fine is not None:
        return fine.name
    return f"未知细类#{fine_id}"


def get_fine_category_display_name(fine_id: int) -> str:
    """获取细类纯物品名（去掉大类前缀，如 "充电宝"）"""
    r = get_registry()
    fine = r.get_fine(fine_id)
    if fine is not None:
        return fine.display_name
    return f"未知#{fine_id}"


# ============================================================
# 细分类别英文名 (动态)
# ============================================================

def get_fine_category_en(fine_id: int) -> str:
    """获取细类英文名（拼音/翻译，暂用 display_name 小写）"""
    name = get_fine_category_display_name(fine_id)
    # 简单处理：直接返回中文名（后续可通过 mapping.json 扩展 en 字段）
    return name


# ============================================================
# 四大类标签 (保持静态)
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
# 统一从 ModelConfig 获取，避免重复定义
CATEGORY_COLOR: dict[int, tuple] = get_default_config().category_colors


# ============================================================
# 投放建议 (动态 + 大类 fallback)
# ============================================================

# 四大类通用投放指引（fallback 用）
CATEGORY_DISPOSAL_TIPS: dict[int, str] = {
    GarbageCategory.RECYCLABLE: (
        "1. 倒空内容物并简单冲洗；2. 压扁或拆解以节省空间；"
        "3. 投入蓝色可回收物桶。"
    ),
    GarbageCategory.HAZARDOUS: (
        "1. 轻拿轻放，保持原包装；2. 投入红色有害垃圾桶。"
        "注意：切勿随意丢弃，避免污染环境。"
    ),
    GarbageCategory.KITCHEN_WASTE: (
        "1. 沥干水分；2. 去除包装袋/保鲜膜；3. 投入绿色厨余垃圾桶。"
    ),
    GarbageCategory.OTHER: (
        "1. 投入灰色/黑色其他垃圾桶。"
    ),
}


def get_disposal_advice(fine_id: int) -> str:
    """
    获取细类的投放建议。

    优先级:
      1. mapping.json 中该细类的 advice 字段
      2. 该细类所属大类的通用建议 (fallback)
    """
    r = get_registry()
    fine = r.get_fine(fine_id)
    if fine is not None and fine.advice:
        return fine.advice

    # fallback: 大类通用建议
    cat_id = r.fine_to_category.get(fine_id, GarbageCategory.OTHER)
    return CATEGORY_DISPOSAL_TIPS.get(cat_id, "请按当地垃圾分类规定投放。")


# ============================================================
# 细类举例 (动态)
# ============================================================

def get_fine_category_examples(fine_id: int) -> list[str]:
    """
    获取细类的物品举例。

    优先读 mapping.json 的 examples 字段，fallback 返回空列表。
    """
    r = get_registry()
    fine = r.get_fine(fine_id)
    if fine is not None:
        # 目前 mapping.json 没有 examples 字段，后续可扩展
        return []
    return []


# ============================================================
# 向后兼容别名 (供旧代码过渡)
# ============================================================

# SUBCATEGORY_CN 和 SUBCATEGORY_EN 已被 get_fine_category_name / get_fine_category_display_name 替代
# 保留字典形式供 visualization.py 等模块使用
def _build_compat_dict(fn) -> dict:
    """构建 {fine_id: name} 兼容字典"""
    r = get_registry()
    if not r.is_loaded():
        return {}
    return {f.id: fn(f.id) for f in r.fine_categories}


# 延迟计算的兼容字典（模块级访问时自动填充）
class _LazyCompatDict(dict):
    """延迟加载的兼容字典，首次访问时从 registry 填充"""
    def __init__(self, builder):
        super().__init__()
        self._builder = builder
        self._filled = False

    def _ensure_filled(self):
        if not self._filled:
            self.update(self._builder())
            self._filled = True

    def __getitem__(self, key):
        self._ensure_filled()
        return super().__getitem__(key)

    def get(self, key, default=None):
        self._ensure_filled()
        return super().get(key, default)

    def __contains__(self, key):
        self._ensure_filled()
        return super().__contains__(key)

    def __len__(self):
        self._ensure_filled()
        return super().__len__()

    def __iter__(self):
        self._ensure_filled()
        return super().__iter__()


SUBCATEGORY_CN = _LazyCompatDict(lambda: _build_compat_dict(get_fine_category_display_name))
SUBCATEGORY_EN = _LazyCompatDict(lambda: _build_compat_dict(get_fine_category_en))
DISPOSAL_ADVICE = _LazyCompatDict(lambda: _build_compat_dict(get_disposal_advice))
SUBCATEGORY_EXAMPLES = _LazyCompatDict(lambda: _build_compat_dict(get_fine_category_examples))
