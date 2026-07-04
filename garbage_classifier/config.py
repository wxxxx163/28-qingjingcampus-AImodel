"""
青净校园 — 核心模型配置中心

定义模型超参数、类别枚举、路径配置。所有硬编码集中于此，
保证参数可追溯、可复现。

架构:
    YOLOv26m (6类检测) → ROI → ConvNeXt-Small (层级分类)
    → 规则引擎 (fineCategory → disposalAdvice)

类别体系:
    四大类 (GarbageCategory) 固定不变
    细分类别 (FineCategory) 从数据集 mapping.json 动态加载
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Dict, List, Optional

import torch

logger = logging.getLogger(__name__)


# ============================================================
# 四大类枚举 (固定不变)
# ============================================================

class GarbageCategory(IntEnum):
    """最终投放四分类"""
    RECYCLABLE = 0      # 可回收物   🔵
    HAZARDOUS = 1       # 有害垃圾   🔴
    KITCHEN_WASTE = 2   # 厨余垃圾   🟢
    OTHER = 3           # 其他垃圾   ⚫


NUM_CATEGORIES: int = len(GarbageCategory)  # 4


# ============================================================
# 大类前缀映射 (用于从文件夹名推导大类)
# ============================================================

_CATEGORY_PREFIX_MAP: Dict[str, GarbageCategory] = {
    "可回收物": GarbageCategory.RECYCLABLE,
    "有害垃圾": GarbageCategory.HAZARDOUS,
    "厨余垃圾": GarbageCategory.KITCHEN_WASTE,
    "其他垃圾": GarbageCategory.OTHER,
}


# ============================================================
# 细分类别 (动态加载，替代旧的 SubCategory 枚举)
# ============================================================

@dataclass
class FineCategory:
    """单个细分类别"""
    id: int                             # 全局细类ID (0-based)
    name: str                           # 文件夹名，如 "可回收物_充电宝"
    display_name: str                   # 纯物品名，如 "充电宝"（去掉大类前缀）
    category_id: int                    # 所属大类ID (0-3)
    advice: str = ""                    # 投放建议（空则用大类通用建议）


class CategoryRegistry:
    """
    从数据集 mapping.json 加载的类别注册表。

    替代旧的硬编码 SubCategory 枚举，支持动态细分类别。
    单例模式，首次调用 get_registry() 时加载。

    使用方式:
        registry = get_registry()
        fine = registry.get_fine(5)       # FineCategory
        cat_id = registry.fine_to_category[5]  # 大类ID
        count = registry.num_fine          # 细类总数
    """

    def __init__(self, mapping_path: Optional[str] = None):
        self.fine_categories: List[FineCategory] = []
        self.category_to_fines: Dict[int, List[int]] = {i: [] for i in range(NUM_CATEGORIES)}
        self.fine_to_category: Dict[int, int] = {}
        self.offsets: List[int] = [0] * NUM_CATEGORIES
        self.num_fine: int = 0
        self._name_to_id: Dict[str, int] = {}  # 文件夹名 → fine_id

        if mapping_path:
            self._load(mapping_path)

    # ----------------------------------------------------------
    # 加载
    # ----------------------------------------------------------

    def _load(self, mapping_path: str) -> None:
        """从 mapping.json 加载细分类别定义"""
        path = Path(mapping_path)
        if not path.exists():
            raise FileNotFoundError(f"mapping.json 不存在: {path}")

        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        fines: List[FineCategory] = []

        for folder_name, meta in raw.items():
            if not isinstance(meta, dict):
                # 跳过非 dict 条目（旧格式整数、注释字符串等）
                continue
            if "fine_id" not in meta and "category_id" not in meta:
                # 旧格式兼容: {folder_name: subcategory_id}
                logger.warning("mapping.json 可能使用旧格式，跳过: %s", folder_name)
                continue

            fine_id = meta.get("fine_id", len(fines))
            cat_id = meta.get("category_id")

            # 如果没显式指定 category_id，从文件夹名前缀推导
            if cat_id is None:
                cat_id = int(self._derive_category(folder_name))

            display_name = meta.get("display_name", folder_name.split("_", 1)[-1])
            advice = meta.get("advice", "")

            fines.append(FineCategory(
                id=fine_id,
                name=folder_name,
                display_name=display_name,
                category_id=cat_id,
                advice=advice,
            ))

        # 构建 _name_to_id：所有 folder_name → fine_id（含合并类别）
        self._name_to_id = {}
        for folder_name, meta in raw.items():
            if isinstance(meta, dict) and "fine_id" in meta:
                self._name_to_id[folder_name] = meta["fine_id"]

        # 按 fine_id 排序后去重（多个 folder 可映射到同一 fine_id）
        fines.sort(key=lambda f: f.id)
        seen: set[int] = set()
        unique: List[FineCategory] = []
        for f in fines:
            if f.id not in seen:
                seen.add(f.id)
                unique.append(f)

        self.fine_categories = unique
        self.num_fine = len(unique)

        # 构建派生映射（仅唯一 fine_id）
        self.category_to_fines = {i: [] for i in range(NUM_CATEGORIES)}
        for f in unique:
            self.category_to_fines[f.category_id].append(f.id)
            self.fine_to_category[f.id] = f.category_id

        # 计算 offsets: 每个大类第一个细类的全局ID
        self.offsets = [0] * NUM_CATEGORIES
        for cat_id in range(NUM_CATEGORIES):
            ids = self.category_to_fines[cat_id]
            self.offsets[cat_id] = min(ids) if ids else 0

        logger.info(
            "CategoryRegistry 加载完成: %d 细类 (可回收物:%d 有害:%d 厨余:%d 其他:%d)",
            self.num_fine,
            len(self.category_to_fines[0]),
            len(self.category_to_fines[1]),
            len(self.category_to_fines[2]),
            len(self.category_to_fines[3]),
        )

    @staticmethod
    def _derive_category(folder_name: str) -> GarbageCategory:
        """从文件夹名前缀推导大类"""
        for prefix, cat in _CATEGORY_PREFIX_MAP.items():
            if folder_name.startswith(prefix):
                return cat
        return GarbageCategory.OTHER  # fallback

    # ----------------------------------------------------------
    # 查询接口
    # ----------------------------------------------------------

    def get_fine(self, fine_id: int) -> Optional[FineCategory]:
        """按ID获取细类"""
        if 0 <= fine_id < self.num_fine:
            return self.fine_categories[fine_id]
        return None

    def get_fine_by_name(self, folder_name: str) -> Optional[FineCategory]:
        """按文件夹名获取细类"""
        fid = self._name_to_id.get(folder_name)
        if fid is not None:
            return self.get_fine(fid)
        return None

    def get_category_fine_ids(self, cat_id: int) -> List[int]:
        """返回某个大类下所有细类ID的排序列表"""
        return sorted(self.category_to_fines.get(cat_id, []))

    def local_to_global(self, cat_id: int, local_id: int) -> int:
        """局部ID (0..count-1) → 全局 fine_id。支持非连续 fine_id。"""
        ids = self.get_category_fine_ids(cat_id)
        if 0 <= local_id < len(ids):
            return ids[local_id]
        return ids[0] if ids else 0

    def global_to_local(self, fine_id: int) -> int:
        """全局 fine_id → 局部ID (0..count-1)。支持非连续 fine_id。"""
        cat_id = self.fine_to_category.get(fine_id, 0)
        ids = self.get_category_fine_ids(cat_id)
        try:
            return ids.index(fine_id)
        except ValueError:
            return 0

    def get_local_id(self, fine_id: int) -> int:
        """全局细类ID → 所属大类内部的局部ID（兼容旧接口）"""
        return self.global_to_local(fine_id)

    def get_category_counts(self) -> List[int]:
        """返回每个大类的细类数量列表，用于模型初始化"""
        return [len(self.category_to_fines[i]) for i in range(NUM_CATEGORIES)]

    def is_loaded(self) -> bool:
        return self.num_fine > 0


# ============================================================
# 全局单例
# ============================================================

_registry: Optional[CategoryRegistry] = None


# 项目根目录：garbage_classifier/ 的上一级
_PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 默认 mapping.json 路径（基于项目根目录，不依赖 cwd）
_DEFAULT_MAPPING_PATH = str(_PROJECT_ROOT / "datasets" / "classification" / "train" / "mapping.json")

# 默认分类器权重路径（基于项目根目录，不依赖 cwd）
# 训练后权重保存在 weights/convnext_hierarchical_best.pth
_DEFAULT_ATTR_WEIGHTS_PATH = str(_PROJECT_ROOT / "weights" / "convnext_hierarchical_best.pth")

# 默认 YOLO 检测器权重路径（基于项目根目录，不依赖 cwd）
# 训练后权重保存在 weights/yolo26m_garbage.pt
_DEFAULT_YOLO_WEIGHTS_PATH = str(_PROJECT_ROOT / "weights" / "yolo26m_garbage.pt")


def get_registry(mapping_path: Optional[str] = None) -> CategoryRegistry:
    """
    获取 CategoryRegistry 单例。

    首次调用时自动加载。之后忽略 mapping_path 参数。
    """
    global _registry
    if _registry is not None and _registry.is_loaded():
        return _registry

    if mapping_path is None:
        mapping_path = _DEFAULT_MAPPING_PATH

    _registry = CategoryRegistry(mapping_path)
    return _registry


def reset_registry() -> None:
    """重置 registry（测试用）"""
    global _registry
    _registry = None


# ============================================================
# 向后兼容别名（让旧代码逐步迁移）
# ============================================================

def _get_registry_or_raise():
    """获取 registry，如果未加载则抛异常"""
    r = get_registry()
    if not r.is_loaded():
        raise RuntimeError("CategoryRegistry 未加载，请先调用 get_registry()")
    return r


# 注意：以下函数替代了旧的 SUBCATEGORY_TO_CASCADE, CATEGORY_SUBCATEGORY_OFFSETS 等。
# 使用方式: registry.fine_to_category[fine_id]  替代 SUBCATEGORY_TO_CATEGORY[sub_id]
#          registry.offsets[cat_id]             替代 CATEGORY_SUBCATEGORY_OFFSETS[cat_id]
#          registry.get_category_counts()        替代 CATEGORY_SUBCATEGORY_COUNTS


# ============================================================
# 模型配置
# ============================================================

@dataclass
class ModelConfig:
    """核心模型配置，所有路径和超参数集中管理"""

    # ---------- YOLOv26 检测 ----------
    yolo_model_name: str = "yolo26m"                # ultralytics 模型名 (yolo26n/s/m/l/x)
    yolo_model_path: Optional[str] = field(default_factory=lambda: _DEFAULT_YOLO_WEIGHTS_PATH)  # 默认指向训练好的权重
    yolo_conf_threshold: float = 0.25               # 置信度阈值
    yolo_iou_threshold: float = 0.45                # NMS IoU 阈值
    yolo_max_det: int = 20                          # 单图最大检测数
    yolo_input_size: int = 640                      # 检测输入尺寸

    # ---------- ConvNeXt 层级分类 ----------
    convnext_version: str = "small"                 # "small" | "base" | "large"
    attr_input_size: int = 224                      # 分类网络输入尺寸
    num_categories: int = NUM_CATEGORIES            # 四大类 (4)
    # 细分类别数及分布 — 从 registry 动态获取
    num_fine_categories: Optional[int] = None       # 细类总数（None 则首次使用时从 registry 读取）
    category_fine_counts: Optional[List[int]] = None  # 每大类细类数（None 则从 registry 读取）
    attr_model_path: Optional[str] = field(default_factory=lambda: _DEFAULT_ATTR_WEIGHTS_PATH)  # 默认指向训练好的权重
    pretrained: bool = True                         # 是否加载 ImageNet 预训练
    dropout: float = 0.3                            # Dropout 比率

    # ---------- SupCon ----------
    use_supcon: bool = True                         # 是否启用 SupCon
    supcon_temperature: float = 0.07                # SupCon 温度参数
    supcon_projection_dim: int = 128                # SupCon 投影维度
    supcon_alpha: float = 0.3                       # SupCon 损失权重

    # ---------- 训练策略 ----------
    label_smoothing: float = 0.02                   # CrossEntropy label smoothing
    warmup_epochs: int = 5                          # 学习率线性 warmup 轮数

    # ---------- 推理管线 ----------
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")
    use_onnx: bool = False                          # 是否使用 ONNX Runtime
    onnx_yolo_path: Optional[str] = None            # YOLO ONNX 模型路径
    onnx_attr_path: Optional[str] = None            # 分类网络 ONNX 模型路径

    # ---------- 类别名称 ----------
    category_names: dict = field(default_factory=lambda: {
        0: "可回收物", 1: "有害垃圾", 2: "厨余垃圾", 3: "其他垃圾",
    })

    # ---------- 颜色 (BGR 格式, 用于可视化) ----------
    category_colors: dict = field(default_factory=lambda: {
        0: (255, 144, 30),    # 蓝色 — 可回收
        1: (60, 20, 220),     # 红色 — 有害
        2: (60, 180, 70),     # 绿色 — 厨余
        3: (128, 128, 128),   # 灰色 — 其他
    })

    def get_fine_counts(self) -> List[int]:
        """获取每大类细类数量（优先用显式设置，否则从 registry 读）"""
        if self.category_fine_counts is not None:
            return self.category_fine_counts
        r = get_registry()
        if r.is_loaded():
            return r.get_category_counts()
        raise RuntimeError(
            "无法确定细类数量。请先调用 get_registry() 加载数据，"
            "或手动设置 ModelConfig.category_fine_counts"
        )

    def get_num_fine(self) -> int:
        """获取细类总数"""
        if self.num_fine_categories is not None:
            return self.num_fine_categories
        r = get_registry()
        if r.is_loaded():
            return r.num_fine
        raise RuntimeError(
            "无法确定细类总数。请先调用 get_registry() 加载数据，"
            "或手动设置 ModelConfig.num_fine_categories"
        )


# ============================================================
# 默认配置实例
# ============================================================

_default_cfg = ModelConfig()


def get_default_config() -> ModelConfig:
    """获取默认配置"""
    return _default_cfg
