"""
分类数据集准备

将公开分类数据集映射到动态细分类别，生成 PyTorch Dataset。

数据流程:
    TrashNet / Kaggle / 自定义  ──→ 类别映射 ──→ 细类 Dataset

映射逻辑:
    公开数据集类别 → folder_name → fine_id
"""

import os
import json
import logging
from pathlib import Path
from typing import Optional, Tuple, Dict

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image

from garbage_classifier.config import GarbageCategory, get_registry

logger = logging.getLogger(__name__)


# ============================================================
# 公开数据集 → folder_name 映射表
# ============================================================

# TrashNet 6类 → folder_name（用于按名查找 fine_id）
# 注意：TrashNet 的 glass 不区分颜色，统一映射到 "玻璃制品"（fine_id=4）
# 与 GENERIC_NAME_MAP 中 brown-glass/green-glass 的映射一致
TRASHNET_NAME_MAP = {
    "glass":    "可回收物_酒瓶",       # 玻璃制品（fine_id=4，display_name="玻璃制品"）
    "paper":    "可回收物_纸板箱",
    "cardboard": "可回收物_纸板箱",
    "plastic":  "可回收物_饮料瓶",
    "metal":    "可回收物_易拉罐",
    "trash":    "其他垃圾_一次性快餐盒",
}

# 通用类别名 → folder_name
GENERIC_NAME_MAP = {
    "battery":       "有害垃圾_干电池",
    "biological":    "厨余垃圾_水果果皮",
    "brown-glass":   "可回收物_酒瓶",
    "cardboard":     "可回收物_纸板箱",
    "clothes":       "可回收物_旧衣服",
    "green-glass":   "可回收物_酒瓶",
    "metal":         "可回收物_易拉罐",
    "paper":         "可回收物_纸板箱",
    "plastic":       "可回收物_饮料瓶",
    "shoes":         "可回收物_皮鞋",
    "trash":         "其他垃圾_一次性快餐盒",
    "white-glass":   "可回收物_玻璃杯",
    "food_waste":    "厨余垃圾_剩饭剩菜",
    "vegetable":     "厨余垃圾_菜叶菜根",
    "fruit":         "厨余垃圾_水果果皮",
    "medicine":      "有害垃圾_过期药物",
    "cigarette":     "其他垃圾_烟蒂",
    "ceramic":       "其他垃圾_破碎花盆及碟碗",
    "tissue":        "其他垃圾_废纸巾",
    "paint":         "有害垃圾_废油漆",
    "fluorescent":   "有害垃圾_荧光灯管",
    "flower":        "厨余垃圾_菜叶菜根",     # 近似（花卉植物 → 菜叶残渣）
    "tableware":     "其他垃圾_一次性快餐盒",
    "contaminated":  "其他垃圾_污损塑料",
}


def _resolve_fine_id(folder_name: str) -> Optional[int]:
    """将 folder_name 解析为 fine_id，如果 registry 中没有则返回 None"""
    r = get_registry()
    fine = r.get_fine_by_name(folder_name)
    if fine is not None:
        return fine.id
    return None


class GarbageClassificationDataset(Dataset):
    """
    垃圾分类细类 PyTorch Dataset。

    Args:
        image_dir: 图片目录（或其父目录）
        class_to_fine_id: 类别名 → fine_id 映射
        transform: torchvision transforms
        input_size: 网络输入尺寸
    """

    def __init__(
        self,
        image_dir: str,
        class_to_fine_id: Optional[Dict[str, int]] = None,
        transform=None,
        input_size: int = 224,
    ):
        self.root = Path(image_dir)
        self.input_size = input_size
        self.class_to_fine_id = class_to_fine_id or {}
        self.samples = self._scan()
        logger.info("分类数据集: %d 样本 (来自 %s)", len(self.samples), image_dir)

        if transform is None:
            from torchvision import transforms
            self.transform = transforms.Compose([
                transforms.Resize((input_size, input_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ])
        else:
            self.transform = transform

    def _scan(self) -> list:
        """扫描图片，匹配类别"""
        samples = []
        # 子目录模式: dataset/<class>/<img>.jpg
        for class_dir in self.root.iterdir():
            if class_dir.is_dir():
                class_name = class_dir.name
                # 直接按文件夹名查 fine_id
                fine_id = None
                if class_name in self.class_to_fine_id:
                    fine_id = self.class_to_fine_id[class_name]
                else:
                    # 尝试文件夹名（小写）匹配
                    fine_id = self.class_to_fine_id.get(class_name.lower())

                if fine_id is None:
                    # 尝试用 GENERIC_NAME_MAP 转换
                    mapped_name = GENERIC_NAME_MAP.get(class_name.lower())
                    if mapped_name:
                        fine_id = _resolve_fine_id(mapped_name)

                if fine_id is not None:
                    for img_path in class_dir.glob("*"):
                        if img_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                            samples.append((str(img_path), fine_id))

        # 如果没找到子目录结构，尝试扫描平铺目录并从文件名推断
        if not samples:
            for img_path in self.root.glob("*"):
                if img_path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    fname = img_path.stem.lower()
                    for key, folder_name in GENERIC_NAME_MAP.items():
                        if key in fname:
                            fine_id = _resolve_fine_id(folder_name)
                            if fine_id is not None:
                                samples.append((str(img_path), fine_id))
                            break

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, int]:
        img_path, fine_id = self.samples[idx]

        try:
            img = Image.open(img_path).convert("RGB")
        except Exception:
            img = Image.new("RGB", (self.input_size, self.input_size))

        img_t = self.transform(img)

        # 返回 (category_id, global_fine_id)
        # global_fine_id 供 compute_loss (sub CE + SupCon) 使用
        r = get_registry()
        cat_id = r.fine_to_category.get(fine_id, 0)

        return img_t, cat_id, fine_id


def create_classification_dataset(
    dataset_specs: list = None,
    input_size: int = 224,
    val_ratio: float = 0.15,
) -> Tuple[Dataset, Dataset]:
    """
    从 ClassificationDatasetSpec 列表构建训练/验证集。

    Args:
        dataset_specs: ClassificationDatasetSpec 列表 (from discovery module)
        input_size: 输入尺寸
        val_ratio: 验证集比例

    Returns:
        (train_dataset, val_dataset)
    """
    if dataset_specs is None:
        dataset_specs = []

    all_samples = []

    for spec in dataset_specs:
        if not spec.image_root.exists():
            logger.warning("分类数据集 [%s] 路径不存在: %s", spec.name, spec.image_root)
            continue
        # 构建 class_name → fine_id 映射
        class_to_fine_id = {}
        r = get_registry()
        for folder_name in spec.mapping:
            fine = r.get_fine_by_name(folder_name)
            if fine is not None:
                class_to_fine_id[folder_name] = fine.id
            else:
                # 尝试按小写匹配
                for f in r.fine_categories:
                    if f.name.lower() == folder_name.lower():
                        class_to_fine_id[folder_name] = f.id
                        break

        ds = GarbageClassificationDataset(
            str(spec.image_root),
            class_to_fine_id=class_to_fine_id,
            input_size=input_size,
        )
        all_samples.extend(ds.samples)
        logger.info("  [%s]: %d 样本", spec.name, len(ds.samples))

    if not all_samples:
        raise RuntimeError("没有找到任何分类数据。请先下载数据集。")

    logger.info("总样本数: %d", len(all_samples))

    # 按类别分层划分
    from collections import defaultdict
    by_class = defaultdict(list)
    for path, label in all_samples:
        by_class[label].append((path, label))

    train_samples, val_samples = [], []
    np.random.seed(42)
    for label, items in by_class.items():
        np.random.shuffle(items)
        split = max(1, int(len(items) * val_ratio))
        train_samples.extend(items[split:])
        val_samples.extend(items[:split])

    logger.info("训练: %d, 验证: %d", len(train_samples), len(val_samples))

    from torchvision import transforms

    # 训练集：带数据增强
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(input_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # 验证集：无增强
    val_transform = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_ds = _SamplesDataset(train_samples, train_transform, input_size)
    val_ds = _SamplesDataset(val_samples, val_transform, input_size)

    return train_ds, val_ds


def create_classification_dataset_legacy(
    trashnet_dir: Optional[str] = None,
    kaggle_dir: Optional[str] = None,
    custom_dir: Optional[str] = None,
    input_size: int = 224,
    val_ratio: float = 0.15,
) -> Tuple[Dataset, Dataset]:
    """
    向后兼容 wrapper：接受旧版命名参数，内部转为 ClassificationDatasetSpec。
    """
    from garbage_classifier.data.discovery import ClassificationDatasetSpec

    specs = []
    if trashnet_dir and Path(trashnet_dir).exists():
        specs.append(ClassificationDatasetSpec(
            name="trashnet",
            image_root=Path(trashnet_dir),
            mapping={k: 0 for k in TRASHNET_NAME_MAP},  # mapping values are unused with new registry
        ))
    if kaggle_dir and Path(kaggle_dir).exists():
        specs.append(ClassificationDatasetSpec(
            name="kaggle",
            image_root=Path(kaggle_dir),
            mapping={k: 0 for k in GENERIC_NAME_MAP},
        ))
    if custom_dir and Path(custom_dir).exists():
        specs.append(ClassificationDatasetSpec(
            name="custom",
            image_root=Path(custom_dir),
            mapping={k: 0 for k in GENERIC_NAME_MAP},
        ))

    return create_classification_dataset(specs, input_size=input_size, val_ratio=val_ratio)


class _SamplesDataset(Dataset):
    """样本列表 Dataset"""
    def __init__(self, samples, transform, input_size):
        self.samples = samples
        self.transform = transform
        self.input_size = input_size

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, fine_id = self.samples[idx]
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception:
            img = Image.new("RGB", (self.input_size, self.input_size))

        img_t = self.transform(img)
        r = get_registry()
        cat_id = r.fine_to_category.get(fine_id, 0)
        # 返回 global fine_id（非 local），供 compute_loss 中的 sub CE 和 SupCon 使用
        return img_t, cat_id, fine_id
