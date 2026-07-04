"""
数据集自动发现模块

约定优于配置：扫描 datasets/detection/ 和 datasets/classification/
目录，自动发现检测和分类数据集。同时兼容旧的 datasets/ 根目录结构。

检测数据集约定:
    datasets/detection/<name>/
        annotations.json          ← COCO 格式标注 (必需)
        images/                   ← 图片目录 (或平铺在根目录)

分类数据集约定:
    datasets/classification/<name>/
        <类别文件夹>/              ← 文件夹名匹配 GENERIC_MAPPING
        mapping.json              ← 【可选】{文件夹名: SubCategory 0-17}

使用方式:
    from garbage_classifier.data.discovery import (
        discover_detection_datasets,
        discover_classification_datasets,
    )
    det_specs = discover_detection_datasets("./datasets")
    cls_specs = discover_classification_datasets("./datasets")
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from garbage_classifier.config import get_registry

logger = logging.getLogger(__name__)


# ============================================================
# Data classes
# ============================================================

@dataclass
class DetectionDatasetSpec:
    """单个检测数据集的元数据"""
    name: str                              # 数据集名称
    annotations_path: Path                 # COCO annotations.json 路径
    images_root: Path                      # 图片根目录


@dataclass
class ClassificationDatasetSpec:
    """单个分类数据集的元数据"""
    name: str                              # 数据集名称
    image_root: Path                       # 包含类别文件夹的根目录
    mapping: Dict[str, int] = field(default_factory=dict)  # 文件夹名(小写) → fine_id


# ============================================================
# 工具函数
# ============================================================

def _load_json_mapping(path: Path) -> dict:
    """加载 JSON 映射文件，不存在或格式错误返回 {}"""
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            logger.warning("%s 格式错误：应为 JSON 对象，已忽略", path)
            return {}
        return data
    except (json.JSONDecodeError, OSError) as e:
        logger.warning("无法读取 %s: %s", path, e)
        return {}


def _find_class_root(root: Path, max_depth: int = 5) -> Path:
    """
    递归查找包含类别子目录的实际数据目录（处理 Kaggle 等嵌套结构）。
    """
    from garbage_classifier.data.classification_dataset import GENERIC_NAME_MAP
    known_classes = set(GENERIC_NAME_MAP.keys())

    current = root
    for _ in range(max_depth):
        subdirs = [d for d in current.iterdir() if d.is_dir()]
        subdir_names = {d.name.lower() for d in subdirs}
        if subdir_names & known_classes:
            return current
        if subdirs:
            current = subdirs[0]
        else:
            break
    return root


# ============================================================
# 检测数据集发现
# ============================================================

def discover_detection_datasets(data_root: str) -> List[DetectionDatasetSpec]:
    """
    扫描检测数据集。

    扫描顺序：
      1. datasets/detection/<name>/  ← 新规范
      2. data_root/taco*/TACO-master ← 旧兼容

    去重规则：以数据集名称为准，先发现的优先。

    注意：YOLO 检测阶段为单类 waste 检测，所有 COCO 类别统一映射为 class 0。
    具体垃圾分类由下游 ConvNeXt 层级分类器完成。
    """
    root = Path(data_root)
    found: Dict[str, DetectionDatasetSpec] = {}

    # ---- 新规范: datasets/detection/<name>/ ----
    new_dir = root / "detection"
    if new_dir.is_dir():
        for sub in sorted(new_dir.iterdir()):
            if not sub.is_dir():
                continue
            ann_path = sub / "annotations.json"
            if not ann_path.exists():
                continue

            name = sub.name
            logger.info("发现检测数据集 [%s]: %s", name, ann_path)

            # 图片根目录
            img_root = sub / "images"
            if not img_root.is_dir():
                img_root = sub  # 图片平铺在根目录

            found[name] = DetectionDatasetSpec(
                name=name,
                annotations_path=ann_path,
                images_root=img_root,
            )

    # ---- 旧兼容: taco*/TACO-master ----
    for taco_candidate in root.glob("taco*/TACO-master"):
        name = "taco"
        if name in found:
            continue  # 新规范已发现则跳过

        ann_path = taco_candidate / "data" / "annotations.json"
        if not ann_path.exists():
            continue

        logger.info("发现检测数据集 [%s] (旧路径): %s", name, ann_path)
        found[name] = DetectionDatasetSpec(
            name=name,
            annotations_path=ann_path,
            images_root=taco_candidate / "data",
        )

    result = list(found.values())
    logger.info("检测数据集: 共发现 %d 个", len(result))
    return result


# ============================================================
# 分类数据集发现
# ============================================================

def discover_classification_datasets(data_root: str) -> List[ClassificationDatasetSpec]:
    """
    扫描分类数据集。

    扫描顺序：
      1. datasets/classification/<name>/  ← 新规范
      2. data_root/trashnet*/dataset-resized ← 旧兼容
      3. data_root/kaggle*                   ← 旧兼容

    去重规则：以数据集名称为准，先发现的优先。
    """
    from garbage_classifier.data.classification_dataset import (
        TRASHNET_NAME_MAP,
        GENERIC_NAME_MAP,
    )

    root = Path(data_root)
    found: Dict[str, ClassificationDatasetSpec] = {}

    # ---- 新规范: datasets/classification/<name>/ ----
    new_dir = root / "classification"
    if new_dir.is_dir():
        for sub in sorted(new_dir.iterdir()):
            if not sub.is_dir():
                continue
            name = sub.name

            # 构建 mapping：文件夹名 → fine_id
            mapping = _load_class_mapping_for_classification(sub, {})
            if not mapping:
                logger.warning("分类数据集 [%s] 无有效类别映射，跳过", name)
                continue

            logger.info("发现分类数据集 [%s]: %s (%d 个类别)", name, sub, len(mapping))
            found[name] = ClassificationDatasetSpec(
                name=name,
                image_root=sub,
                mapping=mapping,
            )

    # ---- 旧兼容: trashnet*/dataset-resized ----
    for trashnet_candidate in root.glob("trashnet*/dataset-resized"):
        name = "trashnet"
        if name in found:
            continue

        # 正确解析 fine_id：英文类别名 → folder_name → fine_id
        r = get_registry()
        trashnet_mapping = {}
        for eng_name, folder_name in TRASHNET_NAME_MAP.items():
            fine = r.get_fine_by_name(folder_name)
            if fine is not None:
                trashnet_mapping[eng_name] = fine.id
            else:
                logger.warning("  TrashNet 类别 '%s' → '%s' 未在 registry 中找到", eng_name, folder_name)

        logger.info("发现分类数据集 [%s] (旧路径): %s (%d 个类别映射)", name, trashnet_candidate, len(trashnet_mapping))
        found[name] = ClassificationDatasetSpec(
            name=name,
            image_root=trashnet_candidate,
            mapping=trashnet_mapping,
        )

    # ---- 旧兼容: kaggle* ----
    for kaggle_candidate in root.glob("kaggle*"):
        name = "kaggle"
        if name in found:
            continue

        # 正确解析 fine_id：英文类别名 → folder_name → fine_id
        r = get_registry()
        kaggle_mapping = {}
        for eng_name, folder_name in GENERIC_NAME_MAP.items():
            fine = r.get_fine_by_name(folder_name)
            if fine is not None:
                kaggle_mapping[eng_name] = fine.id
            else:
                logger.warning("  Kaggle 类别 '%s' → '%s' 未在 registry 中找到", eng_name, folder_name)

        kaggle_root = _find_class_root(kaggle_candidate)
        logger.info("发现分类数据集 [%s] (旧路径): %s (%d 个类别映射)", name, kaggle_root, len(kaggle_mapping))
        found[name] = ClassificationDatasetSpec(
            name=name,
            image_root=kaggle_root,
            mapping=kaggle_mapping,
        )

    result = list(found.values())
    logger.info("分类数据集: 共发现 %d 个", len(result))
    return result


def _load_class_mapping_for_classification(
    dataset_dir: Path,
    generic_mapping: Dict[str, int],
) -> Dict[str, int]:
    """
    加载分类数据集的类别映射。

    优先级：
      1. mapping.json（若存在，且使用新格式含 fine_id）
      2. 按文件夹名在 GENERIC_NAME_MAP 中查找对应 fine_id
    未匹配的文件夹跳过并警告。

    Returns:
        {文件夹名(小写): fine_id}
    """
    from garbage_classifier.data.classification_dataset import GENERIC_NAME_MAP
    from garbage_classifier.config import get_registry

    r = get_registry()

    # 尝试 mapping.json
    mapping_file = dataset_dir / "mapping.json"
    json_map = _load_json_mapping(mapping_file)
    if json_map:
        # 检测是否为新格式（含 fine_id）
        first_val = next(iter(json_map.values()), None)
        if isinstance(first_val, dict) and "fine_id" in first_val:
            result = {}
            for folder_name, meta in json_map.items():
                fine_id = meta.get("fine_id")
                if fine_id is not None:
                    result[str(folder_name).lower()] = fine_id
            logger.info("  使用 mapping.json (新格式): %d 条映射", len(result))
            return result

    # 回退：用 GENERIC_NAME_MAP 匹配
    logger.info("  未找到新格式 mapping.json，使用 GENERIC_NAME_MAP 匹配")
    result: Dict[str, int] = {}
    for sub_dir in sorted(dataset_dir.iterdir()):
        if not sub_dir.is_dir():
            continue
        folder_name = sub_dir.name.lower()
        # 先尝试直接用文件夹名在 registry 中查找
        fine = r.get_fine_by_name(sub_dir.name)
        if fine is not None:
            result[folder_name] = fine.id
            continue
        # 再尝试 GENERIC_NAME_MAP
        mapped_name = GENERIC_NAME_MAP.get(folder_name)
        if mapped_name:
            fine = r.get_fine_by_name(mapped_name)
            if fine is not None:
                result[folder_name] = fine.id
                continue
        logger.warning("  文件夹 '%s' 未匹配到任何细类，已跳过。", sub_dir.name)

    return result
