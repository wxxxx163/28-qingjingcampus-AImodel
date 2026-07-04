"""
检测数据集准备

将 COCO 格式公开数据集转为 YOLO 格式，支持多源合并。

数据流程:
    COCO JSON ──→ YOLO 格式 (单类 waste)
    多源数据集 ──→ 合并 → 统一训练/验证集

YOLO 格式:
    images/train/*.jpg    图片
    labels/train/*.txt    标签 (每行: 0 <x> <y> <w> <h>，class 固定为 0=waste)
"""

import json
import logging
import shutil
from pathlib import Path
from typing import Optional, Tuple, Dict, List

import numpy as np


logger = logging.getLogger(__name__)


# ============================================================
# 通用 COCO → YOLO 转换（单类 waste）
# ============================================================

def convert_coco_to_yolo(
    annotations_path: str,
    images_root: str,
    output_dir: str,
    train_ratio: float = 0.85,
    dataset_prefix: str = "",
) -> Tuple[str, str]:
    """
    将任意 COCO 格式检测数据集转为 YOLO 单类格式。

    所有标注目标统一映射为 class 0 (waste)，具体垃圾分类由下游
    ConvNeXt 层级分类器完成。

    Args:
        annotations_path: COCO annotations.json 路径
        images_root: 图片文件所在目录
        output_dir: YOLO 格式输出目录
        train_ratio: 训练集比例
        dataset_prefix: 图片文件名前缀（用于多源合并时避免重名）

    Returns:
        (train_images_dir, val_images_dir)
    """
    ann_path = Path(annotations_path)
    img_root = Path(images_root)

    if not ann_path.exists():
        raise FileNotFoundError(f"标注文件不存在: {ann_path}")

    with open(ann_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    # 索引
    images = {img["id"]: img for img in coco["images"]}

    # 收集标注
    img_annotations: Dict[int, list] = {}
    for ann in coco["annotations"]:
        img_id = ann["image_id"]
        img_annotations.setdefault(img_id, []).append(ann)

    # 输出目录
    out = Path(output_dir)
    for split in ["train", "val"]:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    # 分流
    img_ids = list(img_annotations.keys())
    np.random.seed(42)
    np.random.shuffle(img_ids)
    split_idx = int(len(img_ids) * train_ratio)
    splits = {"train": img_ids[:split_idx], "val": img_ids[split_idx:]}

    # 逐图写入
    train_count, val_count = 0, 0

    for split_name, ids in splits.items():
        for img_id in ids:
            img_info = images[img_id]
            file_name = img_info["file_name"]

            # 定位图片
            img_path = _resolve_image_path(img_root, file_name)
            if img_path is None:
                logger.debug("图片缺失，跳过: %s", file_name)
                continue

            # 输出文件名（可选前缀）
            src_name = file_name.replace("/", "_").replace("\\", "_")
            if dataset_prefix:
                src_name = f"{dataset_prefix}_{src_name}"
            dst_img = out / "images" / split_name / src_name
            dst_label = out / "labels" / split_name / (Path(src_name).stem + ".txt")

            shutil.copy(img_path, dst_img)

            # 写标签 — 统一为单类 waste (class=0)
            img_w, img_h = img_info["width"], img_info["height"]
            with open(dst_label, "w") as f:
                for ann in img_annotations[img_id]:
                    x, y, w, h = ann["bbox"]
                    cx = (x + w / 2) / img_w
                    cy = (y + h / 2) / img_h
                    nw = w / img_w
                    nh = h / img_h
                    f.write(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")

            if split_name == "train":
                train_count += 1
            else:
                val_count += 1

    logger.info("COCO → YOLO: train=%d val=%d → %s", train_count, val_count, output_dir)

    return (
        str(out / "images" / "train"),
        str(out / "images" / "val"),
    )


def _resolve_image_path(images_root: Path, file_name: str) -> Optional[Path]:
    """
    解析 COCO image file_name 到实际文件路径。

    尝试顺序：
      1. images_root / file_name
      2. images_root / Path(file_name).name  (去掉子目录)
      3. 在 images_root 下递归搜索
    """
    # 1. 直接路径
    direct = images_root / file_name
    if direct.exists():
        return direct

    # 2. 只取文件名
    bare = images_root / Path(file_name).name
    if bare.exists():
        return bare

    # 3. 在 images/ 子目录中搜索
    img_subdir = images_root / "images" / file_name
    if img_subdir.exists():
        return img_subdir

    img_bare = images_root / "images" / Path(file_name).name
    if img_bare.exists():
        return img_bare

    # 4. 递归查找（带缓存，仅首次）
    for p in images_root.rglob(Path(file_name).name):
        return p

    return None


# ============================================================
# 多源合并
# ============================================================

def merge_detection_datasets(
    dataset_specs: list,
    output_dir: str,
    train_ratio: float = 0.85,
) -> Tuple[str, str]:
    """
    将多个检测数据集转换并合并到统一 YOLO 目录。

    Args:
        dataset_specs: DetectionDatasetSpec 列表 (from discovery module)
        output_dir: 合并后的输出目录
        train_ratio: 训练集比例

    Returns:
        (merged_train_dir, merged_val_dir)
    """
    out = Path(output_dir)
    # 清理旧数据
    for split in ["train", "val"]:
        img_dir = out / "images" / split
        lbl_dir = out / "labels" / split
        if img_dir.exists():
            shutil.rmtree(img_dir)
        if lbl_dir.exists():
            shutil.rmtree(lbl_dir)
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

    total_train, total_val = 0, 0

    for spec in dataset_specs:
        logger.info("转换检测数据集: %s", spec.name)

        # 每个数据集转换到临时目录
        tmp_dir = out / f"_tmp_{spec.name}"
        train_dir, val_dir = convert_coco_to_yolo(
            annotations_path=str(spec.annotations_path),
            images_root=str(spec.images_root),
            output_dir=str(tmp_dir),
            train_ratio=train_ratio,
            dataset_prefix=spec.name,
        )

        # 合并到统一目录
        for split, src_dir in [("train", train_dir), ("val", val_dir)]:
            src_path = Path(src_dir)
            dst_img_dir = out / "images" / split
            dst_lbl_dir = out / "labels" / split

            for img_file in src_path.iterdir():
                if img_file.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                    shutil.copy(img_file, dst_img_dir / img_file.name)
                    # 对应的 label
                    lbl_name = img_file.stem + ".txt"
                    lbl_src = tmp_dir / "labels" / split / lbl_name
                    if lbl_src.exists():
                        shutil.copy(lbl_src, dst_lbl_dir / lbl_name)

                    if split == "train":
                        total_train += 1
                    else:
                        total_val += 1

        # 清理临时目录
        shutil.rmtree(tmp_dir, ignore_errors=True)

    logger.info("合并完成: train=%d val=%d", total_train, total_val)

    return (
        str(out / "images" / "train"),
        str(out / "images" / "val"),
    )


# ============================================================
# TACO 专用转换（向后兼容 wrapper）
# ============================================================

def convert_taco_to_yolo(
    taco_dir: str,
    output_dir: str,
    train_ratio: float = 0.85,
    cleaned_annotations_path: Optional[str] = None,
) -> Tuple[str, str]:
    """
    将 TACO COCO 格式转为 YOLO 单类检测格式（向后兼容 wrapper）。

    Args:
        taco_dir: TACO 数据集根目录 (含 data/annotations.json)
        output_dir: 输出目录
        train_ratio: 训练集比例
        cleaned_annotations_path: 清洗后的标注文件路径

    Returns:
        (train_dir, val_dir)
    """
    taco_root = Path(taco_dir)

    if cleaned_annotations_path and Path(cleaned_annotations_path).exists():
        ann_path = Path(cleaned_annotations_path)
        logger.info("使用清洗后标注: %s", ann_path)
    else:
        ann_path = taco_root / "data" / "annotations.json"
        if cleaned_annotations_path:
            logger.warning("清洗标注不存在 (%s)，回退原始文件", cleaned_annotations_path)

    return convert_coco_to_yolo(
        annotations_path=str(ann_path),
        images_root=str(taco_root / "data"),
        output_dir=output_dir,
        train_ratio=train_ratio,
    )


def create_detection_yaml(
    train_dir: str,
    val_dir: str,
    output_path: str,
):
    """
    生成 YOLO data.yaml（单类 waste 检测）。

    Args:
        train_dir: 训练图片目录
        val_dir: 验证图片目录
        output_path: data.yaml 输出路径
    """
    # YOLO data.yaml 路径规则: train/val 是相对于 path 的路径
    # 所以 path 指向 images 父目录，train/val 只写最后的目录名
    images_dir = Path(train_dir).parent  # .../detection_yolo/images
    yaml_content = f"""# YOLO 检测数据集配置（单类 waste）
path: {images_dir}
train: {Path(train_dir).name}
val: {Path(val_dir).name}

nc: 1
names: ["waste"]
"""
    Path(output_path).write_text(yaml_content, encoding="utf-8")
    logger.info("data.yaml → %s", output_path)
