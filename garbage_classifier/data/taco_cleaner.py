"""
TACO 标注数据清洗模块

对 TACO COCO 格式标注进行三轮清洗：
  1. 移除不可靠类别（默认: Unlabeled litter, category_id=58）
  2. 过滤极小标注框（任一边 < 16px 或面积 < 256px²）
  3. 按图像分组去除近重复框（IoU > 0.85 的同类框只保留一个）

使用方式:
    from garbage_classifier.data.taco_cleaner import clean_taco_annotations
    stats = clean_taco_annotations("data/annotations.json",
                                   "data/annotations_cleaned.json")
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


# ============================================================
# IoU 计算
# ============================================================

def _compute_iou(box1: list[float], box2: list[float]) -> float:
    """
    计算 COCO 格式 [x, y, w, h] 两个框的 IoU。

    Returns:
        IoU ∈ [0, 1]
    """
    x1_a, y1_a, w_a, h_a = box1
    x1_b, y1_b, w_b, h_b = box2

    x2_a, y2_a = x1_a + w_a, y1_a + h_a
    x2_b, y2_b = x1_b + w_b, y1_b + h_b

    # 交集
    inter_x1 = max(x1_a, x1_b)
    inter_y1 = max(y1_a, y1_b)
    inter_x2 = min(x2_a, x2_b)
    inter_y2 = min(y2_a, y2_b)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    # 并集
    area_a = w_a * h_a
    area_b = w_b * h_b
    union_area = area_a + area_b - inter_area

    if union_area <= 0:
        return 0.0
    return inter_area / union_area


# ============================================================
# 过滤函数（纯函数，不修改输入）
# ============================================================

def _filter_by_category(
    coco_data: dict,
    exclude_ids: list[int],
) -> dict:
    """
    移除指定 category_id 的所有标注及其类别定义。

    Args:
        coco_data: COCO 格式标注字典
        exclude_ids: 要排除的 category_id 列表

    Returns:
        过滤后的新 COCO 字典
    """
    exclude_set = set(exclude_ids)

    # 过滤标注
    kept_annotations = [
        ann for ann in coco_data["annotations"]
        if ann["category_id"] not in exclude_set
    ]
    removed_ann_count = len(coco_data["annotations"]) - len(kept_annotations)

    # 过滤类别定义
    kept_categories = [
        cat for cat in coco_data["categories"]
        if cat["id"] not in exclude_set
    ]

    logger.info(
        "  [类别过滤] 移除 %d 条标注 (%d 个类别)",
        removed_ann_count, len(exclude_set),
    )

    return {
        **coco_data,
        "annotations": kept_annotations,
        "categories": kept_categories,
    }


def _filter_small_boxes(
    coco_data: dict,
    min_dim: int = 16,
    min_area: int = 256,
) -> dict:
    """
    过滤极小标注框。

    Args:
        coco_data: COCO 格式标注字典
        min_dim: 框宽/高的最小像素数
        min_area: 框的最小面积 (px²)

    Returns:
        过滤后的新 COCO 字典
    """
    kept = []
    removed = 0
    for ann in coco_data["annotations"]:
        _, _, w, h = ann["bbox"]
        if w < min_dim or h < min_dim or (w * h) < min_area:
            removed += 1
            continue
        kept.append(ann)

    logger.info(
        "  [小框过滤] 移除 %d 条标注 (min_dim=%dpx, min_area=%dpx²)",
        removed, min_dim, min_area,
    )

    return {**coco_data, "annotations": kept}


def _remove_near_duplicates(
    coco_data: dict,
    iou_threshold: float = 0.85,
) -> dict:
    """
    按图像分组，移除高度重叠的同类标注框。

    对于同一张图中 IoU > threshold 的同类框对，保留 annotation id 较小的。

    Args:
        coco_data: COCO 格式标注字典
        iou_threshold: IoU 阈值，超过此值视为重复

    Returns:
        去重后的新 COCO 字典
    """
    # 按 image_id 分组
    by_image: dict[int, list[dict]] = {}
    for ann in coco_data["annotations"]:
        by_image.setdefault(ann["image_id"], []).append(ann)

    kept = []
    removed = 0

    for img_id, anns in by_image.items():
        if len(anns) <= 1:
            kept.extend(anns)
            continue

        # 按 id 排序，id 小的优先保留
        anns_sorted = sorted(anns, key=lambda a: a["id"])
        image_kept = []

        for ann in anns_sorted:
            is_duplicate = False
            for existing in image_kept:
                # 不同类别不合并
                if ann["category_id"] != existing["category_id"]:
                    continue
                iou = _compute_iou(ann["bbox"], existing["bbox"])
                if iou > iou_threshold:
                    is_duplicate = True
                    break

            if is_duplicate:
                removed += 1
            else:
                image_kept.append(ann)

        kept.extend(image_kept)

    logger.info(
        "  [去重] 移除 %d 条重复标注 (IoU > %.2f)",
        removed, iou_threshold,
    )

    return {**coco_data, "annotations": kept}


# ============================================================
# 主入口
# ============================================================

def clean_taco_annotations(
    input_path: str,
    output_path: str,
    min_dim: int = 16,
    min_area: int = 256,
    iou_threshold: float = 0.85,
    exclude_category_ids: Optional[list[int]] = None,
) -> dict:
    """
    清洗 TACO COCO 标注文件，输出清洗后的新文件。

    Args:
        input_path: 原始 annotations.json 路径
        output_path: 清洗后输出路径
        min_dim: 框的最小边长 (px)，默认 16
        min_area: 框的最小面积 (px²)，默认 256
        iou_threshold: 去重 IoU 阈值，默认 0.85
        exclude_category_ids: 要排除的类别 ID 列表，默认 [58] (Unlabeled litter)

    Returns:
        清洗后的 COCO 字典

    Example:
        >>> stats = clean_taco_annotations(
        ...     "taco/data/annotations.json",
        ...     "taco/data/annotations_cleaned.json",
        ... )
    """
    if exclude_category_ids is None:
        exclude_category_ids = [58]  # Unlabeled litter

    logger.info("=" * 50)
    logger.info("TACO 标注清洗")
    logger.info("  输入: %s", input_path)
    logger.info("  输出: %s", output_path)
    logger.info("=" * 50)

    # 加载
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    n_images = len(data.get("images", []))
    n_annotations = len(data.get("annotations", []))
    n_categories = len(data.get("categories", []))
    logger.info("原始数据: %d 图片, %d 标注, %d 类别", n_images, n_annotations, n_categories)
    logger.info("  标注数: %d", n_annotations)

    # 三轮清洗
    data = _filter_by_category(data, exclude_category_ids)
    data = _filter_small_boxes(data, min_dim=min_dim, min_area=min_area)
    data = _remove_near_duplicates(data, iou_threshold=iou_threshold)

    # 统计
    n_final = len(data["annotations"])
    n_removed = n_annotations - n_final
    logger.info("最终保留: %d 标注 (移除 %d, %.1f%%)",
                n_final, n_removed, 100 * n_removed / max(n_annotations, 1))

    # 统计失去所有标注的图片
    annotated_image_ids = {ann["image_id"] for ann in data["annotations"]}
    all_image_ids = {img["id"] for img in data.get("images", [])}
    empty_images = all_image_ids - annotated_image_ids
    if empty_images:
        logger.info("无标注图片: %d 张 (后续转换时将自动跳过)", len(empty_images))

    # 写入
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)

    logger.info("清洗完成: %s", output_path)

    return data
