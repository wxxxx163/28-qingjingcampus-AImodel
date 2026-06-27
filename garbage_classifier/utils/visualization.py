"""
青净校园 — 结果可视化

将检测框、分类标签、置信度等信息叠加到图像上。
"""

from __future__ import annotations

import cv2
import numpy as np
from dataclasses import dataclass
from typing import List, Optional

from garbage_classifier.engine.label_mapping import (
    CATEGORY_CN,
    CATEGORY_COLOR,
    MATERIAL_CN,
    CONTAMINATION_CN,
)
from garbage_classifier.config import GarbageCategory


# ============================================================
# 数据结构
# ============================================================

@dataclass
class DetectionResult:
    """单次检测结果"""
    box: tuple[int, int, int, int]         # (x1, y1, x2, y2) 像素坐标
    confidence: float                       # 检测置信度
    class_id: int                           # 检测类别（0 = garbage）


@dataclass
class AttributeResult:
    """单目标属性识别结果"""
    material_id: int
    material_name: str
    material_conf: float
    contamination_id: int
    contamination_name: str
    contamination_conf: float


@dataclass
class ClassificationResult:
    """单目标完整分类结果（检测 + 属性 + 规则）"""
    box: tuple[int, int, int, int]
    detection_conf: float
    material_id: int
    material_name: str
    material_conf: float
    contamination_id: int
    contamination_name: str
    contamination_conf: float
    category: GarbageCategory
    category_name: str
    disposal_tip: str


# ============================================================
# 可视化函数
# ============================================================

def draw_results(
    image: np.ndarray,
    results: List[ClassificationResult],
    line_width: int = 2,
    font_scale: float = 0.6,
    show_attributes: bool = True,
) -> np.ndarray:
    """
    在图像上绘制检测框和分类结果。

    Args:
        image: 输入图像 (H, W, 3) BGR uint8
        results: 分类结果列表
        line_width: 边框宽度
        font_scale: 字体缩放
        show_attributes: 是否显示中间属性（材质 + 污染）

    Returns:
        带标注的图像 (H, W, 3) BGR
    """
    img = image.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX

    for r in results:
        x1, y1, x2, y2 = r.box
        color = CATEGORY_COLOR.get(r.category, (128, 128, 128))

        # 绘制边框
        cv2.rectangle(img, (x1, y1), (x2, y2), color, line_width)

        # 构建标签文本
        label = f"{r.category_name} ({r.detection_conf:.0%})"
        if show_attributes:
            label = (
                f"{r.category_name} | {r.material_name}({r.material_conf:.0%}) "
                f"| {r.contamination_name}({r.contamination_conf:.0%})"
            )

        # 计算文本尺寸
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, line_width)

        # 标签背景
        bg_y1 = max(0, y1 - th - 8)
        bg_y2 = y1
        cv2.rectangle(img, (x1, bg_y1), (x1 + tw + 6, bg_y2), color, -1)

        # 标签文字
        cv2.putText(
            img, label, (x1 + 3, y1 - 5),
            font, font_scale, (255, 255, 255), line_width, cv2.LINE_AA,
        )

    return img


def draw_detection_boxes(
    image: np.ndarray,
    detections: List[DetectionResult],
    color: tuple = (0, 255, 0),
    line_width: int = 2,
) -> np.ndarray:
    """
    仅绘制检测框（不含属性结果）。

    Args:
        image: 输入图像 BGR
        detections: 检测结果列表
        color: 边框颜色 (B,G,R)
        line_width: 线宽

    Returns:
        带检测框的图像
    """
    img = image.copy()
    for d in detections:
        x1, y1, x2, y2 = d.box
        cv2.rectangle(img, (x1, y1), (x2, y2), color, line_width)
        label = f"garbage {d.confidence:.0%}"
        cv2.putText(
            img, label, (x1, max(0, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, line_width, cv2.LINE_AA,
        )
    return img


def create_summary_text(results: List[ClassificationResult]) -> str:
    """
    生成识别结果摘要文本。

    Args:
        results: 分类结果列表

    Returns:
        多行文本摘要
    """
    if not results:
        return "未检测到垃圾目标。"

    lines = [f"检测到 {len(results)} 件垃圾:"]
    for i, r in enumerate(results, 1):
        lines.append(
            f"  [{i}] {r.category_name} | "
            f"材质={r.material_name}({r.material_conf:.0%}) | "
            f"污染={r.contamination_name}({r.contamination_conf:.0%}) | "
            f"检测置信度={r.detection_conf:.0%}"
        )
        lines.append(f"      {r.disposal_tip}")
    return "\n".join(lines)
