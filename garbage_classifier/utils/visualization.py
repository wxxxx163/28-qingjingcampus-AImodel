"""
青净校园 — 结果可视化

将检测框、分类标签、置信度等信息叠加到图像上。
"""

from __future__ import annotations

import base64
import logging
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import List, Optional

import numpy as np
from PIL import Image as PILImage, ImageDraw, ImageFont

logger = logging.getLogger(__name__)


def _cv2():
    """延迟导入 cv2"""
    import cv2 as _cv
    return _cv

from garbage_classifier.engine.label_mapping import (
    CATEGORY_CN,
    CATEGORY_COLOR,
    SUBCATEGORY_CN,
)


# ============================================================
# 中文字体查找
# ============================================================

# 常用中文字体候选路径 (Windows / Linux / macOS)
_CJK_FONT_CANDIDATES = [
    # Windows
    "C:/Windows/Fonts/msyh.ttc",       # 微软雅黑
    "C:/Windows/Fonts/simhei.ttf",     # 黑体
    "C:/Windows/Fonts/simsun.ttc",     # 宋体
    "C:/Windows/Fonts/simkai.ttf",     # 楷体
    # Linux
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    # macOS
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
]

_cjk_font_cache: Optional[ImageFont.FreeTypeFont] = None


def _get_cjk_font(size: int = 20) -> ImageFont.FreeTypeFont:
    """查找并返回一个 CJK 字体，结果缓存。找不到则回退到 PIL 默认字体。"""
    global _cjk_font_cache
    if _cjk_font_cache is not None:
        # 每次调用可能 size 不同，重新创建
        pass

    for path in _CJK_FONT_CANDIDATES:
        if Path(path).exists():
            try:
                font = ImageFont.truetype(path, size)
                logger.debug("使用中文字体: %s", path)
                return font
            except Exception:
                continue

    logger.warning("未找到 CJK 字体，中文标签可能显示为方框。请安装中文字体。")
    return ImageFont.load_default()


# ============================================================
# 数据结构
# ============================================================

@dataclass
class DetectionResult:
    """单次检测结果"""
    box: tuple[int, int, int, int]         # (x1, y1, x2, y2) 像素坐标
    confidence: float                       # 检测置信度
    class_id: int                           # 检测类别


@dataclass
class ClassificationResult:
    """单目标完整分类结果（检测 + 层级分类 + 规则）"""
    box: tuple[int, int, int, int]        # (x1, y1, x2, y2)
    detection_conf: float                   # 检测置信度
    category_id: int                        # 四大类ID
    category_name: str                      # 四大类中文名
    subcategory_id: int                     # 子类ID
    subcategory_name: str                   # 子类中文名
    confidence: float                       # 综合置信度 (category × sub)
    disposal_advice: str                    # 投放建议


# ============================================================
# 可视化函数
# ============================================================

def draw_results(
    image: np.ndarray,
    results: List[ClassificationResult],
    line_width: int = 2,
    font_scale: float = 0.6,
) -> np.ndarray:
    """
    在图像上绘制检测框和分类结果。

    Args:
        image: 输入图像 (H, W, 3) BGR uint8
        results: 分类结果列表
        line_width: 边框宽度
        font_scale: 字体缩放

    Returns:
        带标注的图像 (H, W, 3) BGR
    """
    img = image.copy()
    font = _cv2().FONT_HERSHEY_SIMPLEX

    for r in results:
        x1, y1, x2, y2 = r.box
        color = CATEGORY_COLOR.get(r.category_id, (128, 128, 128))

        # 绘制边框
        _cv2().rectangle(img, (x1, y1), (x2, y2), color, line_width)

        # 标签文本: 子类 | 大类 (置信度)
        label = f"{r.subcategory_name} | {r.category_name} ({r.confidence:.0%})"

        (tw, th), baseline = _cv2().getTextSize(label, font, font_scale, line_width)

        # 标签背景
        bg_y1 = max(0, y1 - th - 8)
        bg_y2 = y1
        _cv2().rectangle(img, (x1, bg_y1), (x1 + tw + 6, bg_y2), color, -1)

        # 标签文字
        _cv2().putText(
            img, label, (x1 + 3, y1 - 5),
            font, font_scale, (255, 255, 255), line_width, _cv2().LINE_AA,
        )

    return img


def draw_detection_boxes(
    image: np.ndarray,
    detections: List[DetectionResult],
    color: tuple = (0, 255, 0),
    line_width: int = 2,
) -> np.ndarray:
    """仅绘制检测框（不含分类结果）。单类 waste 检测，统一使用绿色框。"""
    img = image.copy()
    for d in detections:
        x1, y1, x2, y2 = d.box
        _cv2().rectangle(img, (x1, y1), (x2, y2), color, line_width)
        label = f"waste {d.confidence:.0%}"
        _cv2().putText(
            img, label, (x1, max(0, y1 - 5)),
            _cv2().FONT_HERSHEY_SIMPLEX, 0.5, color, line_width, _cv2().LINE_AA,
        )
    return img


def create_summary_text(results: List[ClassificationResult]) -> str:
    """生成识别结果摘要文本"""
    if not results:
        return "未检测到垃圾目标。"

    lines = [f"检测到 {len(results)} 件垃圾:"]
    for i, r in enumerate(results, 1):
        lines.append(
            f"  [{i}] {r.subcategory_name} → {r.category_name} "
            f"(置信度={r.confidence:.0%})"
        )
        lines.append(f"      {r.disposal_advice}")
    return "\n".join(lines)


# ============================================================
# PIL 绘制 (支持中文)
# ============================================================

# 检测框统一红色 (RGB)
_BOX_COLOR_RGB = (220, 38, 38)        # 醒目红


def draw_results_pil(
    image_rgb: np.ndarray,
    results: List[ClassificationResult],
    best_index: Optional[int] = None,
    line_width: int = 3,
    font_size: int = 18,
) -> np.ndarray:
    """
    用 PIL/Pillow 在图像上绘制检测框和中文分类标签。

    相比 OpenCV 的 draw_results，此函数使用 PIL 渲染文字，
    支持中文字符（通过系统 CJK 字体）。

    Args:
        image_rgb: 输入图像 (H, W, 3) RGB uint8
        results: 分类结果列表
        best_index: 高亮结果的索引（粗框 + ★ 前缀），None 则不高亮
        line_width: 基础边框宽度（最佳结果会 x3）
        font_size: 标签字体大小

    Returns:
        带标注的图像 (H, W, 3) BGR uint8
    """
    # 输入即 RGB，PIL 直接可用，无需转换
    pil_img = PILImage.fromarray(image_rgb)
    draw = ImageDraw.Draw(pil_img)

    font = _get_cjk_font(font_size)

    for i, r in enumerate(results):
        x1, y1, x2, y2 = r.box
        is_best = (best_index is not None and i == best_index)

        # 边框参数
        lw = line_width * 3 if is_best else line_width

        # 标签文本
        prefix = "★ " if is_best else ""
        label = f"{prefix}{r.subcategory_name} | {r.category_name} ({r.confidence:.0%})"

        # 测量文字尺寸
        bbox = draw.textbbox((0, 0), label, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]

        # 绘制矩形边框（PIL rectangle 需要两个对角点）
        for offset in range(lw):
            draw.rectangle(
                [x1 - offset, y1 - offset, x2 + offset, y2 + offset],
                outline=_BOX_COLOR_RGB,
            )

        # 标签背景位置
        bg_y1 = max(0, y1 - th - 10)
        bg_y2 = y1
        bg_x2 = min(x1 + tw + 10, pil_img.width)

        # 绘制标签背景
        draw.rectangle([x1, bg_y1, bg_x2, bg_y2], fill=_BOX_COLOR_RGB)

        # 绘制标签文字（白色）
        text_y = bg_y1 + max(0, (bg_y2 - bg_y1 - th) // 2)
        draw.text((x1 + 4, text_y), label, fill=(255, 255, 255), font=font)

    # RGB → BGR 返回（与外部约定一致：返回 BGR）
    annotated_rgb = np.array(pil_img)
    annotated_bgr = _cv2().cvtColor(annotated_rgb, _cv2().COLOR_RGB2BGR)
    return annotated_bgr


def encode_image_to_base64(image_bgr: np.ndarray) -> str:
    """
    将 BGR 图像编码为 PNG base64 字符串。

    Args:
        image_bgr: (H, W, 3) uint8 BGR 图像

    Returns:
        纯 base64 字符串（不含 data: 前缀，由前端添加）
    """
    image_rgb = _cv2().cvtColor(image_bgr, _cv2().COLOR_BGR2RGB)
    pil_img = PILImage.fromarray(image_rgb)
    buf = BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")
