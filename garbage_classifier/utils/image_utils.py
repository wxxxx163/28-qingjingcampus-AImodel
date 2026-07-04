"""
青净校园 — 图像处理工具

封装图像预处理、ROI 裁剪、尺寸归一化等通用操作。
"""

from __future__ import annotations

import numpy as np
from typing import Tuple


def _cv2():
    """延迟导入 cv2，避免未安装时阻塞包加载"""
    import cv2 as _cv
    return _cv


def load_image(path: str, rgb: bool = True) -> np.ndarray:
    """
    从路径加载图像（支持中文/Unicode 路径）。

    注意: cv2.imread 在 Windows 下无法读取含中文的路径，因此这里改用
          np.fromfile + cv2.imdecode 的方式绕过限制。

    Args:
        path: 图像文件路径
        rgb: True 返回 RGB，False 返回 BGR（OpenCV 默认）

    Returns:
        np.ndarray: (H, W, 3) uint8 图像
    """
    cv = _cv2()
    # np.fromfile 直接按二进制读取文件（不受路径编码影响），
    # cv2.imdecode 从内存缓冲区解码图像
    try:
        buf = np.fromfile(path, dtype=np.uint8)
    except (FileNotFoundError, OSError) as e:
        raise FileNotFoundError(f"无法读取图像: {path}") from e
    if buf.size == 0:
        raise FileNotFoundError(f"图像文件为空或不存在: {path}")
    img = cv.imdecode(buf, cv.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"无法解码图像（可能已损坏）: {path}")
    if rgb:
        img = cv.cvtColor(img, cv.COLOR_BGR2RGB)
    return img


def resize_image(
    image: np.ndarray,
    target_size: "int | Tuple[int, int]",
    keep_ratio: bool = True,
) -> np.ndarray:
    """
    缩放图像。

    Args:
        image: 输入图像 (H, W, C)
        target_size: 目标尺寸。int 表示正方形边长；tuple 表示 (width, height)
        keep_ratio: 是否保持宽高比（letterbox 填充）

    Returns:
        缩放后图像
    """
    if isinstance(target_size, int):
        target_size = (target_size, target_size)

    h, w = image.shape[:2]
    tw, th = target_size

    if keep_ratio:
        scale = min(tw / w, th / h)
        nw, nh = int(w * scale), int(h * scale)
        resized = _cv2().resize(image, (nw, nh), interpolation=_cv2().INTER_LINEAR)
        canvas = np.full((th, tw, 3), 114, dtype=np.uint8)
        dy, dx = (th - nh) // 2, (tw - nw) // 2
        canvas[dy:dy + nh, dx:dx + nw] = resized
        return canvas
    else:
        return _cv2().resize(image, target_size, interpolation=_cv2().INTER_LINEAR)


def crop_roi(
    image: np.ndarray,
    box: Tuple[int, int, int, int],
    margin: float = 0.0,
) -> np.ndarray:
    """
    根据边界框裁剪 ROI 区域。

    Args:
        image: 输入图像 (H, W, C)
        box: (x1, y1, x2, y2) 左上 + 右下坐标（像素）
        margin: 外扩比例 [0, 1]，0.1 表示向四周扩展 10%

    Returns:
        裁剪后的 ROI 图像
    """
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box

    # 应用 margin
    bw, bh = x2 - x1, y2 - y1
    mx, my = int(bw * margin), int(bh * margin)
    x1, y1 = max(0, x1 - mx), max(0, y1 - my)
    x2, y2 = min(w, x2 + mx), min(h, y2 + my)

    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"无效的边界框: ({x1}, {y1}, {x2}, {y2})")

    return image[y1:y2, x1:x2]


def preprocess_for_attribute_net(
    roi: np.ndarray,
    target_size: int = 224,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> np.ndarray:
    """
    为分类网络预处理 ROI 图像（归一化 + ImageNet 标准化）。

    Args:
        roi: 裁剪后的 ROI 图像 (H, W, 3) RGB uint8
        target_size: 网络输入尺寸
        mean: ImageNet 均值
        std: ImageNet 标准差

    Returns:
        np.ndarray: (1, 3, target_size, target_size) float32，已归一化
    """
    img = resize_image(roi, target_size, keep_ratio=False)
    img = img.astype(np.float32) / 255.0
    img = (img - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)
    img = np.transpose(img, (2, 0, 1))  # HWC → CHW
    img = np.expand_dims(img, axis=0)    # CHW → NCHW
    return img


def preprocess_for_yolo(
    image: np.ndarray,
    target_size: int = 640,
) -> np.ndarray:
    """
    为 YOLOv26 预处理图像。

    Args:
        image: 输入图像 (H, W, 3) RGB uint8
        target_size: 网络输入尺寸

    Returns:
        np.ndarray: (1, 3, target_size, target_size) float32 [0, 1]
    """
    img = resize_image(image, target_size, keep_ratio=True)
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, axis=0)
    return img


# 别名：供新架构 ConvNeXt 使用
preprocess_for_attr_net = preprocess_for_attribute_net
