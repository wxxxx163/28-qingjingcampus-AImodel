#!/usr/bin/env python
"""
青净校园 — 命令行推理入口

输入图片，输出：大类 / 子类 / 置信度

用法:
    python infer.py test.jpg
    python infer.py test.jpg --device cpu
    python infer.py test.jpg --no-detection    # 跳过检测，直接对整图分类
"""

import argparse
import logging
import sys
from pathlib import Path

from typing import Optional

import numpy as np
from PIL import Image

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("infer")


def parse_args():
    parser = argparse.ArgumentParser(description="青净校园 命令行推理")
    parser.add_argument("image", help="输入图片路径")
    parser.add_argument("--device", default="cpu", help="推理设备 (cpu/cuda)")
    parser.add_argument("--no-detection", action="store_true",
                        help="跳过目标检测，直接将整张图作为分类输入")
    parser.add_argument("--weights", default=None,
                        help="分类器权重路径 (默认: weights/convnext_hierarchical_best.pth)")
    return parser.parse_args()


def infer_full_pipeline(image: np.ndarray, device: str, weights_path: Optional[str]):
    """完整管线: YOLO 检测 → 裁剪 → ConvNeXt 分类 → 规则引擎"""
    from garbage_classifier.config import ModelConfig
    from garbage_classifier.models.pipeline import GarbageClassificationPipeline

    config = ModelConfig(device=device)
    if weights_path:
        config.attr_model_path = weights_path

    pipeline = GarbageClassificationPipeline(config)
    pipeline._ensure_initialized()

    results = pipeline.classify(image)

    if not results:
        print("未检测到垃圾目标。")
        return

    # 按置信度降序
    results.sort(key=lambda r: r.confidence, reverse=True)

    print()
    for i, r in enumerate(results, 1):
        print(f"  目标{i}: {r.category_name} / {r.subcategory_name} / 置信度 {r.confidence:.3f}")
        print(f"         投放建议: {r.disposal_advice}")
        print(f"         位置: ({r.box[0]}, {r.box[1]}) → ({r.box[2]}, {r.box[3]})")
        print()


def infer_direct(image: np.ndarray, device: str, weights_path: Optional[str]):
    """直接分类（不使用检测器，适用于单物品图片）"""
    import torch
    from garbage_classifier.config import ModelConfig
    from garbage_classifier.models.attribute_net import HierarchicalClassifierWrapper
    from garbage_classifier.engine.rule_engine import RuleEngine
    from garbage_classifier.engine.label_mapping import SUBCATEGORY_CN, CATEGORY_CN
    from garbage_classifier.utils.image_utils import preprocess_for_attr_net

    config = ModelConfig(device=device)
    if weights_path:
        config.attr_model_path = weights_path

    classifier = HierarchicalClassifierWrapper(config)
    rule_engine = RuleEngine()

    # 预处理
    input_size = config.attr_input_size
    tensor = preprocess_for_attr_net(image, input_size)
    batch = np.concatenate([tensor], axis=0)
    batch_t = torch.from_numpy(batch).to(classifier.device)

    with torch.no_grad():
        cat_ids, sub_ids, confs = classifier._model.predict(batch_t)

    cat_id = int(cat_ids[0])
    sub_id = int(sub_ids[0])
    conf = float(confs[0])

    advice = rule_engine.classify(sub_id)[1]

    cat_name = CATEGORY_CN.get(cat_id, "未知")
    sub_name = SUBCATEGORY_CN.get(sub_id, "未知")

    print()
    print(f"  {cat_name} / {sub_name} / 置信度 {conf:.3f}")
    print(f"  投放建议: {advice}")
    print()


def main():
    args = parse_args()

    img_path = Path(args.image)
    if not img_path.exists():
        logger.error("文件不存在: %s", img_path)
        sys.exit(1)

    try:
        img = Image.open(img_path).convert("RGB")
    except Exception as e:
        logger.error("无法读取图片: %s", e)
        sys.exit(1)

    img_np = np.array(img)
    logger.info("图片尺寸: %dx%d", img_np.shape[1], img_np.shape[0])

    weights_path = args.weights

    if args.no_detection:
        infer_direct(img_np, args.device, weights_path)
    else:
        try:
            infer_full_pipeline(img_np, args.device, weights_path)
        except Exception as e:
            logger.warning("完整管线失败 (%s)，回退到直接分类模式。", e)
            infer_direct(img_np, args.device, weights_path)


if __name__ == "__main__":
    main()
