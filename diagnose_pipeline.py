"""
模拟 service /api/infer 的完整流程诊断

service.py 流程:
  PIL 加载 → pipeline.classify → YOLO 检测 → crop_roi → 分类器 → 规则引擎

本脚本逐步打印每个阶段的输出，定位 confidence 在哪一步掉下来。

用法：
    python diagnose_pipeline.py --weights weights/convnext_hierarchical_best.pth --image "C:\path\to\image.jpg"
"""

import sys
import argparse
from pathlib import Path

import numpy as np

_FILE = Path(__file__).resolve()
_PROJECT_ROOT = _FILE.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from PIL import Image

from garbage_classifier.config import ModelConfig, get_registry, reset_registry
from garbage_classifier.models.pipeline import GarbageClassificationPipeline
from garbage_classifier.models.attribute_net import HierarchicalClassifierWrapper
from garbage_classifier.utils.image_utils import crop_roi


def main():
    parser = argparse.ArgumentParser(description="Pipeline 流程诊断")
    parser.add_argument("--image", required=True, help="测试图片路径")
    parser.add_argument("--weights", default=None, help="分类器权重路径")
    parser.add_argument("--device", default="cpu", help="推理设备")
    args = parser.parse_args()

    reset_registry()
    r = get_registry()

    # ---- 加载图片（完全模拟 service.py:131）----
    img_path = Path(args.image)
    if not img_path.exists():
        print(f"[ERROR] 图片不存在: {img_path}")
        sys.exit(1)

    img = Image.open(img_path).convert("RGB")
    img_np = np.array(img)
    print(f"[INFO] 图片: {img_path}")
    print(f"[INFO] shape: {img_np.shape}, dtype: {img_np.dtype}")
    print()

    # ---- 配置 ----
    cfg = ModelConfig(device=args.device)
    if args.weights:
        cfg.attr_model_path = args.weights

    # ============================================================
    # 阶段 1：直接对整张图调分类器（基线，已知正确）
    # ============================================================
    print("=" * 80)
    print("阶段 1：直接对整张图调分类器（不走 YOLO）")
    print("=" * 80)
    classifier = HierarchicalClassifierWrapper(cfg)
    cat_id, fine_id, conf = classifier.classify(img_np)
    cat_name = {0:"可回收物",1:"有害垃圾",2:"厨余垃圾",3:"其他垃圾"}.get(cat_id, "?")
    fine_name = next((f.display_name for f in r.fine_categories if f.id == fine_id), "?")
    print(f"  预测大类: {cat_name} (id={cat_id})")
    print(f"  预测细类: {fine_name} (id={fine_id})")
    print(f"  置信度: {conf:.4f}")
    print()

    # ============================================================
    # 阶段 2：走完整 pipeline（模拟 service.py）
    # ============================================================
    print("=" * 80)
    print("阶段 2：走完整 pipeline（模拟 service.py）")
    print("=" * 80)
    pipeline = GarbageClassificationPipeline(cfg)
    pipeline._ensure_initialized()

    # ---- 2a: YOLO 检测 ----
    print("\n--- 2a: YOLO 检测 ---")
    detections = pipeline.detector.detect(img_np)
    print(f"  检测到 {len(detections)} 个目标")
    for i, det in enumerate(detections):
        x1, y1, x2, y2 = det.box
        print(f"  目标{i}: box=({x1},{y1},{x2},{y2}) size={x2-x1}x{y2-y1} conf={det.confidence:.3f}")

    if not detections:
        print("  [!] 未检测到目标，pipeline 会返回空列表")
        return

    # ---- 2b: ROI 裁剪 ----
    print("\n--- 2b: ROI 裁剪（margin=0.05）---")
    rois = [crop_roi(img_np, d.box, margin=0.05) for d in detections]
    for i, (roi, det) in enumerate(zip(rois, detections)):
        print(f"  ROI[{i}]: shape={roi.shape} (来自 box {det.box})")

    # ---- 2c: 对每个 ROI 单独调分类器 ----
    print("\n--- 2c: 对每个 ROI 调分类器 ---")
    for i, (roi, det) in enumerate(zip(rois, detections)):
        cat_id, fine_id, conf = classifier.classify(roi)
        cat_name = {0:"可回收物",1:"有害垃圾",2:"厨余垃圾",3:"其他垃圾"}.get(cat_id, "?")
        fine_name = next((f.display_name for f in r.fine_categories if f.id == fine_id), "?")
        print(f"  ROI[{i}]: {cat_name}/{fine_name} conf={conf:.4f}")

    # ---- 2d: 完整 pipeline.classify（对比）----
    print("\n--- 2d: pipeline.classify 完整调用 ---")
    results = pipeline.classify(img_np)
    for i, res in enumerate(results):
        print(f"  结果[{i}]: {res.category_name}/{res.subcategory_name} "
              f"conf={res.confidence:.4f} box={res.box}")

    print()
    print("=" * 80)
    print("对比分析：")
    print(f"  阶段1（整图直接分类）: conf={classifier.classify(img_np)[2]:.4f}")
    if results:
        best = max(results, key=lambda r: r.confidence)
        print(f"  阶段2（pipeline）: best conf={best.confidence:.4f}")
        print(f"  差异: {classifier.classify(img_np)[2] - best.confidence:.4f}")
    print("=" * 80)


if __name__ == "__main__":
    main()
