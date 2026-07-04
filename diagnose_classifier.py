"""
分类器训练-推理不一致诊断脚本 v2

修复：
  1. cv2 用 imdecode + np.fromfile 绕过 Windows 中文路径问题
  2. 增加 --single 模式测试单张新图片
  3. 真正对比 BGR vs RGB 的差异

用法：
    # 从训练集随机抽 20 张图片测试
    python diagnose_classifier.py --weights weights/convnext_hierarchical_best.pth

    # 测试单张新图片（你实际测试用的那种）
    python diagnose_classifier.py --weights weights/convnext_hierarchical_best.pth --single path/to/your/image.jpg
"""

import sys
import random
import argparse
from pathlib import Path

import numpy as np

_FILE = Path(__file__).resolve()
_PROJECT_ROOT = _FILE.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from PIL import Image
import cv2

from garbage_classifier.config import ModelConfig, get_registry, reset_registry
from garbage_classifier.models.attribute_net import HierarchicalClassifierWrapper
from garbage_classifier.data.discovery import discover_classification_datasets


def collect_test_samples(data_root: str, n: int = 20) -> list:
    """从分类数据集中随机抽 N 张图片"""
    reset_registry()
    r = get_registry()
    if not r.is_loaded():
        print("[ERROR] registry 未加载")
        sys.exit(1)

    specs = discover_classification_datasets(data_root)
    if not specs:
        print(f"[ERROR] 在 {data_root} 下没发现任何分类数据集")
        sys.exit(1)

    from garbage_classifier.data.classification_dataset import GarbageClassificationDataset
    all_samples = []
    for spec in specs:
        ds = GarbageClassificationDataset(
            str(spec.image_root),
            class_to_fine_id=spec.mapping,
            input_size=224,
        )
        all_samples.extend(ds.samples)
        print(f"  [{spec.name}]: {len(ds.samples)} 样本")

    if not all_samples:
        print("[ERROR] 没找到任何样本")
        sys.exit(1)

    print(f"[INFO] 总样本数: {len(all_samples)}")
    samples = random.sample(all_samples, min(n, len(all_samples)))

    out = []
    for path, fine_id in samples:
        fine = next((f for f in r.fine_categories if f.id == fine_id), None)
        name = fine.display_name if fine else f"unknown_id_{fine_id}"
        out.append((path, fine_id, name))
    return out


# ---- 三种加载方式 ----

def load_pil_rgb(path: str) -> np.ndarray:
    """方式 a: PIL + convert RGB —— 训练时的加载方式"""
    img = Image.open(path).convert("RGB")
    return np.array(img)  # (H, W, 3) RGB


def load_cv2_bgr_fixed(path: str) -> np.ndarray:
    """方式 b: cv2 + imdecode(np.fromfile) —— 绕过中文路径，返回 BGR"""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cv2.imdecode 失败: {path}")
    return img  # (H, W, 3) BGR


def load_cv2_rgb_fixed(path: str) -> np.ndarray:
    """方式 c: cv2 + imdecode + BGR2RGB —— 正确的 cv2 用法，返回 RGB"""
    img = load_cv2_bgr_fixed(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # (H, W, 3) RGB


def evaluate_method(classifier, r, samples, load_fn, method_name, print_detail=True):
    """用指定加载方式评估分类器"""
    print(f"\n--- 加载方式: {method_name} ---")
    correct_fine = 0
    correct_cat = 0
    total = 0
    confs = []

    for i, item in enumerate(samples):
        if len(item) == 3:  # (path, fine_id, display_name)
            path, true_fine_id, true_name = item
        else:  # single mode: (path,)
            path = item[0]
            true_fine_id = None
            true_name = "(unknown)"

        try:
            roi = load_fn(path)
        except Exception as e:
            print(f"  [跳过] {path}: 加载失败 {e}")
            continue

        total += 1
        cat_id, fine_id, conf = classifier.classify(roi)

        if true_fine_id is not None:
            cat_correct = (cat_id == r.fine_to_category.get(true_fine_id, -1))
            fine_correct = (fine_id == true_fine_id)
            if cat_correct:
                correct_cat += 1
            if fine_correct:
                correct_fine += 1
        confs.append(conf)

        if print_detail and i < 10:
            mark = "OK" if (true_fine_id is not None and fine_id == true_fine_id) else "XX"
            true_cat = r.fine_to_category.get(true_fine_id, -1) if true_fine_id is not None else "?"
            pred_name = next((f.display_name for f in r.fine_categories if f.id == fine_id), "?")
            print(f"  {mark} [{conf:.3f}] 真实={true_name}(cat={true_cat}) | "
                  f"预测={pred_name}(cat={cat_id})")

    cat_acc = correct_cat / total if total > 0 else 0
    fine_acc = correct_fine / total if total > 0 else 0
    avg_conf = np.mean(confs) if confs else 0

    print(f"  >> 大类准确率: {cat_acc:.1%} ({correct_cat}/{total})")
    print(f"  >> 细类准确率: {fine_acc:.1%} ({correct_fine}/{total})")
    print(f"  >> 平均置信度: {avg_conf:.3f}")

    return {"cat_acc": cat_acc, "fine_acc": fine_acc, "avg_conf": avg_conf, "total": total}


def main():
    parser = argparse.ArgumentParser(description="分类器诊断 v2")
    parser.add_argument("--data_dir", default="./datasets", help="数据集根目录")
    parser.add_argument("--weights", default=None, help="权重路径")
    parser.add_argument("--n", type=int, default=20, help="抽样数量")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--single", default=None, help="测试单张图片路径（不走数据集）")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    reset_registry()
    r = get_registry()

    cfg = ModelConfig()
    if args.weights:
        cfg.attr_model_path = args.weights

    weights_path = Path(cfg.attr_model_path) if cfg.attr_model_path else None
    if weights_path is None or not weights_path.exists():
        print(f"[ERROR] 权重不存在: {weights_path}")
        sys.exit(1)

    print(f"[INFO] 权重: {weights_path}")
    print(f"[INFO] registry: num_fine={r.num_fine}, counts={r.get_category_counts()}")
    print()

    print("[INFO] 加载分类器...")
    classifier = HierarchicalClassifierWrapper(cfg)
    print(f"[INFO] 模型加载完成")
    print()

    # ---- 三种加载方式 ----
    methods = [
        ("PIL RGB  (训练时用法)", load_pil_rgb),
        ("cv2 BGR  (常见误用)",   load_cv2_bgr_fixed),
        ("cv2 RGB  (正确用法)",   load_cv2_rgb_fixed),
    ]

    if args.single:
        # ---- 单张图片测试模式 ----
        img_path = Path(args.single)
        if not img_path.exists():
            print(f"[ERROR] 图片不存在: {img_path}")
            sys.exit(1)
        print(f"[INFO] 测试单张图片: {img_path}")
        print("=" * 100)

        for method_name, load_fn in methods:
            print(f"\n--- 加载方式: {method_name} ---")
            try:
                roi = load_fn(str(img_path))
                print(f"  图片 shape: {roi.shape}, dtype: {roi.dtype}")
            except Exception as e:
                print(f"  [加载失败] {e}")
                continue

            cat_id, fine_id, conf = classifier.classify(roi)
            cat_name = next((k for k, v in {"可回收物":0,"有害垃圾":1,"厨余垃圾":2,"其他垃圾":3}.items() if v == cat_id), "?")
            fine_name = next((f.display_name for f in r.fine_categories if f.id == fine_id), "?")
            print(f"  预测大类: {cat_name} (id={cat_id})")
            print(f"  预测细类: {fine_name} (id={fine_id})")
            print(f"  置信度: {conf:.4f}")

            # 同时打印 logits 帮助诊断
            with __import__("contextlib").suppress(Exception):
                import torch
                from garbage_classifier.utils.image_utils import preprocess_for_attr_net
                tensor = preprocess_for_attr_net(roi, cfg.attr_input_size)
                batch_t = torch.from_numpy(tensor).to(classifier.device)
                with torch.no_grad():
                    out = classifier._model(batch_t)
                    cat_logits = out["category_logits"][0]
                    cat_probs = torch.softmax(cat_logits, dim=-1)
                    print(f"  category_logits: {cat_logits.cpu().tolist()}")
                    print(f"  category_probs:   {[round(p, 4) for p in cat_probs.cpu().tolist()]}")
                    for i, sub_logits in enumerate(out["sub_logits"]):
                        probs = torch.softmax(sub_logits[0], dim=-1)
                        print(f"  sub_head[{i}] probs: {[round(p, 3) for p in probs.cpu().tolist()]}")
    else:
        # ---- 数据集抽样测试模式 ----
        data_root = str(_PROJECT_ROOT / args.data_dir) if not Path(args.data_dir).is_absolute() else args.data_dir
        samples = collect_test_samples(data_root, args.n)
        print(f"[INFO] 抽取 {len(samples)} 张训练集图片进行诊断")
        print("=" * 100)

        results_summary = {}
        for method_name, load_fn in methods:
            results_summary[method_name] = evaluate_method(
                classifier, r, samples, load_fn, method_name, print_detail=True
            )

        # ---- 总结 ----
        print()
        print("=" * 100)
        print("诊断结论：")
        pil = results_summary["PIL RGB  (训练时用法)"]
        bgr = results_summary["cv2 BGR  (常见误用)"]
        cv_rgb = results_summary["cv2 RGB  (正确用法)"]

        print(f"  PIL RGB  : cat={pil['cat_acc']:.1%}, fine={pil['fine_acc']:.1%}, conf={pil['avg_conf']:.3f} (n={pil['total']})")
        print(f"  cv2 BGR  : cat={bgr['cat_acc']:.1%}, fine={bgr['fine_acc']:.1%}, conf={bgr['avg_conf']:.3f} (n={bgr['total']})")
        print(f"  cv2 RGB  : cat={cv_rgb['cat_acc']:.1%}, fine={cv_rgb['fine_acc']:.1%}, conf={cv_rgb['avg_conf']:.3f} (n={cv_rgb['total']})")

        print()
        if bgr["total"] == 0 or cv_rgb["total"] == 0:
            print("[结论] cv2 仍然读不到图片（中文路径问题未解决）")
        elif pil["fine_acc"] > 0.7 and bgr["fine_acc"] < 0.4 and abs(cv_rgb["fine_acc"] - pil["fine_acc"]) < 0.2:
            print("[结论] 确认根因：RGB/BGR 通道顺序问题")
            print("  - PIL RGB 和 cv2 RGB 准确率都高 → 通道正确就行")
            print("  - cv2 BGR 准确率低 → 通道反了，ImageNet 预训练失效")
            print("  - 修复：统一用 PIL 加载，或在 preprocess 中强制 BGR2RGB")
        elif pil["fine_acc"] > 0.7 and abs(bgr["fine_acc"] - cv_rgb["fine_acc"]) < 0.1:
            print("[结论] 通道顺序不是问题（BGR 和 RGB 准确率差不多）")
            print("  - 如果实际测试仍随机，问题在别处：")
            print("    1. 新图片与训练数据分布差异过大")
            print("    2. YOLO ROI 裁剪导致的分布偏移")
            print("    3. 预处理数值差异（PIL.Resize vs cv2.resize 的插值算法不同）")
        elif pil["fine_acc"] < 0.5:
            print("[结论] 即使 PIL RGB 加载也准确率低 → 模型或权重问题")
        else:
            print("[结论] 需要人工分析，请把以上输出贴给我")


if __name__ == "__main__":
    main()
