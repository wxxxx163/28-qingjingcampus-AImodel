#!/usr/bin/env python
"""
青净校园 — 模型训练入口

一键完成：发现数据 → 训练检测器 → 训练分类器

用法:
    # 完整训练
    python train.py

    # 只训练分类器（跳过检测，80 epoch + warmup + label smoothing）
    python train.py --skip_detection --epochs_cls 80

    # 指定设备
    python train.py --device cuda:0 --batch_size 32
"""

import os
import sys
import logging
import argparse
from pathlib import Path
from typing import Optional

# ============================================================
# 自动定位项目根目录，确保 garbage_classifier 包可导入
# 无论从哪个目录运行 train.py 都能正常工作
# ============================================================
_FILE_DIR = Path(__file__).resolve().parent
# 如果 train.py 被放在 garbage_classifier 包内部，向上一级
if _FILE_DIR.name == "garbage_classifier":
    _PROJECT_ROOT = _FILE_DIR.parent
else:
    _PROJECT_ROOT = _FILE_DIR
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("train")


# ============================================================
# CLI
# ============================================================





















def parse_args():
    parser = argparse.ArgumentParser(description="青净校园 模型训练")

    # 路径
    parser.add_argument("--data_dir", default="./datasets",
                        help="数据集存储目录")
    parser.add_argument("--output_dir", default="./weights",
                        help="模型权重输出目录")

    # 阶段开关
    parser.add_argument("--skip_detection", action="store_true",
                        help="跳过检测器训练")
    parser.add_argument("--skip_classification", action="store_true",
                        help="跳过分类器训练")

    # 权重管理
    parser.add_argument("--force", action="store_true",
                        help="已有权重时直接重新训练，不询问")
    parser.add_argument("--skip_cls_if_exists", action="store_true",
                        help="已有分类器权重时直接跳过训练")

    # 训练参数
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        help="训练设备 (cpu/cuda/cuda:0)")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="分类训练 batch size")
    parser.add_argument("--epochs_det", type=int, default=100,
                        help="检测器训练轮数")
    parser.add_argument("--epochs_cls", type=int, default=80,
                        help="分类器训练轮数")
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="分类器学习率")
    parser.add_argument("--supcon_alpha", type=float, default=0.3,
                        help="SupCon 损失权重")
    parser.add_argument("--warmup_epochs", type=int, default=5,
                        help="学习率 warmup 轮数 (0 = 禁用)")
    parser.add_argument("--label_smoothing", type=float, default=0.02,
                        help="CrossEntropy label smoothing (0.0 = 禁用)")
    parser.add_argument("--num_workers", type=int, default=0,
                        help="DataLoader workers")

    return parser.parse_args()


# ============================================================
# 阶段零：自动发现本地数据集
# ============================================================

def _atomic_save(model, path: str) -> None:
    """原子写入模型权重：先写临时文件，成功后再 rename，防止中断导致权重损坏"""
    import tempfile
    tmp = path + ".tmp"
    torch.save(model.state_dict(), tmp)
    os.replace(tmp, path)  # Windows 上原子操作


def discover_datasets(data_dir: str) -> dict:
    """自动发现检测和分类数据集（新旧路径兼容）"""
    from garbage_classifier.data.discovery import (
        discover_detection_datasets,
        discover_classification_datasets,
    )

    logger.info("=" * 50)
    logger.info("阶段 0/3: 发现本地数据集")
    logger.info("=" * 50)

    det_specs = discover_detection_datasets(data_dir)
    cls_specs = discover_classification_datasets(data_dir)

    if not det_specs and not cls_specs:
        logger.warning("未找到任何数据集！")
        logger.warning("检测数据集请放入: %s/detection/<名称>/", data_dir)
        logger.warning("分类数据集请放入: %s/classification/<名称>/", data_dir)
        logger.warning("或保留旧路径: %s/taco/, %s/trashnet/, %s/kaggle*/", data_dir, data_dir, data_dir)

    return {
        "detection_datasets": det_specs,
        "classification_datasets": cls_specs,
    }


# ============================================================
# 阶段二：训练检测器
# ============================================================

def stage_train_detector(args, dataset_paths: dict) -> str:
    logger.info("=" * 50)
    logger.info("阶段 2/3: 训练 YOLOv26m 检测器")
    logger.info("=" * 50)

    from garbage_classifier.data.detection_dataset import (
        create_detection_yaml,
        merge_detection_datasets,
    )
    from garbage_classifier.data.taco_cleaner import clean_taco_annotations
    from garbage_classifier.config import ModelConfig

    cfg = ModelConfig(device=args.device)
    det_data_dir = Path(args.data_dir) / "detection_yolo"
    det_data_dir.mkdir(parents=True, exist_ok=True)

    det_specs = dataset_paths.get("detection_datasets", [])

    if det_specs:
        # ---- 对 TACO 数据集做清洗 ----
        for spec in det_specs:
            if spec.name == "taco":
                raw_ann = spec.annotations_path
                cleaned_ann = raw_ann.parent / "annotations_cleaned.json"
                if not cleaned_ann.exists() or args.force:
                    logger.info("清洗 TACO 标注...")
                    clean_taco_annotations(str(raw_ann), str(cleaned_ann))
                    # 更新 spec 指向清洗后文件
                    spec.annotations_path = cleaned_ann
                else:
                    logger.info("清洗标注已存在，跳过清洗 (%s)", cleaned_ann)
                    spec.annotations_path = cleaned_ann

        # ---- 多源合并转换 ----
        train_dir, val_dir = merge_detection_datasets(
            det_specs,
            str(det_data_dir),
            train_ratio=0.85,
        )
    else:
        logger.warning("未找到检测数据集，检测器将使用预训练权重")
        (det_data_dir / "images" / "train").mkdir(parents=True, exist_ok=True)
        (det_data_dir / "images" / "val").mkdir(parents=True, exist_ok=True)
        train_dir = str(det_data_dir / "images" / "train")
        val_dir = str(det_data_dir / "images" / "val")

    # 生成 data.yaml
    yaml_path = str(det_data_dir / "data.yaml")
    create_detection_yaml(train_dir, val_dir, yaml_path)

    # YOLO 训练
    try:
        from ultralytics import YOLO
    except ImportError:
        logger.error("需要 ultralytics 库: pip install ultralytics")
        raise

    logger.info("加载 %s ...", cfg.yolo_model_name)
    model = YOLO(f"{cfg.yolo_model_name}.pt")

    logger.info("开始训练 (epochs=%d, device=%s)", args.epochs_det, args.device)
    model.train(
        data=yaml_path,
        epochs=args.epochs_det,
        imgsz=cfg.yolo_input_size,
        batch=args.batch_size,
        device=args.device,
        workers=args.num_workers,
        name="garbage_detector",
        exist_ok=True,
    )

    # 保存权重
    weights_dir = Path(args.output_dir)
    weights_dir.mkdir(parents=True, exist_ok=True)
    det_weights = str(weights_dir / "yolo26m_garbage.pt")
    model.save(det_weights)
    logger.info("检测器权重: %s", det_weights)

    return det_weights


# ============================================================
# 阶段三：训练分类器
# ============================================================

def stage_train_classifier(args, dataset_paths: dict) -> str:
    logger.info("=" * 50)
    logger.info("阶段 3/3: 训练 ConvNeXt 层级分类器 + SupCon")
    logger.info("=" * 50)

    import os
    import torch
    from torch.utils.data import DataLoader
    from garbage_classifier.config import ModelConfig
    from garbage_classifier.models.attribute_net import HierarchicalClassifier
    from garbage_classifier.engine.supcon_trainer import SupConTrainer
    from garbage_classifier.data.classification_dataset import create_classification_dataset

    cfg = ModelConfig(device=args.device)
    weights_dir = Path(args.output_dir)
    weights_dir.mkdir(parents=True, exist_ok=True)
    weights_path = Path(cfg.attr_model_path) if cfg.attr_model_path else (weights_dir / "convnext_hierarchical_best.pth")

    # ---- 检测已有权重 ----
    if weights_path.exists() and not args.force:
        if args.skip_cls_if_exists:
            logger.info("已有权重 %s，--skip_cls_if_exists 已启用，跳过训练。", weights_path)
            return str(weights_path)

        # 非交互式环境（CI、自动化脚本、Web 服务调用）默认复用已有权重
        # 避免在 stdin 不可用时阻塞进程；如需重训请显式加 --force
        if not sys.stdin.isatty():
            logger.info(
                "非交互式环境，复用已有权重 %s（如需重训请加 --force）。",
                weights_path,
            )
            return str(weights_path)

        print()
        print(f"  ⚠ 发现已有训练权重: {weights_path}")
        print(f"    文件大小: {weights_path.stat().st_size / 1024 / 1024:.1f} MB")
        print()
        print("  [s] 跳过训练，使用已有权重")
        print("  [r] 重新训练（覆盖已有权重）")
        print("  [c] 继续训练（暂不支持，将重新训练）")
        print()

        while True:
            choice = input("  请选择 [s/r/c]: ").strip().lower()
            if choice == "s":
                logger.info("用户选择跳过分类器训练，使用已有权重: %s", weights_path)
                return str(weights_path)
            elif choice == "r":
                logger.info("用户选择重新训练，将覆盖已有权重: %s", weights_path)
                break
            elif choice == "c":
                logger.warning("继续训练暂不支持，将重新训练。")
                break
            else:
                print("  无效输入，请输入 s、r 或 c")
    elif weights_path.exists() and args.force:
        logger.info("--force 已启用，将覆盖已有权重: %s", weights_path)

    # 构建数据集（从自动发现的分类数据集列表）
    cls_specs = dataset_paths.get("classification_datasets", [])

    train_ds, val_ds = create_classification_dataset(
        dataset_specs=cls_specs,
        input_size=cfg.attr_input_size,
    )

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    # 构建模型
    device = torch.device(
        cfg.device if torch.cuda.is_available() and cfg.device != "cpu"
        else "cpu"
    )
    model = HierarchicalClassifier(
        num_categories=cfg.num_categories,
        category_sub_counts=cfg.get_fine_counts(),
        pretrained=cfg.pretrained,
        dropout=cfg.dropout,
        use_supcon=cfg.use_supcon,
        supcon_projection_dim=cfg.supcon_projection_dim,
    ).to(device)

    # 优化器 + 学习率调度 (差异化 lr: backbone 1e-5, heads 1e-4)
    # linear warmup 5 epoch → CosineWarmRestarts (T_0=20)
    optimizer, scheduler = SupConTrainer.create_optimizer_and_scheduler(
        model,
        lr=args.lr,
        warmup_epochs=args.warmup_epochs,
        epochs=args.epochs_cls,
    )

    # SupCon 训练器
    trainer = SupConTrainer(
        model,
        alpha=args.supcon_alpha,
        label_smoothing=args.label_smoothing,
    )

    # 训练循环
    best_val_acc = 0.0
    cls_weights: Optional[str] = None

    for epoch in range(1, args.epochs_cls + 1):
        # ---- Train ----
        model.train()
        train_loss = 0.0
        for batch_idx, (images, cat_labels, fine_labels) in enumerate(train_loader):
            images = images.to(device)
            cat_labels = cat_labels.to(device)
            fine_labels = fine_labels.to(device)

            loss, metrics = trainer.compute_loss(images, cat_labels, fine_labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += metrics["loss_total"]

        avg_train_loss = train_loss / len(train_loader)
        scheduler.step()

        # ---- Eval ----
        model.eval()
        val_metrics = {"category_accuracy": 0.0, "fine_accuracy": 0.0}
        with torch.no_grad():
            for images, cat_labels, fine_labels in val_loader:
                images = images.to(device)
                cat_labels = cat_labels.to(device)
                fine_labels = fine_labels.to(device)
                m = trainer.evaluate(images, cat_labels, fine_labels)
                for k in val_metrics:
                    val_metrics[k] += m[k]
        for k in val_metrics:
            val_metrics[k] /= len(val_loader)

        logger.info(
            "Epoch %3d/%d | Loss: %.4f | Cat Acc: %.3f | Fine Acc: %.3f",
            epoch, args.epochs_cls,
            avg_train_loss,
            val_metrics["category_accuracy"],
            val_metrics["fine_accuracy"],
        )

        # ---- Save best (原子写入) ----
        if val_metrics["fine_accuracy"] > best_val_acc:
            best_val_acc = val_metrics["fine_accuracy"]
            cls_weights = str(weights_dir / "convnext_hierarchical_best.pth")
            _atomic_save(model, cls_weights)
            logger.info("  → 保存最佳权重: %s (Fine Acc: %.4f)", cls_weights, best_val_acc)

    # 保存最后一轮 (原子写入)
    final_weights = str(weights_dir / "convnext_hierarchical_final.pth")
    _atomic_save(model, final_weights)
    logger.info("最终权重: %s", final_weights)

    # 兜底：epochs_cls=0 或全程未刷新最佳时，返回 final 权重
    if cls_weights is None:
        cls_weights = final_weights

    return cls_weights


# ============================================================
# 主入口
# ============================================================

def main():
    args = parse_args()

    logger.info("青净校园 训练管线")
    logger.info("  数据目录: %s", args.data_dir)
    logger.info("  权重输出: %s", args.output_dir)
    logger.info("  设备: %s", args.device)

    # ---- 发现本地数据集 ----
    dataset_paths = discover_datasets(args.data_dir)

    has_det = bool(dataset_paths.get("detection_datasets"))
    has_cls = bool(dataset_paths.get("classification_datasets"))

    if not has_det and not has_cls:
        logger.error("未找到任何训练数据集！")
        logger.error("检测数据集: datasets/detection/<名称>/annotations.json")
        logger.error("分类数据集: datasets/classification/<名称>/<类别文件夹>/")
        logger.error("或旧路径: datasets/taco/, datasets/trashnet/, datasets/kaggle*/")
        sys.exit(1)

    # ---- 检测器 ----
    if not args.skip_detection:
        det_weights = stage_train_detector(args, dataset_paths)
        logger.info("检测器权重: %s", det_weights)

    # ---- 分类器 ----
    if not args.skip_classification:
        cls_weights = stage_train_classifier(args, dataset_paths)
        logger.info("分类器权重: %s", cls_weights)

    logger.info("训练完成！")


if __name__ == "__main__":
    main()
