"""
青净校园 — SupCon 监督对比学习训练模块

与 HierarchicalClassifier 配合使用，在训练时增强特征表示能力。
SupCon 作用于细类标签，使同类样本在特征空间中聚集，异类远离。
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from garbage_classifier.models.attribute_net import HierarchicalClassifier, SupConLoss

logger = logging.getLogger(__name__)


class SupConTrainer:
    """
    SupCon + 分类联合训练器。

    总损失 = CE_category + CE_sub + α × SupCon

    其中:
      - CE_category: 四大类交叉熵
      - CE_sub: 子类交叉熵（4个独立子类头求和）
      - SupCon: 监督对比损失，作用在 supcon_projection 输出上

    使用方式:
        trainer = SupConTrainer(model, alpha=0.1)
        loss, metrics = trainer.compute_loss(batch, category_labels, sub_labels)
    """

    def __init__(
        self,
        model: HierarchicalClassifier,
        alpha: float = 0.1,
        temperature: float = 0.07,
        label_smoothing: float = 0.0,
    ):
        """
        Args:
            model: HierarchicalClassifier 实例
            alpha: SupCon 损失权重（0 则只用交叉熵）
            temperature: SupCon 温度参数
            label_smoothing: CrossEntropy label smoothing (0.0 = 无)
        """
        self.model = model
        self.alpha = alpha
        self.supcon_loss_fn = SupConLoss(temperature=temperature)
        self.ce_loss = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

        # 预计算每个大类的 global_id → local_id 映射表（一次性，避免每个 batch 重复）
        # 与 model._cat_fine_ids_tables 互为逆映射
        from garbage_classifier.config import get_registry
        r = get_registry()
        self._global_to_local_tables: list[torch.Tensor] = []
        if r.is_loaded():
            for cat_idx in range(self.model.num_categories):
                fine_ids = r.get_category_fine_ids(cat_idx)   # 排序后的全局ID列表
                # 对每个 fine_id x，找它在 fine_ids 中的下标作为 local_id
                # 由于 fine_id 可能不连续，构建一个查表：fine_id → local_id
                if fine_ids:
                    max_id = max(fine_ids)
                    table = torch.zeros(max_id + 1, dtype=torch.long)
                    for local_id, global_id in enumerate(fine_ids):
                        table[global_id] = local_id
                    self._global_to_local_tables.append(table)
                else:
                    self._global_to_local_tables.append(torch.zeros(0, dtype=torch.long))
        else:
            # registry 未加载时退化为 local_id == global_id（假设 fine_id 连续从 0）
            self._global_to_local_tables = [
                torch.arange(count, dtype=torch.long)
                for count in self.model.category_sub_counts
            ]

    def compute_loss(
        self,
        images: torch.Tensor,
        category_labels: torch.Tensor,
        sub_labels: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        """
        计算联合损失。

        Args:
            images: (N, 3, H, W) 输入图像
            category_labels: (N,) 大类标签 (0-3)
            sub_labels: (N,) 子类标签 — 全局 fine_id（范围由 registry/mapping.json 决定），
                        由 Dataset 直接返回。
                        compute_loss 内部会按 category 减去 offset 转为 local ID。

        Returns:
            (total_loss, metrics_dict)
        """
        out = self.model(images)

        # ---- 分类损失 ----
        # 大类 CE
        ce_cat = self.ce_loss(out["category_logits"], category_labels)

        # 子类 CE（每个大类独立计算）
        ce_sub_total = torch.tensor(0.0, device=images.device)
        num_cats = out["category_logits"].shape[1]

        for cat_idx in range(num_cats):
            mask = category_labels == cat_idx
            if mask.sum() == 0:
                continue

            sub_logits = out["sub_logits"][cat_idx][mask]       # (k, count_i)
            sub_labels_masked = sub_labels[mask]

            # 全局 fine_id → 局部 local_id（向量化查表）
            table = self._global_to_local_tables[cat_idx]
            if table.numel() == 0:
                continue
            table = table.to(sub_labels_masked.device)
            # 越界保护：fine_id 超过表长度的样本钳到 0 后参与计算
            # （这里不剔除，因为 mask 已经按 cat_id 过滤，正常情况下不会越界）
            safe_ids = sub_labels_masked.clamp(0, table.numel() - 1)
            local_labels = table[safe_ids]

            if local_labels.min() < 0 or local_labels.max() >= sub_logits.shape[1]:
                continue  # 跳过不在当前类别范围的样本

            ce_sub_total = ce_sub_total + self.ce_loss(sub_logits, local_labels)

        # ---- SupCon 损失 ----
        supcon_loss = torch.tensor(0.0, device=images.device)
        if self.alpha > 0 and out.get("supcon_features") is not None:
            supcon_loss = self.supcon_loss_fn(out["supcon_features"], sub_labels)

        # ---- 总损失 ----
        total_loss = ce_cat + ce_sub_total + self.alpha * supcon_loss

        metrics = {
            "loss_total": total_loss.item(),
            "loss_ce_cat": ce_cat.item(),
            "loss_ce_sub": ce_sub_total.item(),
            "loss_supcon": supcon_loss.item(),
        }

        return total_loss, metrics

    @torch.no_grad()
    def evaluate(
        self,
        images: torch.Tensor,
        category_labels: torch.Tensor,
        fine_labels: torch.Tensor,
    ) -> dict:
        """
        评估：计算准确率。fine_labels 为 global fine_id，与 model.predict() 输出一致。

        注意：本方法不修改 model 的 train/eval 模式，调用方负责切换。
        （之前版本会强制切回 train()，破坏外层 eval 上下文，已修复）
        """
        cat_ids, fine_ids, _ = self.model.predict(images)

        cat_acc = (cat_ids == category_labels).float().mean().item()
        fine_acc = (fine_ids == fine_labels).float().mean().item()

        return {
            "category_accuracy": cat_acc,
            "fine_accuracy": fine_acc,
        }

    @staticmethod
    def create_optimizer_and_scheduler(
        model: nn.Module,
        lr: float = 1e-4,
        backbone_lr_ratio: float = 0.1,
        epochs: int = 80,
        warmup_epochs: int = 5,
        restart_interval: int = 20,
        weight_decay: float = 1e-4,
    ) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
        """
        创建带差异化学习率和 warm restart 的优化器和调度器。

        - Backbone 用 backbone_lr_ratio × lr（微调预训练权重）
        - 分类头 / SupCon 头用 lr（随机初始化，需要快速学习）
        - Linear warmup → CosineAnnealingWarmRestarts（每 restart_interval epoch 重置 lr）

        Args:
            model: HierarchicalClassifier 实例
            lr: 分类头基础学习率
            backbone_lr_ratio: backbone 学习率 = lr × ratio (默认 0.1)
            epochs: 总训练轮数
            warmup_epochs: warmup 轮数
            restart_interval: lr 重启间隔 (T_0)
            weight_decay: AdamW weight decay

        Returns:
            (optimizer, scheduler) — scheduler.step() 应每个 epoch 调用一次
        """
        # 分离 backbone 和 head 参数
        backbone_params = []
        head_params = []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith("backbone_"):
                backbone_params.append(param)
            else:
                head_params.append(param)

        optimizer = torch.optim.AdamW([
            {"params": head_params, "lr": lr},
            {"params": backbone_params, "lr": lr * backbone_lr_ratio},
        ], weight_decay=weight_decay)

        # Linear warmup (first N epochs) → CosineWarmRestarts
        if warmup_epochs > 0:
            warmup = torch.optim.lr_scheduler.LambdaLR(
                optimizer,
                lr_lambda=lambda e: (e + 1) / warmup_epochs,
            )
            restarts = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer,
                T_0=restart_interval,
                T_mult=1,
            )
            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer,
                schedulers=[warmup, restarts],
                milestones=[warmup_epochs],
            )
        else:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer,
                T_0=restart_interval,
                T_mult=1,
            )

        logger.info(
            "优化器: AdamW (head_lr=%.1e, backbone_lr=%.1e, weight_decay=%.1e)",
            lr, lr * backbone_lr_ratio, weight_decay,
        )
        logger.info(
            "调度器: WarmRestarts (T_0=%d, warmup=%d epochs)",
            restart_interval, warmup_epochs,
        )

        return optimizer, scheduler
