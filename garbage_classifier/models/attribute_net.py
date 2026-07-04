"""
青净校园 — ConvNeXt-Small 层级分类网络

采用 ConvNeXt-Small 作为共享 Backbone，实现层级分类:
  ┌─ Category Head: 四大类 (4分类)
  │
  └─ Sub Heads: 每个大类下独立子类头 (细类数量从 registry 动态加载，参见 mapping.json)
      级联推理: 先预测大类，再在受限范围内选子类

同时支持 SupCon 监督对比学习，作用于 backbone 特征之上。

参考: ConvNeXt (Liu et al., 2022)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from garbage_classifier.config import (
    ModelConfig,
    NUM_CATEGORIES,
    get_registry,
)

logger = logging.getLogger(__name__)


# ============================================================
# SupCon 损失
# ============================================================

class SupConLoss(nn.Module):
    """
    监督对比学习损失 (Supervised Contrastive Loss).

    使同类样本在特征空间中聚集，异类样本远离。
    作用于 18 子类标签。

    参考: Khosla et al., "Supervised Contrastive Learning", NeurIPS 2020
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(
        self, features: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            features: (N, D) 归一化特征向量
            labels: (N,) 子类标签

        Returns:
            scalar loss
        """
        device = features.device
        batch_size = features.shape[0]

        if batch_size < 2:
            return torch.tensor(0.0, device=device, requires_grad=True)

        # 特征归一化
        features = F.normalize(features, dim=1)

        # 相似度矩阵: (N, N)
        similarity = torch.matmul(features, features.T) / self.temperature

        # 标签掩码: mask[i][j] = 1 if label[i] == label[j] and i != j
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)
        # 排除自身
        logits_mask = torch.scatter(
            torch.ones_like(mask), 1,
            torch.arange(batch_size).view(-1, 1).to(device), 0,
        )
        mask = mask * logits_mask

        # 计算 InfoNCE
        exp_sim = torch.exp(similarity) * logits_mask
        log_prob = similarity - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-8)
        mean_log_prob_pos = (mask * log_prob).sum(dim=1) / (mask.sum(dim=1) + 1e-8)

        loss = -mean_log_prob_pos.mean()
        return loss


# ============================================================
# ConvNeXt 层级分类网络
# ============================================================

class HierarchicalClassifier(nn.Module):
    """
    ConvNeXt-Small 层级分类网络。

    架构:
        ConvNeXt-Small Backbone (去除原始分类头)
          ├── Category Head: FC → 4 (四大类)
          ├── Sub Heads: 4 个独立子类头，各 FC → 5 (子类)
          └── SupCon Projection: MLP → 128 (对比学习投影)

    级联推理:
        1. Backbone 提取特征
        2. Category Head 预测四大类
        3. 根据大类结果，选对应 Sub Head 预测子类
    """

    def __init__(
        self,
        num_categories: int = NUM_CATEGORIES,
        category_sub_counts: List[int] | None = None,
        pretrained: bool = True,
        dropout: float = 0.3,
        use_supcon: bool = True,
        supcon_projection_dim: int = 128,
    ):
        """
        Args:
            num_categories: 大类数 (默认 4)
            category_sub_counts: 每个大类下子类数，默认从 registry 读取
            pretrained: 是否加载 ImageNet 预训练权重
            dropout: 分类头 Dropout 比率
            use_supcon: 是否构建 SupCon 投影层
            supcon_projection_dim: SupCon 投影维度
        """
        super().__init__()
        self.num_categories = num_categories
        if category_sub_counts is not None:
            self.category_sub_counts = category_sub_counts
        else:
            r = get_registry()
            if r.is_loaded():
                self.category_sub_counts = r.get_category_counts()
            else:
                raise RuntimeError(
                    "无法确定类别数量。请先调用 get_registry() 或显式传入 category_sub_counts"
                )
        self.total_subcategories = sum(self.category_sub_counts)
        self.use_supcon = use_supcon

        # ---- Backbone: ConvNeXt-Small ----
        backbone = torchvision.models.convnext_small(
            weights=(
                torchvision.models.ConvNeXt_Small_Weights.IMAGENET1K_V1
                if pretrained else None
            )
        )

        # 提取 features 部分 (保留到 avgpool 之前)
        self.backbone_features = backbone.features   # 输出 (N, 768, 7, 7)
        self.backbone_avgpool = backbone.avgpool      # AdaptiveAvgPool2d(1) → (N, 768, 1, 1)

        # ConvNeXt-Small 特征维度
        self._feature_dim = 768

        # ---- Category Head (四大类) ----
        self.category_head = nn.Sequential(
            nn.Flatten(),
            nn.LayerNorm(self._feature_dim),
            nn.Dropout(dropout),
            nn.Linear(self._feature_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_categories),
        )

        # ---- Sub Heads (每个大类一个独立子类头) ----
        self.sub_heads = nn.ModuleList([
            nn.Sequential(
                nn.Flatten(),
                nn.LayerNorm(self._feature_dim),
                nn.Dropout(dropout),
                nn.Linear(self._feature_dim, 128),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(128, count),
            )
            for count in self.category_sub_counts
        ])

        # ---- SupCon 投影头 ----
        if use_supcon:
            self.supcon_projection = nn.Sequential(
                nn.Flatten(),
                nn.Linear(self._feature_dim, self._feature_dim),
                nn.BatchNorm1d(self._feature_dim),
                nn.ReLU(inplace=True),
                nn.Linear(self._feature_dim, supcon_projection_dim),
            )
        else:
            self.supcon_projection = None

        # ---- 缓存每个大类下的 fine_id 列表（local_id → global_id 的张量映射） ----
        # 避免在 predict() 每个 batch 都调 get_registry() + 列表推导
        from garbage_classifier.config import get_registry
        r = get_registry()
        if r.is_loaded():
            # 用 list 保存，避免 nn.Module 把它当参数注册
            self._cat_fine_ids_tables: list[torch.Tensor] = [
                torch.tensor(r.get_category_fine_ids(cat_idx), dtype=torch.long)
                for cat_idx in range(num_categories)
            ]
        else:
            # registry 未加载时退化为 local_id == global_id
            self._cat_fine_ids_tables = [
                torch.arange(count, dtype=torch.long)
                for count in self.category_sub_counts
            ]

        self._init_weights()

    def _init_weights(self) -> None:
        """初始化新增分类头的权重"""
        for m in [self.category_head, *self.sub_heads]:
            for layer in m:
                if isinstance(layer, nn.Linear):
                    nn.init.trunc_normal_(layer.weight, std=0.02)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)

        if self.supcon_projection is not None:
            for layer in self.supcon_projection:
                if isinstance(layer, nn.Linear):
                    nn.init.trunc_normal_(layer.weight, std=0.02)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """提取 backbone 特征（供 Grad-CAM / SupCon 使用）"""
        feats = self.backbone_features(x)        # (N, 768, H/32, W/32)
        feats = self.backbone_avgpool(feats)      # (N, 768, 1, 1)
        return feats

    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False,
    ) -> dict:
        """
        Args:
            x: (N, 3, H, W) 图像张量
            return_features: 是否返回中间特征

        Returns:
            dict with keys:
              - category_logits: (N, 4)
              - sub_logits: list of (N, count_i) tensors, one per category
              - supcon_features: (N, proj_dim) if use_supcon else None
              - backbone_features: (N, 768) if return_features else None
        """
        feats = self.forward_features(x)                  # (N, 768, 1, 1)

        # 分类
        cat_logits = self.category_head(feats)             # (N, 4)
        sub_logits = [head(feats) for head in self.sub_heads]  # list of (N, 5)

        # SupCon 投影
        supcon_feats = None
        if self.supcon_projection is not None:
            supcon_feats = self.supcon_projection(feats)   # (N, proj_dim)

        out = {
            "category_logits": cat_logits,
            "sub_logits": sub_logits,
            "supcon_features": supcon_feats,
        }

        if return_features:
            out["backbone_features"] = feats.flatten(1)

        return out

    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        级联推理: 先预测大类，再在大类约束下预测细类。

        Args:
            x: (N, 3, H, W) 图像张量

        Returns:
            (category_ids, fine_ids, confidences)
              - category_ids: (N,) 大类ID
              - fine_ids: (N,) 细类全局ID
              - confidences: (N,) 综合置信度
        """
        out = self.forward(x)
        cat_logits = out["category_logits"]                 # (N, 4)
        sub_logits_list = out["sub_logits"]                 # list of (N, count_i)

        # Step 1: 预测大类
        cat_probs = F.softmax(cat_logits, dim=-1)           # (N, 4)
        cat_confs, cat_ids = cat_probs.max(dim=-1)          # (N,)

        # Step 2: 级联 — 在大类约束下预测细类
        fine_ids_global = torch.zeros_like(cat_ids)
        fine_confs = torch.zeros_like(cat_confs)

        # 用缓存表，避免每个 batch 都调 get_registry + 列表推导
        for cat_idx in range(self.num_categories):
            mask = cat_ids == cat_idx
            if mask.sum() == 0:
                continue

            sub_logits = sub_logits_list[cat_idx][mask]     # (k, count_i)
            sub_probs = F.softmax(sub_logits, dim=-1)
            confs, local_ids = sub_probs.max(dim=-1)

            # 局部ID → 全局细类ID（向量化索引，支持非连续 fine_id）
            cat_fine_ids_table = self._cat_fine_ids_tables[cat_idx].to(local_ids.device)
            # 越界保护：local_id 超出表长则钳到 0
            local_ids = local_ids.clamp(0, cat_fine_ids_table.numel() - 1)
            global_ids = cat_fine_ids_table[local_ids]
            fine_ids_global[mask] = global_ids
            fine_confs[mask] = confs

        # 综合置信度: category_conf × fine_conf
        confidence = cat_confs * fine_confs

        return cat_ids, fine_ids_global, confidence


# ============================================================
# 推理封装
# ============================================================

class HierarchicalClassifierWrapper:
    """
    ConvNeXt 层级分类器推理封装。

    使用方式:
        classifier = HierarchicalClassifierWrapper(config)
        classifier.load_weights("path/to/weights.pth")
        cat_id, sub_id, conf = classifier.classify(roi_image)
    """

    def __init__(self, config: ModelConfig):
        self.config = config
        self.device = torch.device(
            config.device if torch.cuda.is_available() and config.device != "cpu"
            else "cpu"
        )
        self._model: Optional[HierarchicalClassifier] = None
        self._onnx_session = None
        self._init_model()

    def _init_model(self) -> None:
        """初始化 PyTorch 或 ONNX 模型"""
        if self.config.use_onnx:
            self._init_onnx()
        else:
            self._model = HierarchicalClassifier(
                num_categories=self.config.num_categories,
                category_sub_counts=self.config.get_fine_counts(),
                pretrained=self.config.pretrained,
                dropout=self.config.dropout,
                use_supcon=self.config.use_supcon,
                supcon_projection_dim=self.config.supcon_projection_dim,
            ).to(self.device)
            self._model.eval()

            if self.config.attr_model_path:
                weight_path = Path(self.config.attr_model_path)
                if weight_path.exists():
                    try:
                        self.load_weights(str(weight_path))
                    except Exception as e:
                        logger.warning(
                            "无法加载训练权重 %s: %s。将使用未训练的 ImageNet 预训练权重。",
                            weight_path, e,
                        )
                else:
                    logger.info(
                        "未找到训练权重 %s，使用 ImageNet 预训练权重。"
                        "运行 train.py 进行垃圾分类微调。",
                        weight_path,
                    )

    def _init_onnx(self) -> None:
        """加载 ONNX Runtime 模型"""
        try:
            import onnxruntime as ort
        except ImportError:
            raise ImportError("需要 onnxruntime 库。pip install onnxruntime")

        if not self.config.onnx_attr_path:
            raise ValueError("use_onnx=True 但 onnx_attr_path 未设置")

        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if self.config.device.startswith("cuda")
            else ["CPUExecutionProvider"]
        )
        self._onnx_session = ort.InferenceSession(
            self.config.onnx_attr_path, providers=providers
        )
        logger.info("加载 HierarchicalClassifier ONNX: %s", self.config.onnx_attr_path)

    # ----------------------------------------------------------
    # 权重管理
    # ----------------------------------------------------------

    def load_weights(self, path: str) -> None:
        """加载训练好的权重"""
        if self._model is None:
            raise RuntimeError("模型未初始化（可能在 ONNX 模式下）")
        state = torch.load(path, map_location=self.device, weights_only=True)
        self._model.load_state_dict(state)
        logger.info("已加载 HierarchicalClassifier 权重: %s", path)

    def save_weights(self, path: str) -> None:
        """保存模型权重"""
        if self._model is None:
            raise RuntimeError("模型未初始化")
        torch.save(self._model.state_dict(), path)
        logger.info("已保存 HierarchicalClassifier 权重: %s", path)

    # ----------------------------------------------------------
    # 推理接口
    # ----------------------------------------------------------

    def classify(
        self,
        roi: np.ndarray,
    ) -> Tuple[int, int, float]:
        """
        对单个 ROI 进行层级分类。

        Args:
            roi: ROI 图像 (H, W, 3) RGB uint8

        Returns:
            (category_id, subcategory_id, confidence)
        """
        results = self.classify_batch([roi])
        return results[0]

    def classify_batch(
        self,
        rois: list[np.ndarray],
    ) -> list[Tuple[int, int, float]]:
        """
        批量层级分类。

        Args:
            rois: ROI 图像列表

        Returns:
            [(category_id, subcategory_id, confidence), ...]
        """
        if not rois:
            return []

        if self.config.use_onnx:
            return self._classify_batch_onnx(rois)
        return self._classify_batch_pytorch(rois)

    def _classify_batch_pytorch(
        self, rois: list[np.ndarray]
    ) -> list[Tuple[int, int, float]]:
        from garbage_classifier.utils.image_utils import preprocess_for_attr_net

        tensors = [
            preprocess_for_attr_net(roi, self.config.attr_input_size)
            for roi in rois
        ]
        batch = np.concatenate(tensors, axis=0)
        batch_t = torch.from_numpy(batch).to(self.device)

        with torch.no_grad():
            cat_ids, sub_ids, confs = self._model.predict(batch_t)

        return [
            (int(cat_ids[i]), int(sub_ids[i]), float(confs[i]))
            for i in range(len(rois))
        ]

    def _classify_batch_onnx(
        self, rois: list[np.ndarray]
    ) -> list[Tuple[int, int, float]]:
        from garbage_classifier.utils.image_utils import preprocess_for_attr_net

        results = []
        for roi in rois:
            inp = preprocess_for_attr_net(roi, self.config.attr_input_size)
            inp = inp.astype(np.float32)
            onnx_out = self._onnx_session.run(None, {"input": inp})

            # ONNX 输出: category_logits, sub_logits_0..3
            cat_logits = onnx_out[0][0]
            cat_id = int(np.argmax(cat_logits))
            cat_conf = float(_softmax(cat_logits)[cat_id])

            sub_logits = onnx_out[1 + cat_id][0]
            local_id = int(np.argmax(sub_logits))
            sub_conf = float(_softmax(sub_logits)[local_id])

            # 局部ID → 全局细类ID（支持非连续 fine_id）
            r = get_registry()
            if r.is_loaded():
                sub_id_global = r.local_to_global(cat_id, local_id)
            else:
                sub_id_global = local_id

            results.append((cat_id, sub_id_global, cat_conf * sub_conf))

        return results

    # ----------------------------------------------------------
    # ONNX 导出
    # ----------------------------------------------------------

    def export_onnx(self, output_path: str) -> None:
        """导出分类网络为 ONNX 格式"""
        if self._model is None:
            raise RuntimeError("模型未初始化")

        self._model.eval()
        dummy = torch.randn(
            1, 3, self.config.attr_input_size, self.config.attr_input_size
        ).to(self.device)

        # 定义输出名
        output_names = ["category_logits"] + [
            f"sub_logits_{i}" for i in range(self.config.num_categories)
        ]

        # 需要包装 forward 以返回 ONNX 兼容的输出
        class ONNXWrapper(nn.Module):
            def __init__(self, model):
                super().__init__()
                self.model = model

            def forward(self, x):
                out = self.model(x)
                return (out["category_logits"], *out["sub_logits"])

        wrapper = ONNXWrapper(self._model)

        torch.onnx.export(
            wrapper,
            dummy,
            output_path,
            input_names=["input"],
            output_names=output_names,
            dynamic_axes={
                "input": {0: "batch"},
                **{name: {0: "batch"} for name in output_names},
            },
            opset_version=14,
        )
        logger.info("已导出 HierarchicalClassifier ONNX: %s", output_path)

    # ----------------------------------------------------------
    # 模型信息
    # ----------------------------------------------------------

    @property
    def is_ready(self) -> bool:
        return self._model is not None or self._onnx_session is not None

    @property
    def model(self) -> Optional[HierarchicalClassifier]:
        """获取底层 PyTorch 模型（仅供训练/Grad-CAM使用）"""
        return self._model

    def count_parameters(self) -> int:
        """统计模型参数量"""
        if self._model is None:
            return 0
        return sum(p.numel() for p in self._model.parameters())

    def model_size_mb(self) -> float:
        """估算模型大小（MB）"""
        n = self.count_parameters()
        return n * 4 / (1024 * 1024)


# ============================================================
# 辅助
# ============================================================

def _softmax(x: np.ndarray) -> np.ndarray:
    """稳定 softmax (numpy)"""
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)
