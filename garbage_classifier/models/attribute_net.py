"""
青净校园 — MobileNetV3 多任务属性识别网络

采用 MobileNetV3-Small 作为共享 Backbone，接入两个独立分类头：
  - Material Head：识别材质（纸/塑料/金属/玻璃/织物/厨余/有害品/其他）
  - Contamination Head：识别污染状态（干净/油污/有残渣/有害状态）

两个任务共享底层特征表示，实现参数高效的多任务学习。
模型不再直接输出四大类，而是输出可解释的中间属性，
由下游规则引擎完成最终映射。

参考：MobileNetV3 (Howard et al., 2019)
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from garbage_classifier.config import ModelConfig
from garbage_classifier.engine.label_mapping import MATERIAL_CN, CONTAMINATION_CN

logger = logging.getLogger(__name__)


# ============================================================
# 网络结构
# ============================================================

class AttributeNet(nn.Module):
    """
    MobileNetV3 多任务属性识别网络。

    架构:
        MobileNetV3-Small (backbone, 去除分类头)
          ├── MaterialHead (FC: 576 → 128 → num_material_classes)
          └── ContaminationHead (FC: 576 → 128 → num_contamination_classes)

    输入: (N, 3, 224, 224) 归一化 RGB 图像
    输出: (material_logits, contamination_logits)
    """

    def __init__(
        self,
        num_material_classes: int = 8,
        num_contamination_classes: int = 4,
        pretrained: bool = True,
        dropout: float = 0.3,
    ):
        """
        Args:
            num_material_classes: 材质类别数
            num_contamination_classes: 污染状态类别数
            pretrained: 是否加载 ImageNet 预训练权重
            dropout: 分类头 Dropout 比率
        """
        super().__init__()

        # ---- Backbone: MobileNetV3-Small ----
        backbone = torchvision.models.mobilenet_v3_small(
            weights=(
                torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
                if pretrained else None
            )
        )

        # 提取特征层（去除最后的 classifier）
        self.backbone = nn.Sequential(
            backbone.features,       # 输出 (N, 576, 7, 7)
            backbone.avgpool,        # 输出 (N, 576, 1, 1)
        )
        self._feature_dim = 576     # MobileNetV3-Small 最后一层通道数

        # ---- Material Head ----
        self.material_head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(self._feature_dim, 128),
            nn.Hardswish(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_material_classes),
        )

        # ---- Contamination Head ----
        self.contamination_head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(self._feature_dim, 128),
            nn.Hardswish(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_contamination_classes),
        )

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (N, 3, 224, 224) 图像张量

        Returns:
            (material_logits, contamination_logits)
              - material_logits: (N, num_material_classes)
              - contamination_logits: (N, num_contamination_classes)
        """
        features = self.backbone(x)                    # (N, 576, 1, 1)
        mat_logits = self.material_head(features)       # (N, num_material_classes)
        cont_logits = self.contamination_head(features) # (N, num_contamination_classes)
        return mat_logits, cont_logits

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """仅前向传播到特征层（供 SupCon / Grad-CAM 使用）"""
        return self.backbone(x)


# 延迟导入避免循环依赖
import torchvision


# ============================================================
# 推理封装
# ============================================================

class AttributeClassifier:
    """
    MobileNetV3 属性分类器推理封装。

    使用方式:
        classifier = AttributeClassifier(config)
        classifier.load_weights("path/to/weights.pth")
        material_id, mat_conf, cont_id, cont_conf = classifier.classify(roi_image)
        results = classifier.classify_batch(roi_images)
    """

    def __init__(self, config: ModelConfig):
        self.config = config
        self.device = torch.device(
            config.device if torch.cuda.is_available() and config.device != "cpu"
            else "cpu"
        )
        self._model: Optional[AttributeNet] = None
        self._onnx_session = None
        self._init_model()

    def _init_model(self) -> None:
        """初始化 PyTorch 或 ONNX 模型"""
        if self.config.use_onnx:
            self._init_onnx()
        else:
            self._model = AttributeNet(
                num_material_classes=self.config.num_material_classes,
                num_contamination_classes=self.config.num_contamination_classes,
                pretrained=(self.config.attr_model_path is None),
                dropout=0.3,
            ).to(self.device)
            self._model.eval()

            if self.config.attr_model_path:
                self.load_weights(self.config.attr_model_path)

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
        logger.info("加载 AttributeNet ONNX 模型: %s", self.config.onnx_attr_path)

    # ----------------------------------------------------------
    # 权重管理
    # ----------------------------------------------------------

    def load_weights(self, path: str) -> None:
        """加载训练好的权重"""
        if self._model is None:
            raise RuntimeError("模型未初始化（可能在 ONNX 模式下）")
        state = torch.load(path, map_location=self.device, weights_only=True)
        self._model.load_state_dict(state)
        logger.info("已加载 AttributeNet 权重: %s", path)

    def save_weights(self, path: str) -> None:
        """保存模型权重"""
        if self._model is None:
            raise RuntimeError("模型未初始化")
        torch.save(self._model.state_dict(), path)
        logger.info("已保存 AttributeNet 权重: %s", path)

    # ----------------------------------------------------------
    # 推理接口
    # ----------------------------------------------------------

    def classify(
        self,
        roi: np.ndarray,
        return_probs: bool = True,
    ) -> Tuple[int, float, int, float]:
        """
        对单个 ROI 图像进行属性分类。

        Args:
            roi: ROI 图像 (H, W, 3) RGB uint8
            return_probs: True 返回概率，False 返回 logits

        Returns:
            (material_id, material_conf, contamination_id, contamination_conf)
        """
        results = self.classify_batch([roi], return_probs=return_probs)
        return results[0]

    def classify_batch(
        self,
        rois: list[np.ndarray],
        return_probs: bool = True,
    ) -> list[Tuple[int, float, int, float]]:
        """
        批量属性分类。

        Args:
            rois: ROI 图像列表
            return_probs: 是否返回概率

        Returns:
            [(material_id, mat_conf, cont_id, cont_conf), ...]
        """
        if not rois:
            return []

        if self.config.use_onnx:
            return self._classify_batch_onnx(rois, return_probs)
        return self._classify_batch_pytorch(rois, return_probs)

    def _classify_batch_pytorch(
        self, rois: list[np.ndarray], return_probs: bool
    ) -> list:
        from garbage_classifier.utils.image_utils import preprocess_for_attribute_net

        # 预处理
        tensors = [
            preprocess_for_attribute_net(roi, self.config.attr_input_size)
            for roi in rois
        ]
        batch = np.concatenate(tensors, axis=0)
        batch_t = torch.from_numpy(batch).to(self.device)

        # 推理
        with torch.no_grad():
            mat_logits, cont_logits = self._model(batch_t)

        if return_probs:
            mat_probs = F.softmax(mat_logits, dim=-1)
            cont_probs = F.softmax(cont_logits, dim=-1)
        else:
            mat_probs = mat_logits
            cont_probs = cont_logits

        mat_vals, mat_ids = mat_probs.max(dim=-1)
        cont_vals, cont_ids = cont_probs.max(dim=-1)

        return [
            (
                int(mat_ids[i].item()),
                float(mat_vals[i].item()),
                int(cont_ids[i].item()),
                float(cont_vals[i].item()),
            )
            for i in range(len(rois))
        ]

    def _classify_batch_onnx(
        self, rois: list[np.ndarray], return_probs: bool
    ) -> list:
        from garbage_classifier.utils.image_utils import preprocess_for_attribute_net

        results = []
        for roi in rois:
            inp = preprocess_for_attribute_net(roi, self.config.attr_input_size)
            inp = inp.astype(np.float32)
            onnx_out = self._onnx_session.run(None, {"input": inp})
            mat_logits, cont_logits = onnx_out[0][0], onnx_out[1][0]

            if return_probs:
                mat_p = _softmax(mat_logits)
                cont_p = _softmax(cont_logits)
            else:
                mat_p, cont_p = mat_logits, cont_logits

            mat_id = int(np.argmax(mat_p))
            cont_id = int(np.argmax(cont_p))
            results.append((mat_id, float(mat_p[mat_id]), cont_id, float(cont_p[cont_id])))

        return results

    # ----------------------------------------------------------
    # ONNX 导出
    # ----------------------------------------------------------

    def export_onnx(self, output_path: str) -> None:
        """导出属性网络为 ONNX 格式"""
        if self._model is None:
            raise RuntimeError("模型未初始化")

        self._model.eval()
        dummy = torch.randn(1, 3, self.config.attr_input_size, self.config.attr_input_size)
        dummy = dummy.to(self.device)

        torch.onnx.export(
            self._model,
            dummy,
            output_path,
            input_names=["input"],
            output_names=["material_logits", "contamination_logits"],
            dynamic_axes={
                "input": {0: "batch"},
                "material_logits": {0: "batch"},
                "contamination_logits": {0: "batch"},
            },
            opset_version=14,
        )
        logger.info("已导出 AttributeNet ONNX: %s", output_path)

    # ----------------------------------------------------------
    # 模型信息
    # ----------------------------------------------------------

    @property
    def is_ready(self) -> bool:
        return self._model is not None or self._onnx_session is not None

    def count_parameters(self) -> int:
        """统计模型参数量"""
        if self._model is None:
            return 0
        return sum(p.numel() for p in self._model.parameters())

    def model_size_mb(self) -> float:
        """估算模型大小（MB）"""
        if self._model is None:
            return 0.0
        n = self.count_parameters()
        return n * 4 / (1024 * 1024)  # float32 ≈ 4 bytes


# ============================================================
# 辅助函数
# ============================================================

def _softmax(x: np.ndarray) -> np.ndarray:
    """稳定 softmax（numpy）"""
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)
