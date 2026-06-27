"""
青净校园 — YOLOv11 垃圾目标检测器

封装 Ultralytics YOLOv11，提供统一检测接口。
支持 PyTorch 和 ONNX Runtime 两种推理模式。

检测输出：垃圾目标的边界框 (x1, y1, x2, y2) 和置信度。
"""

from __future__ import annotations

import logging
from typing import List, Optional

import numpy as np

from garbage_classifier.config import ModelConfig
from garbage_classifier.utils.visualization import DetectionResult

logger = logging.getLogger(__name__)


class GarbageDetector:
    """
    基于 YOLOv11 的垃圾目标检测器。

    使用方式:
        detector = GarbageDetector(config)
        detections = detector.detect(image)  # image: np.ndarray (H,W,3) RGB

    ONNX 模式:
        config.use_onnx = True
        config.onnx_yolo_path = "yolo11n.onnx"
    """

    def __init__(self, config: ModelConfig):
        """
        Args:
            config: ModelConfig 实例
        """
        self.config = config
        self._model = None
        self._onnx_session = None
        self._input_name = None
        self._input_shape = None

        if config.use_onnx:
            self._init_onnx()
        else:
            self._init_pytorch()

    # ----------------------------------------------------------
    # 初始化
    # ----------------------------------------------------------

    def _init_pytorch(self) -> None:
        """加载 PyTorch 版 YOLOv11"""
        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError(
                "需要 ultralytics 库。请执行: pip install ultralytics"
            )

        model_path = self.config.yolo_model_path or self.config.yolo_model_name
        logger.info("加载 YOLOv11 模型: %s (PyTorch)", model_path)
        self._model = YOLO(model_path)
        # 预热
        dummy = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        self._model(dummy, verbose=False)

    def _init_onnx(self) -> None:
        """加载 ONNX Runtime 版 YOLOv11"""
        try:
            import onnxruntime as ort
        except ImportError:
            raise ImportError(
                "需要 onnxruntime 库。请执行: pip install onnxruntime"
            )

        if not self.config.onnx_yolo_path:
            raise ValueError("use_onnx=True 但 onnx_yolo_path 未设置")

        logger.info("加载 YOLOv11 模型: %s (ONNX)", self.config.onnx_yolo_path)
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if self.config.device.startswith("cuda")
            else ["CPUExecutionProvider"]
        )
        self._onnx_session = ort.InferenceSession(
            self.config.onnx_yolo_path, providers=providers
        )
        self._input_name = self._onnx_session.get_inputs()[0].name
        self._input_shape = self._onnx_session.get_inputs()[0].shape
        logger.info("ONNX 输入: name=%s shape=%s", self._input_name, self._input_shape)

    # ----------------------------------------------------------
    # 检测接口
    # ----------------------------------------------------------

    def detect(self, image: np.ndarray) -> List[DetectionResult]:
        """
        检测图像中的垃圾目标。

        Args:
            image: RGB 图像 (H, W, 3) uint8

        Returns:
            DetectionResult 列表，按置信度降序排列
        """
        if self.config.use_onnx:
            return self._detect_onnx(image)
        return self._detect_pytorch(image)

    def _detect_pytorch(self, image: np.ndarray) -> List[DetectionResult]:
        """PyTorch 推理"""
        results = self._model(
            image,
            conf=self.config.yolo_conf_threshold,
            iou=self.config.yolo_iou_threshold,
            max_det=self.config.yolo_max_det,
            verbose=False,
        )

        detections: List[DetectionResult] = []
        for result in results:
            if result.boxes is None:
                continue
            boxes = result.boxes.xyxy.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            clss = result.boxes.cls.cpu().numpy()

            for box, conf, cls in zip(boxes, confs, clss):
                x1, y1, x2, y2 = box.astype(int).tolist()
                detections.append(DetectionResult(
                    box=(x1, y1, x2, y2),
                    confidence=float(conf),
                    class_id=int(cls),
                ))

        # 按置信度降序
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

    def _detect_onnx(self, image: np.ndarray) -> List[DetectionResult]:
        """ONNX Runtime 推理"""
        from garbage_classifier.utils.image_utils import preprocess_for_yolo

        h, w = image.shape[:2]
        input_tensor = preprocess_for_yolo(image, self.config.yolo_input_size)
        input_tensor = input_tensor.astype(np.float32)

        outputs = self._onnx_session.run(None, {self._input_name: input_tensor})
        detections = self._parse_onnx_output(outputs[0], h, w)
        return detections

    def _parse_onnx_output(
        self,
        output: np.ndarray,
        orig_h: int,
        orig_w: int,
    ) -> List[DetectionResult]:
        """
        解析 YOLO ONNX 输出并映射到原始图像坐标。

        ONNX 输出格式: [batch, num_boxes, 6] 其中 6 = [x1, y1, x2, y2, conf, cls]
        坐标已归一化到 [0, 1]。
        """
        detections: List[DetectionResult] = []

        # Ultralytics ONNX 输出 shape: (1, N, 6) — xyxy 归一化
        if output.ndim == 3:
            output = output[0]  # 去 batch 维

        for det in output:
            x1, y1, x2, y2, conf, cls = det
            if conf < self.config.yolo_conf_threshold:
                continue

            # 归一化坐标 → 像素坐标
            detections.append(DetectionResult(
                box=(
                    int(x1 * orig_w),
                    int(y1 * orig_h),
                    int(x2 * orig_w),
                    int(y2 * orig_h),
                ),
                confidence=float(conf),
                class_id=int(cls),
            ))

        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections[:self.config.yolo_max_det]

    # ----------------------------------------------------------
    # 工具方法
    # ----------------------------------------------------------

    def export_onnx(self, output_path: str) -> None:
        """
        将 PyTorch 模型导出为 ONNX 格式。

        Args:
            output_path: 输出 .onnx 文件路径
        """
        if self._model is None:
            self._init_pytorch()

        logger.info("导出 ONNX 模型到: %s", output_path)
        self._model.export(format="onnx", imgsz=self.config.yolo_input_size)

    @property
    def is_ready(self) -> bool:
        """模型是否已加载就绪"""
        return self._model is not None or self._onnx_session is not None
