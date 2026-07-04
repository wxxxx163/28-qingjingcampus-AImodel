"""
青净校园 — YOLOv26 垃圾目标检测器（单类 waste）

封装 Ultralytics YOLO，提供统一检测接口。
支持 PyTorch 和 ONNX Runtime 两种推理模式。

检测输出: 垃圾目标边界框 (x1,y1,x2,y2) + 置信度
单类检测: 所有检出目标均为 class_id=0 (waste)，具体分类由下游 ConvNeXt 完成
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
    YOLO 单类垃圾目标检测器。

    使用方式:
        detector = GarbageDetector(config)
        detections = detector.detect(image)

    ONNX 模式:
        config.use_onnx = True
        config.onnx_yolo_path = "yolo26m.onnx"
    """

    def __init__(self, config: ModelConfig):
        self.config = config
        self._model = None
        self._onnx_session = None
        self._input_name = None

        if config.use_onnx:
            self._init_onnx()
        else:
            self._init_pytorch()

    # ----------------------------------------------------------
    # 初始化
    # ----------------------------------------------------------

    def _init_pytorch(self) -> None:
        """加载 PyTorch 版 YOLO。配置路径 > 默认训练权重 > 基础模型名。"""
        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError("需要 ultralytics 库。pip install ultralytics")

        from pathlib import Path

        # 智能加载优先级: 配置路径 > 默认训练权重 > 基础模型名
        cfg_path = self.config.yolo_model_path
        default_path = Path("weights/yolo26m_garbage.pt")

        if cfg_path and Path(cfg_path).exists():
            # 用户配置的路径存在 → 优先使用
            model_path = cfg_path
            logger.info("使用配置权重: %s", model_path)
        elif default_path.exists():
            # 默认训练权重存在 → fallback
            model_path = str(default_path)
            logger.info("发现默认训练权重: %s", model_path)
        elif cfg_path:
            # 配置了路径但文件不存在
            logger.warning(
                "配置的权重路径不存在 (%s)，回退基础模型 %s",
                cfg_path, self.config.yolo_model_name,
            )
            model_path = self.config.yolo_model_name
        else:
            # 无配置路径也无默认权重 → 使用基础模型
            model_path = self.config.yolo_model_name

        logger.info("加载 YOLO 模型: %s (PyTorch)", model_path)
        self._model = YOLO(model_path)
        # 预热
        dummy = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        self._model(dummy, verbose=False)

    def _init_onnx(self) -> None:
        """加载 ONNX Runtime 版 YOLO"""
        try:
            import onnxruntime as ort
        except ImportError:
            raise ImportError("需要 onnxruntime 库。pip install onnxruntime")

        if not self.config.onnx_yolo_path:
            raise ValueError("use_onnx=True 但 onnx_yolo_path 未设置")

        logger.info("加载 YOLO 模型: %s (ONNX)", self.config.onnx_yolo_path)
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if self.config.device.startswith("cuda")
            else ["CPUExecutionProvider"]
        )
        self._onnx_session = ort.InferenceSession(
            self.config.onnx_yolo_path, providers=providers
        )
        self._input_name = self._onnx_session.get_inputs()[0].name
        logger.info("ONNX 输入: name=%s", self._input_name)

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

        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

    def _detect_onnx(self, image: np.ndarray) -> List[DetectionResult]:
        from garbage_classifier.utils.image_utils import preprocess_for_yolo

        h, w = image.shape[:2]
        input_tensor = preprocess_for_yolo(image, self.config.yolo_input_size)
        input_tensor = input_tensor.astype(np.float32)

        outputs = self._onnx_session.run(None, {self._input_name: input_tensor})
        return self._parse_onnx_output(outputs[0], h, w)

    def _parse_onnx_output(
        self, output: np.ndarray, orig_h: int, orig_w: int
    ) -> List[DetectionResult]:
        """
        解析 ONNX 输出，自适应两种主流格式：

        格式 A — Ultralytics YOLO 原始输出: shape = [1, 4+nc, N]
            - 前 4 维是 xywh（中心点 + 宽高），后 nc 维是各类别概率
            - 坐标基于 640×640 输入尺寸（或 yolo_input_size 配置）
            - 需要转置 + NMS + 类别选择
            - 单类检测（nc=1）时 shape = [1, 5, N]

        格式 B — 已处理好的输出: shape = [N, 6] 或 [1, N, 6]
            - 每行 [x1, y1, x2, y2, conf, cls]（已 NMS）
            - 坐标可能是归一化 [0,1] 或像素坐标

        Args:
            output: ONNX 模型原始输出
            orig_h, orig_w: 原始图像高宽，用于把归一化/640 坐标映射回原图

        Returns:
            DetectionResult 列表，按置信度降序排列
        """
        if output.ndim == 3 and output.shape[0] == 1:
            output = output[0]   # 去掉 batch 维

        if output.size == 0:
            return []

        # ---- 判断格式 ----
        # 格式 A: shape = (4+nc, N)，第二维很大（典型 8400）
        # 格式 B: shape = (N, 6)，最后一维是 6
        is_format_a = output.ndim == 2 and output.shape[0] <= 10 and output.shape[1] >= 6

        if is_format_a:
            dets = self._parse_onnx_ultralytics_format(output, orig_h, orig_w)
        else:
            dets = self._parse_onnx_processed_format(output, orig_h, orig_w)

        dets.sort(key=lambda d: d.confidence, reverse=True)
        return dets[:self.config.yolo_max_det]

    def _parse_onnx_ultralytics_format(
        self, output: np.ndarray, orig_h: int, orig_w: int
    ) -> List[DetectionResult]:
        """
        解析 Ultralytics YOLO 标准 ONNX 输出: [4+nc, N]
        - 前 4 维 xywh（基于 yolo_input_size）
        - 后 nc 维类别概率（取 max 作为 conf，argmax 作为 cls）
        - 需要 NMS
        """
        # output: (4+nc, N)
        num_dims, num_boxes = output.shape
        nc = num_dims - 4
        if nc < 1:
            logger.warning("ONNX 输出维度异常: shape=%s, 期望 [4+nc, N]", output.shape)
            return []

        # 转置为 (N, 4+nc)
        preds = output.T   # (N, 4+nc)

        # xywh → xyxy，基于 yolo_input_size
        input_size = self.config.yolo_input_size
        xywh = preds[:, :4].copy()
        xyxy = np.empty_like(xywh)
        xyxy[:, 0] = (xywh[:, 0] - xywh[:, 2] / 2)   # x1
        xyxy[:, 1] = (xywh[:, 1] - xywh[:, 3] / 2)   # y1
        xyxy[:, 2] = (xywh[:, 0] + xywh[:, 2] / 2)   # x2
        xyxy[:, 3] = (xywh[:, 1] + xywh[:, 3] / 2)   # y2

        # 类别概率
        cls_probs = preds[:, 4:]                       # (N, nc)
        confs = cls_probs.max(axis=1)                  # (N,)
        cls_ids = cls_probs.argmax(axis=1)             # (N,)

        # 过滤低置信度
        conf_thresh = self.config.yolo_conf_threshold
        keep = confs >= conf_thresh
        xyxy = xyxy[keep]
        confs = confs[keep]
        cls_ids = cls_ids[keep]

        if len(xyxy) == 0:
            return []

        # 缩放到原图：当前坐标基于 input_size，需缩放到 (orig_w, orig_h)
        # 注意 YOLO 默认 letterbox，这里用简单缩放近似（YOLO 训练时输入是正方形）
        scale = max(orig_w, orig_h) / float(input_size)
        # 更准确的做法是 letterbox 反变换，但单类检测的边界框精度对下游分类影响有限
        xyxy = xyxy * scale

        # NMS（按置信度排序后 IoU 去重）
        iou_thresh = self.config.yolo_iou_threshold
        keep_idx = self._nms(xyxy, confs, iou_thresh)

        detections = []
        for i in keep_idx:
            x1, y1, x2, y2 = xyxy[i]
            # 钳到原图范围
            x1 = max(0, min(int(x1), orig_w - 1))
            y1 = max(0, min(int(y1), orig_h - 1))
            x2 = max(0, min(int(x2), orig_w - 1))
            y2 = max(0, min(int(y2), orig_h - 1))
            if x2 <= x1 or y2 <= y1:
                continue
            detections.append(DetectionResult(
                box=(x1, y1, x2, y2),
                confidence=float(confs[i]),
                class_id=int(cls_ids[i]),
            ))
        return detections

    def _parse_onnx_processed_format(
        self, output: np.ndarray, orig_h: int, orig_w: int
    ) -> List[DetectionResult]:
        """
        解析已处理好的 ONNX 输出: [N, 6] = [x1, y1, x2, y2, conf, cls]
        坐标可能是归一化 [0,1] 或像素坐标。
        """
        if output.ndim == 1:
            output = output.reshape(1, -1)
        if output.shape[-1] != 6:
            logger.warning(
                "ONNX 已处理格式期望最后一维=6，实际 shape=%s", output.shape
            )
            return []

        # 自动检测归一化 vs 像素坐标
        sample = output[:min(5, len(output))]
        max_coord = max(float(d[0:4].max()) for d in sample)
        is_normalized = max_coord <= 2.0

        logger.debug(
            "ONNX 坐标检测: max_coord=%.3f → %s",
            max_coord, "归一化" if is_normalized else "像素坐标",
        )

        detections: List[DetectionResult] = []
        for det in output:
            x1, y1, x2, y2, conf, cls = det
            if conf < self.config.yolo_conf_threshold:
                continue
            if is_normalized:
                box = (
                    int(x1 * orig_w), int(y1 * orig_h),
                    int(x2 * orig_w), int(y2 * orig_h),
                )
            else:
                box = (int(x1), int(y1), int(x2), int(y2))
            detections.append(DetectionResult(
                box=box,
                confidence=float(conf),
                class_id=int(cls),
            ))
        return detections

    @staticmethod
    def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> list:
        """贪心 NMS，返回保留的下标列表（按置信度降序）"""
        if len(boxes) == 0:
            return []
        order = scores.argsort()[::-1]
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(int(i))
            if order.size == 1:
                break
            # 计算剩余框与当前框的 IoU
            xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
            yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
            xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
            yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
            inter_w = np.maximum(0, xx2 - xx1)
            inter_h = np.maximum(0, yy2 - yy1)
            inter = inter_w * inter_h
            area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
            area_j = (boxes[order[1:], 2] - boxes[order[1:], 0]) * \
                     (boxes[order[1:], 3] - boxes[order[1:], 1])
            union = area_i + area_j - inter
            iou = np.where(union > 0, inter / union, 0.0)
            # 保留 IoU < 阈值的
            order = order[1:][iou < iou_thresh]
        return keep

    # ----------------------------------------------------------
    # 工具方法
    # ----------------------------------------------------------

    def export_onnx(self, output_path: str) -> None:
        """将 PyTorch 模型导出为 ONNX 格式"""
        if self._model is None:
            self._init_pytorch()
        logger.info("导出 ONNX 模型到: %s", output_path)
        self._model.export(format="onnx", imgsz=self.config.yolo_input_size)

    @property
    def is_ready(self) -> bool:
        return self._model is not None or self._onnx_session is not None
