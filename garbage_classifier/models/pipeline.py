"""
青净校园 — 端到端垃圾智能分类推理管线

串联 YOLO 检测 → ConvNeXt 层级分类 → 规则引擎 三级流水线。

管线流程:
    输入图像
      │
      ▼
    [YOLO] 定位垃圾目标 → N 个边界框
      │
      ▼
    [ROI 裁剪] 每个边界框 → 独立 ROI
      │
      ▼
    [ConvNeXt] 层级分类 → (四大类, 子类) × N
      │
      ▼
    [规则引擎] 子类 → 投放建议 × N
      │
      ▼
    [输出] List[ClassificationResult]
"""

from __future__ import annotations

import logging
import time
from typing import List, Optional

import numpy as np

from garbage_classifier.config import ModelConfig
from garbage_classifier.models.detection import GarbageDetector
from garbage_classifier.models.attribute_net import HierarchicalClassifierWrapper
from garbage_classifier.engine.rule_engine import RuleEngine
from garbage_classifier.engine.label_mapping import (
    get_fine_category_display_name,
    CATEGORY_CN,
)
from garbage_classifier.utils.image_utils import crop_roi
from garbage_classifier.utils.visualization import (
    DetectionResult,
    ClassificationResult,
    draw_results_pil,
    create_summary_text,
)

logger = logging.getLogger(__name__)


class GarbageClassificationPipeline:
    """
    端到端垃圾智能分类推理管线。

    使用方式:
        pipeline = GarbageClassificationPipeline(config)
        results = pipeline(image)                # np.ndarray (H,W,3) RGB
        annotated = pipeline.visualize(image, results)
        print(pipeline.summarize(results))
    """

    def __init__(self, config: Optional[ModelConfig] = None):
        self.config = config or ModelConfig()
        self._detector: Optional[GarbageDetector] = None
        self._classifier: Optional[HierarchicalClassifierWrapper] = None
        self._rule_engine: Optional[RuleEngine] = None
        self._initialized = False

    # ----------------------------------------------------------
    # 延迟初始化
    # ----------------------------------------------------------

    def _ensure_initialized(self) -> None:
        if self._initialized:
            return

        logger.info("初始化垃圾分类管线...")
        t0 = time.perf_counter()

        self._detector = GarbageDetector(self.config)
        self._classifier = HierarchicalClassifierWrapper(self.config)
        self._rule_engine = RuleEngine()

        self._initialized = True
        elapsed = time.perf_counter() - t0
        logger.info("管线初始化完成 (%.2fs)", elapsed)

    @property
    def detector(self) -> GarbageDetector:
        self._ensure_initialized()
        return self._detector

    @property
    def classifier(self) -> HierarchicalClassifierWrapper:
        self._ensure_initialized()
        return self._classifier

    @property
    def rule_engine(self) -> RuleEngine:
        self._ensure_initialized()
        return self._rule_engine

    # ----------------------------------------------------------
    # 主推理接口
    # ----------------------------------------------------------

    def __call__(self, image: np.ndarray) -> List[ClassificationResult]:
        return self.classify(image)

    def classify(self, image: np.ndarray) -> List[ClassificationResult]:
        """
        完整分类管线。

        Args:
            image: RGB 图像 (H, W, 3) uint8

        Returns:
            ClassificationResult 列表
        """
        self._ensure_initialized()

        h, w = image.shape[:2]
        if h < 10 or w < 10:
            logger.warning("图像尺寸过小: %dx%d", h, w)
            return []

        # ---- Stage 1: 目标检测 ----
        t1 = time.perf_counter()
        detections = self._detector.detect(image)
        t_det = time.perf_counter() - t1
        logger.debug("检测耗时: %.3fs, 检出 %d 个目标", t_det, len(detections))

        if not detections:
            logger.debug("未检测到垃圾目标")
            return []

        # ---- Stage 2: ROI 裁剪 + 层级分类 ----
        t2 = time.perf_counter()
        rois = [crop_roi(image, d.box, margin=0.05) for d in detections]
        attr_results = self._classifier.classify_batch(rois)
        t_attr = time.perf_counter() - t2
        logger.debug("层级分类耗时: %.3fs (%d ROI)", t_attr, len(rois))

        # ---- Stage 3: 规则引擎 ----
        t3 = time.perf_counter()
        results: List[ClassificationResult] = []

        for det, (cat_id, fine_id, conf) in zip(detections, attr_results):
            _, advice = self._rule_engine.classify(fine_id)

            results.append(ClassificationResult(
                box=det.box,
                detection_conf=det.confidence,
                category_id=cat_id,
                category_name=CATEGORY_CN.get(cat_id, "未知"),
                subcategory_id=fine_id,
                subcategory_name=get_fine_category_display_name(fine_id),
                confidence=conf,
                disposal_advice=advice,
            ))

        t_rule = time.perf_counter() - t3

        total = time.perf_counter() - t1
        logger.info(
            "管线推理完成: 总=%.3fs (检测=%.3fs 分类=%.3fs 规则=%.3fs) %d件",
            total, t_det, t_attr, t_rule, len(results),
        )

        return results

    # ----------------------------------------------------------
    # 便捷方法
    # ----------------------------------------------------------

    def detect_only(self, image: np.ndarray) -> List[DetectionResult]:
        """仅执行检测阶段"""
        self._ensure_initialized()
        return self._detector.detect(image)

    def classify_roi(self, roi: np.ndarray) -> tuple:
        """对单个 ROI 执行层级分类 + 规则映射"""
        self._ensure_initialized()
        cat_id, sub_id, conf = self._classifier.classify(roi)
        _, advice = self._rule_engine.classify(sub_id)
        return cat_id, sub_id, conf, advice

    def visualize(
        self,
        image: np.ndarray,
        results: Optional[List[ClassificationResult]] = None,
        best_index: Optional[int] = None,
        **kwargs,
    ) -> np.ndarray:
        """可视化分类结果。返回 BGR 图像"""
        if results is None:
            results = self.classify(image)

        # 直接传 RGB 给 draw_results_pil（PIL 原生用 RGB），跳过冗余的 BGR↔RGB 往返转换
        return draw_results_pil(image, results, best_index=best_index, **kwargs)

    def summarize(self, results: List[ClassificationResult]) -> str:
        """生成分类摘要文本"""
        return create_summary_text(results)

    # ----------------------------------------------------------
    # 状态
    # ----------------------------------------------------------

    @property
    def is_ready(self) -> bool:
        if not self._initialized:
            return False
        return self._detector.is_ready and self._classifier.is_ready

    def warmup(self) -> None:
        """预热模型"""
        self._ensure_initialized()
        dummy = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        _ = self.classify(dummy)
        logger.info("模型预热完成")
