"""
青净校园 — 端到端垃圾智能分类推理管线

串联 YOLOv11 检测 → MobileNetV3 属性识别 → 规则引擎 三级流水线。

管线流程:
    输入图像
      │
      ▼
    [YOLOv11] 定位垃圾目标 → N 个边界框
      │
      ▼
    [ROI 裁剪] 每个边界框 → 独立 ROI
      │
      ▼
    [MobileNetV3] 多任务属性识别 → (材质, 污染状态) × N
      │
      ▼
    [规则引擎] (材质, 污染) → 四大类 × N
      │
      ▼
    [输出] List[ClassificationResult]
"""

from __future__ import annotations

import logging
import time
from typing import List, Optional

import numpy as np

from garbage_classifier.config import ModelConfig, GarbageCategory
from garbage_classifier.models.detection import GarbageDetector
from garbage_classifier.models.attribute_net import AttributeClassifier
from garbage_classifier.engine.rule_engine import RuleEngine
from garbage_classifier.engine.label_mapping import (
    MATERIAL_CN, CONTAMINATION_CN, CATEGORY_CN, DISPOSAL_TIPS,
)
from garbage_classifier.utils.image_utils import crop_roi
from garbage_classifier.utils.visualization import (
    DetectionResult,
    AttributeResult,
    ClassificationResult,
    draw_results,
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
        """
        Args:
            config: 模型配置，为 None 则使用默认配置
        """
        self.config = config or ModelConfig()
        self._detector: Optional[GarbageDetector] = None
        self._classifier: Optional[AttributeClassifier] = None
        self._rule_engine: Optional[RuleEngine] = None
        self._initialized = False

    # ----------------------------------------------------------
    # 延迟初始化（按需加载，节省内存）
    # ----------------------------------------------------------

    def _ensure_initialized(self) -> None:
        """确保所有子模块已加载"""
        if self._initialized:
            return

        logger.info("初始化垃圾分类管线...")
        t0 = time.perf_counter()

        self._detector = GarbageDetector(self.config)
        self._classifier = AttributeClassifier(self.config)
        self._rule_engine = RuleEngine()

        self._initialized = True
        elapsed = time.perf_counter() - t0
        logger.info("管线初始化完成 (%.2fs)", elapsed)

    @property
    def detector(self) -> GarbageDetector:
        self._ensure_initialized()
        return self._detector

    @property
    def classifier(self) -> AttributeClassifier:
        self._ensure_initialized()
        return self._classifier

    @property
    def rule_engine(self) -> RuleEngine:
        self._ensure_initialized()
        return self._rule_engine

    # ----------------------------------------------------------
    # 主推理接口
    # ----------------------------------------------------------

    def __call__(
        self,
        image: np.ndarray,
        return_intermediate: bool = False,
    ) -> List[ClassificationResult]:
        """
        对输入图像执行完整分类管线。

        Args:
            image: RGB 图像 (H, W, 3) uint8
            return_intermediate: 是否在结果中包含中间属性详情

        Returns:
            ClassificationResult 列表
        """
        return self.classify(image, return_intermediate=return_intermediate)

    def classify(
        self,
        image: np.ndarray,
        return_intermediate: bool = False,
    ) -> List[ClassificationResult]:
        """
        完整分类管线。

        Args:
            image: RGB 图像
            return_intermediate: 保留（兼容旧接口）

        Returns:
            分类结果列表
        """
        self._ensure_initialized()

        h, w = image.shape[:2]
        if h < 10 or w < 10:
            logger.warning("图像尺寸过小: %dx%d，跳过推理", h, w)
            return []

        # ---- Stage 1: 目标检测 ----
        t1 = time.perf_counter()
        detections = self._detector.detect(image)
        t_det = time.perf_counter() - t1
        logger.debug("检测耗时: %.3fs, 检出 %d 个目标", t_det, len(detections))

        if not detections:
            logger.debug("未检测到垃圾目标")
            return []

        # ---- Stage 2: ROI 裁剪 + 属性识别 ----
        t2 = time.perf_counter()
        rois = [
            crop_roi(image, d.box, margin=0.05)
            for d in detections
        ]

        attr_results = self._classifier.classify_batch(rois)
        t_attr = time.perf_counter() - t2
        logger.debug("属性识别耗时: %.3fs (%d 个 ROI)", t_attr, len(rois))

        # ---- Stage 3: 规则引擎映射 ----
        t3 = time.perf_counter()
        results: List[ClassificationResult] = []

        for det, (mat_id, mat_conf, cont_id, cont_conf) in zip(detections, attr_results):
            category = self._rule_engine.classify(mat_id, cont_id)

            results.append(ClassificationResult(
                box=det.box,
                detection_conf=det.confidence,
                material_id=mat_id,
                material_name=MATERIAL_CN.get(mat_id, f"未知({mat_id})"),
                material_conf=mat_conf,
                contamination_id=cont_id,
                contamination_name=CONTAMINATION_CN.get(cont_id, f"未知({cont_id})"),
                contamination_conf=cont_conf,
                category=category,
                category_name=CATEGORY_CN.get(category, "未知"),
                disposal_tip=DISPOSAL_TIPS.get(category, ""),
            ))

        t_rule = time.perf_counter() - t3
        logger.debug("规则映射耗时: %.3fs", t_rule)

        total = time.perf_counter() - t1
        logger.info(
            "管线推理完成: 总耗时=%.3fs (检测=%.3fs 属性=%.3fs 规则=%.3fs) %d 件垃圾",
            total, t_det, t_attr, t_rule, len(results),
        )

        return results

    # ----------------------------------------------------------
    # 便捷方法
    # ----------------------------------------------------------

    def detect_only(self, image: np.ndarray) -> List[DetectionResult]:
        """仅执行检测阶段（不分类）"""
        self._ensure_initialized()
        return self._detector.detect(image)

    def classify_roi(self, roi: np.ndarray) -> tuple:
        """对单个 ROI 执行属性分类 + 规则映射"""
        self._ensure_initialized()
        mat_id, mat_conf, cont_id, cont_conf = self._classifier.classify(roi)
        category = self._rule_engine.classify(mat_id, cont_id)
        return mat_id, mat_conf, cont_id, cont_conf, category

    def visualize(
        self,
        image: np.ndarray,
        results: Optional[List[ClassificationResult]] = None,
        show_attributes: bool = True,
        **kwargs,
    ) -> np.ndarray:
        """
        可视化分类结果。

        Args:
            image: 原始图像 RGB
            results: 分类结果，为 None 则自动推理
            show_attributes: 是否显示中间属性
            **kwargs: 传递给 draw_results

        Returns:
            带标注的 BGR 图像
        """
        import cv2

        if results is None:
            results = self.classify(image)

        # RGB → BGR for OpenCV drawing
        img_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        return draw_results(img_bgr, results, show_attributes=show_attributes, **kwargs)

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
        """预热模型（通过一次空推理触发 GPU 内核编译）"""
        self._ensure_initialized()
        dummy = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        _ = self.classify(dummy)
        logger.info("模型预热完成")
