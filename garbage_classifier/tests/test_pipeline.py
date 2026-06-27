"""
青净校园 — 核心模型集成测试

验证:
  1. 配置模块正确加载
  2. 标签映射完整性
  3. 规则引擎映射正确性
  4. MobileNetV3 网络可构建、前向传播正常
  5. 端到端管线结构正确、输出格式符合预期
  6. ONNX 导出功能

注意: YOLOv11 检测测试需要 ultralytics 库和预训练权重，
      首次运行会自动下载 (~6MB)。如网络受限，可设置
      SKIP_YOLO_TEST=1 跳过。
"""

import os
import sys
import unittest
import tempfile
import warnings
from pathlib import Path

import numpy as np

# 确保包可导入
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

SKIP_YOLO = os.environ.get("SKIP_YOLO_TEST", "0") == "1"


# ============================================================
# Test 1: 配置模块
# ============================================================

class TestConfig(unittest.TestCase):
    """验证配置模块"""

    def test_default_config(self):
        from garbage_classifier.config import ModelConfig, get_default_config
        cfg = get_default_config()
        self.assertIsInstance(cfg, ModelConfig)
        self.assertEqual(cfg.yolo_model_name, "yolo11n")
        self.assertEqual(cfg.mobilenet_version, "small")
        self.assertEqual(cfg.num_material_classes, 8)
        self.assertEqual(cfg.num_contamination_classes, 4)
        self.assertEqual(cfg.attr_input_size, 224)

    def test_custom_config(self):
        from garbage_classifier.config import ModelConfig
        cfg = ModelConfig(
            yolo_model_name="yolo11s",
            yolo_conf_threshold=0.5,
            device="cuda:0",
        )
        self.assertEqual(cfg.yolo_model_name, "yolo11s")
        self.assertEqual(cfg.yolo_conf_threshold, 0.5)
        self.assertEqual(cfg.device, "cuda:0")

    def test_enums(self):
        from garbage_classifier.config import (
            MaterialClass, ContaminationClass, GarbageCategory
        )
        # 验证类别数量和值
        self.assertEqual(len(MaterialClass), 8)
        self.assertEqual(len(ContaminationClass), 4)
        self.assertEqual(len(GarbageCategory), 4)

        # 关键映射
        self.assertEqual(MaterialClass.PAPER, 0)
        self.assertEqual(ContaminationClass.CLEAN, 0)
        self.assertEqual(GarbageCategory.RECYCLABLE, 0)


# ============================================================
# Test 2: 标签映射
# ============================================================

class TestLabelMapping(unittest.TestCase):
    """验证标签映射完整性"""

    def test_material_labels_complete(self):
        from garbage_classifier.engine.label_mapping import MATERIAL_CN, MATERIAL_EN
        from garbage_classifier.config import MaterialClass
        for m in MaterialClass:
            self.assertIn(m, MATERIAL_CN, f"缺少中文名: {m}")
            self.assertIn(m, MATERIAL_EN, f"缺少英文名: {m}")

    def test_contamination_labels_complete(self):
        from garbage_classifier.engine.label_mapping import CONTAMINATION_CN, CONTAMINATION_EN
        from garbage_classifier.config import ContaminationClass
        for c in ContaminationClass:
            self.assertIn(c, CONTAMINATION_CN, f"缺少中文名: {c}")
            self.assertIn(c, CONTAMINATION_EN, f"缺少英文名: {c}")

    def test_category_labels_complete(self):
        from garbage_classifier.engine.label_mapping import CATEGORY_CN, CATEGORY_EN
        from garbage_classifier.config import GarbageCategory
        for g in GarbageCategory:
            self.assertIn(g, CATEGORY_CN, f"缺少中文名: {g}")
            self.assertIn(g, CATEGORY_EN, f"缺少英文名: {g}")

    def test_examples_exist(self):
        from garbage_classifier.engine.label_mapping import (
            MATERIAL_EXAMPLES, CONTAMINATION_EXAMPLES
        )
        self.assertEqual(len(MATERIAL_EXAMPLES), 8)
        self.assertEqual(len(CONTAMINATION_EXAMPLES), 4)
        for examples in MATERIAL_EXAMPLES.values():
            self.assertGreater(len(examples), 0)


# ============================================================
# Test 3: 规则引擎
# ============================================================

class TestRuleEngine(unittest.TestCase):
    """验证规则引擎映射逻辑"""

    def setUp(self):
        from garbage_classifier.engine.rule_engine import RuleEngine
        from garbage_classifier.config import (
            MaterialClass as M, ContaminationClass as C, GarbageCategory as G
        )
        self.engine = RuleEngine()
        self.M = M
        self.C = C
        self.G = G

    # ---- 可回收物 ----
    def test_clean_recyclables(self):
        """干净的可回收材质 → 可回收物"""
        for mat in [self.M.PAPER, self.M.PLASTIC, self.M.METAL,
                     self.M.GLASS, self.M.FABRIC]:
            result = self.engine.classify(mat, self.C.CLEAN)
            self.assertEqual(result, self.G.RECYCLABLE,
                             f"{mat}+clean 应为可回收物")

    # ---- 其他垃圾（污染后） ----
    def test_contaminated_to_other(self):
        """被污染的可回收材质 → 其他垃圾"""
        for mat in [self.M.PAPER, self.M.PLASTIC, self.M.METAL,
                     self.M.GLASS, self.M.FABRIC]:
            for cont in [self.C.OILY, self.C.WITH_RESIDUE]:
                result = self.engine.classify(mat, cont)
                self.assertEqual(result, self.G.OTHER,
                                 f"{mat}+{cont} 应为其他垃圾")

    # ---- 厨余垃圾 ----
    def test_food_waste_always_kitchen(self):
        """厨余始终 → 厨余垃圾"""
        for cont in self.C:
            result = self.engine.classify(self.M.FOOD_WASTE, cont)
            self.assertEqual(result, self.G.KITCHEN_WASTE,
                             f"food_waste+{cont} 应为厨余垃圾")

    # ---- 有害垃圾 ----
    def test_hazardous_always_hazardous(self):
        """有害物品始终 → 有害垃圾"""
        for cont in self.C:
            result = self.engine.classify(self.M.HAZARDOUS_ITEM, cont)
            self.assertEqual(result, self.G.HAZARDOUS,
                             f"hazardous_item+{cont} 应为有害垃圾")

    # ---- 其他材质 ----
    def test_other_material(self):
        """其他材质始终 → 其他垃圾"""
        for cont in self.C:
            result = self.engine.classify(self.M.OTHER, cont)
            self.assertEqual(result, self.G.OTHER)

    # ---- 批量 ----
    def test_batch(self):
        materials = [self.M.PAPER, self.M.FOOD_WASTE, self.M.HAZARDOUS_ITEM]
        contaminations = [self.C.CLEAN, self.C.OILY, self.C.HAZARDOUS]
        results = self.engine.classify_batch(materials, contaminations)
        self.assertEqual(results, [self.G.RECYCLABLE, self.G.KITCHEN_WASTE, self.G.HAZARDOUS])

    # ---- 异常 ----
    def test_invalid_material(self):
        with self.assertRaises(KeyError):
            self.engine.classify(999, self.C.CLEAN)

    def test_invalid_contamination(self):
        with self.assertRaises(KeyError):
            self.engine.classify(self.M.PAPER, 999)

    # ---- 解释 ----
    def test_explain(self):
        text = self.engine.explain(self.M.PAPER, self.C.CLEAN)
        self.assertIn("可回收物", text)

    # ---- 自定义规则 ----
    def test_custom_rules(self):
        """自定义规则表应正常工作"""
        from garbage_classifier.engine.rule_engine import RuleEngine

        # Construct full custom table: modify only paper rules,
        # keep all other materials with default behavior
        custom = {}
        for mat in self.M:
            custom[mat] = {}
            for cont in self.C:
                if mat == self.M.PAPER:
                    # 自定义：油污纸 → 可回收（覆盖默认的"其他"）
                    custom[mat][cont] = self.G.RECYCLABLE
                elif mat == self.M.FOOD_WASTE:
                    custom[mat][cont] = self.G.KITCHEN_WASTE
                elif mat == self.M.HAZARDOUS_ITEM:
                    custom[mat][cont] = self.G.HAZARDOUS
                else:
                    custom[mat][cont] = (
                        self.G.RECYCLABLE if cont == self.C.CLEAN else self.G.OTHER
                    )

        engine = RuleEngine(rule_table=custom)
        # 油污纸在自定义规则下应为可回收
        result = engine.classify(self.M.PAPER, self.C.OILY)
        self.assertEqual(result, self.G.RECYCLABLE)

    def test_custom_rules_incomplete_raises(self):
        """不完整的自定义表应抛异常"""
        from garbage_classifier.engine.rule_engine import RuleEngine
        incomplete = {
            self.M.PAPER: {self.C.CLEAN: self.G.RECYCLABLE},
        }
        with self.assertRaises(ValueError):
            RuleEngine(rule_table=incomplete)

    def test_batch_length_mismatch(self):
        with self.assertRaises(ValueError):
            self.engine.classify_batch([self.M.PAPER], [self.C.CLEAN, self.C.OILY])


# ============================================================
# Test 4: MobileNetV3 网络结构
# ============================================================

class TestAttributeNet(unittest.TestCase):
    """验证 MobileNetV3 多任务网络"""

    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch

    def test_build_network(self):
        from garbage_classifier.models.attribute_net import AttributeNet
        model = AttributeNet(
            num_material_classes=8,
            num_contamination_classes=4,
            pretrained=False,
        )
        # 验证子模块存在
        self.assertTrue(hasattr(model, "backbone"))
        self.assertTrue(hasattr(model, "material_head"))
        self.assertTrue(hasattr(model, "contamination_head"))

    def test_forward_shape(self):
        from garbage_classifier.models.attribute_net import AttributeNet
        model = AttributeNet(num_material_classes=8, num_contamination_classes=4,
                             pretrained=False)
        model.eval()

        dummy = self.torch.randn(2, 3, 224, 224)
        with self.torch.no_grad():
            mat_logits, cont_logits = model(dummy)

        self.assertEqual(mat_logits.shape, (2, 8))
        self.assertEqual(cont_logits.shape, (2, 4))

    def test_forward_features(self):
        from garbage_classifier.models.attribute_net import AttributeNet
        model = AttributeNet(pretrained=False)
        model.eval()

        dummy = self.torch.randn(1, 3, 224, 224)
        with self.torch.no_grad():
            feats = model.forward_features(dummy)
        # MobileNetV3-Small: (1, 576, 1, 1)
        self.assertEqual(feats.shape[1], 576)

    def test_parameter_count(self):
        from garbage_classifier.models.attribute_net import AttributeNet
        model = AttributeNet(pretrained=False)
        n = sum(p.numel() for p in model.parameters())
        # MobileNetV3-Small ≈ 1.5M + heads ≈ 1.6M
        self.assertLess(n, 3_000_000, f"参数量过大: {n:,}")
        self.assertGreater(n, 500_000, f"参数量过少: {n:,}")

    def test_classifier_wrapper(self):
        from garbage_classifier.config import ModelConfig
        from garbage_classifier.models.attribute_net import AttributeClassifier

        cfg = ModelConfig(device="cpu")
        classifier = AttributeClassifier(cfg)
        self.assertTrue(classifier.is_ready)

        # 测试单个 ROI
        roi = np.random.randint(0, 255, (100, 150, 3), dtype=np.uint8)
        mat_id, mat_conf, cont_id, cont_conf = classifier.classify(roi)
        self.assertIsInstance(mat_id, int)
        self.assertIsInstance(cont_id, int)
        self.assertGreaterEqual(mat_conf, 0.0)
        self.assertLessEqual(mat_conf, 1.0)

    def test_classifier_batch(self):
        from garbage_classifier.config import ModelConfig
        from garbage_classifier.models.attribute_net import AttributeClassifier

        cfg = ModelConfig(device="cpu")
        classifier = AttributeClassifier(cfg)

        rois = [
            np.random.randint(0, 255, (80, 120, 3), dtype=np.uint8),
            np.random.randint(0, 255, (60, 90, 3), dtype=np.uint8),
        ]
        results = classifier.classify_batch(rois)
        self.assertEqual(len(results), 2)
        for mat_id, mat_conf, cont_id, cont_conf in results:
            self.assertIsInstance(mat_id, int)
            self.assertIsInstance(cont_id, int)

    def test_save_load_weights(self):
        from garbage_classifier.config import ModelConfig
        from garbage_classifier.models.attribute_net import AttributeClassifier

        cfg = ModelConfig(device="cpu")
        classifier = AttributeClassifier(cfg)

        with tempfile.NamedTemporaryFile(suffix=".pth", delete=False) as f:
            tmp = f.name
        try:
            classifier.save_weights(tmp)
            self.assertTrue(os.path.exists(tmp))

            classifier2 = AttributeClassifier(
                ModelConfig(device="cpu", attr_model_path=tmp)
            )
            self.assertTrue(classifier2.is_ready)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    def test_onnx_export(self):
        """ONNX 导出测试（需要 onnx 库）"""
        try:
            import onnx  # noqa: F401
        except ImportError:
            self.skipTest("onnx 库未安装")

        from garbage_classifier.config import ModelConfig
        from garbage_classifier.models.attribute_net import AttributeClassifier

        cfg = ModelConfig(device="cpu")
        classifier = AttributeClassifier(cfg)

        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            tmp = f.name
        try:
            classifier.export_onnx(tmp)
            self.assertTrue(os.path.exists(tmp))
            self.assertGreater(os.path.getsize(tmp), 1000)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)


# ============================================================
# Test 5: 图像工具
# ============================================================

class TestImageUtils(unittest.TestCase):
    """验证图像处理工具函数"""

    def test_load_image(self):
        from garbage_classifier.utils.image_utils import load_image
        import cv2
        # 创建测试图像
        img = np.random.randint(0, 255, (200, 300, 3), dtype=np.uint8)
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
            path = f.name
        try:
            cv2.imwrite(path, img)
            loaded = load_image(path, rgb=True)
            self.assertEqual(loaded.shape, (200, 300, 3))
        finally:
            if os.path.exists(path):
                os.unlink(path)

    def test_load_nonexistent(self):
        from garbage_classifier.utils.image_utils import load_image
        with self.assertRaises(FileNotFoundError):
            load_image("/nonexistent/path/image.jpg")

    def test_resize_keep_ratio(self):
        from garbage_classifier.utils.image_utils import resize_image
        img = np.random.randint(0, 255, (300, 400, 3), dtype=np.uint8)
        resized = resize_image(img, 224, keep_ratio=True)
        self.assertEqual(resized.shape, (224, 224, 3))

    def test_resize_no_ratio(self):
        from garbage_classifier.utils.image_utils import resize_image
        img = np.random.randint(0, 255, (300, 400, 3), dtype=np.uint8)
        resized = resize_image(img, (224, 224), keep_ratio=False)
        self.assertEqual(resized.shape, (224, 224, 3))

    def test_crop_roi(self):
        from garbage_classifier.utils.image_utils import crop_roi
        img = np.random.randint(0, 255, (500, 500, 3), dtype=np.uint8)
        roi = crop_roi(img, (100, 100, 300, 300))
        self.assertEqual(roi.shape, (200, 200, 3))

    def test_crop_roi_with_margin(self):
        from garbage_classifier.utils.image_utils import crop_roi
        img = np.random.randint(0, 255, (500, 500, 3), dtype=np.uint8)
        roi = crop_roi(img, (200, 200, 300, 300), margin=0.5)
        # margin 0.5: each side expands 50px → box = (150, 150, 350, 350)
        self.assertEqual(roi.shape, (200, 200, 3))

    def test_preprocess_for_attribute_net(self):
        from garbage_classifier.utils.image_utils import preprocess_for_attribute_net
        roi = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        tensor = preprocess_for_attribute_net(roi, target_size=224)
        self.assertEqual(tensor.shape, (1, 3, 224, 224))
        self.assertEqual(tensor.dtype, np.float32)

    def test_preprocess_for_yolo(self):
        from garbage_classifier.utils.image_utils import preprocess_for_yolo
        img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        tensor = preprocess_for_yolo(img, target_size=640)
        self.assertEqual(tensor.shape, (1, 3, 640, 640))
        self.assertEqual(tensor.dtype, np.float32)


# ============================================================
# Test 6: 可视化
# ============================================================

class TestVisualization(unittest.TestCase):
    """验证可视化函数"""

    def test_draw_results(self):
        from garbage_classifier.utils.visualization import (
            ClassificationResult, draw_results
        )
        from garbage_classifier.config import GarbageCategory
        import cv2

        img = np.random.randint(0, 255, (400, 600, 3), dtype=np.uint8)
        results = [
            ClassificationResult(
                box=(50, 50, 200, 200),
                detection_conf=0.95,
                material_id=0, material_name="纸类", material_conf=0.88,
                contamination_id=0, contamination_name="干净", contamination_conf=0.92,
                category=GarbageCategory.RECYCLABLE, category_name="可回收物",
                disposal_tip="请投放至可回收物桶",
            ),
            ClassificationResult(
                box=(300, 100, 500, 350),
                detection_conf=0.82,
                material_id=5, material_name="厨余", material_conf=0.91,
                contamination_id=2, contamination_name="有残渣", contamination_conf=0.76,
                category=GarbageCategory.KITCHEN_WASTE, category_name="厨余垃圾",
                disposal_tip="请投放至厨余垃圾桶",
            ),
        ]

        annotated = draw_results(img, results, show_attributes=True)
        self.assertEqual(annotated.shape, img.shape)

    def test_create_summary(self):
        from garbage_classifier.utils.visualization import (
            ClassificationResult, create_summary_text
        )
        from garbage_classifier.config import GarbageCategory

        results = [
            ClassificationResult(
                box=(50, 50, 200, 200),
                detection_conf=0.95,
                material_id=0, material_name="纸类", material_conf=0.88,
                contamination_id=0, contamination_name="干净", contamination_conf=0.92,
                category=GarbageCategory.RECYCLABLE, category_name="可回收物",
                disposal_tip="请投放至可回收物桶",
            ),
        ]
        text = create_summary_text(results)
        self.assertIn("可回收物", text)
        self.assertIn("纸类", text)

    def test_empty_summary(self):
        from garbage_classifier.utils.visualization import create_summary_text
        text = create_summary_text([])
        self.assertIn("未检测到", text)


# ============================================================
# Test 7: 端到端管线（需要 YOLO）
# ============================================================

@unittest.skipIf(SKIP_YOLO, "YOLO 测试被跳过 (SKIP_YOLO_TEST=1)")
class TestPipelineEndToEnd(unittest.TestCase):
    """端到端管线集成测试"""

    @classmethod
    def setUpClass(cls):
        from garbage_classifier.config import ModelConfig
        cls.config = ModelConfig(device="cpu")

    def test_pipeline_build(self):
        from garbage_classifier import GarbageClassificationPipeline
        pipeline = GarbageClassificationPipeline(self.config)
        # 延迟初始化 — 构建管线不应加载模型
        self.assertFalse(pipeline._initialized)

    def test_pipeline_with_synthetic_image(self):
        """使用合成图像测试完整管线"""
        from garbage_classifier import GarbageClassificationPipeline
        import cv2

        pipeline = GarbageClassificationPipeline(self.config)
        pipeline._ensure_initialized()

        # 创建模拟垃圾图像（纯色方块模拟不同物品）
        img = np.ones((640, 640, 3), dtype=np.uint8) * 200  # 灰色背景
        # 模拟一个纸团
        cv2.circle(img, (200, 300), 80, (150, 130, 100), -1)
        # 模拟一个塑料瓶
        cv2.rectangle(img, (350, 150), (500, 500), (200, 200, 50), -1)

        results = pipeline.classify(img)
        # 可能检测到也可能检测不到（取决于预训练模型）
        # 但管线不应报错
        self.assertIsInstance(results, list)

    def test_pipeline_empty_image(self):
        from garbage_classifier import GarbageClassificationPipeline
        pipeline = GarbageClassificationPipeline(self.config)
        # 极小图像应直接跳过
        tiny = np.zeros((5, 5, 3), dtype=np.uint8)
        results = pipeline.classify(tiny)
        self.assertEqual(results, [])

    def test_visualize_pipeline(self):
        from garbage_classifier import GarbageClassificationPipeline
        import cv2

        pipeline = GarbageClassificationPipeline(self.config)
        img = np.ones((480, 640, 3), dtype=np.uint8) * 200
        cv2.circle(img, (320, 200), 100, (100, 150, 200), -1)

        annotated = pipeline.visualize(img)
        self.assertEqual(annotated.shape[:2], img.shape[:2])

    def test_detect_only(self):
        from garbage_classifier import GarbageClassificationPipeline
        import cv2

        pipeline = GarbageClassificationPipeline(self.config)
        img = np.ones((480, 640, 3), dtype=np.uint8) * 200
        cv2.rectangle(img, (100, 100), (300, 300), (50, 100, 200), -1)

        detections = pipeline.detect_only(img)
        self.assertIsInstance(detections, list)

    def test_warmup(self):
        from garbage_classifier import GarbageClassificationPipeline
        pipeline = GarbageClassificationPipeline(self.config)
        pipeline.warmup()
        self.assertTrue(pipeline.is_ready)


# ============================================================
# Test 8: 导入测试
# ============================================================

class TestImports(unittest.TestCase):
    """验证所有公开 API 可正常导入"""

    def test_top_level_imports(self):
        import garbage_classifier
        # 验证版本号
        self.assertTrue(hasattr(garbage_classifier, "__version__"))

        # 验证公开导出
        names = [
            "GarbageClassificationPipeline",
            "GarbageDetector",
            "AttributeNet",
            "AttributeClassifier",
            "RuleEngine",
            "ModelConfig",
            "MaterialClass",
            "ContaminationClass",
            "GarbageCategory",
        ]
        for name in names:
            self.assertTrue(
                hasattr(garbage_classifier, name),
                f"顶层包缺少导出: {name}"
            )

    def test_submodule_imports(self):
        from garbage_classifier import models
        from garbage_classifier import engine
        from garbage_classifier import utils
        from garbage_classifier import config

        self.assertTrue(hasattr(models, "GarbageClassificationPipeline"))
        self.assertTrue(hasattr(engine, "RuleEngine"))
        self.assertTrue(hasattr(config, "ModelConfig"))


# ============================================================
# 主入口
# ============================================================

if __name__ == "__main__":
    # 设置警告过滤
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)

    # 运行测试
    unittest.main(verbosity=2)
