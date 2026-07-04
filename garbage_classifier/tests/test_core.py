"""
青净校园 — 核心模块测试

测试范围：配置、CategoryRegistry、规则引擎、数据结构、图像工具、TACO 清洗、数据集发现
跳过：torch/cv2 相关（需要在有 GPU/模型权重的环境下运行）

说明：旧的 SubCategory 枚举 / CATEGORY_TO_SUBCATEGORIES 等硬编码符号已删除，
      所有细类信息从 datasets/classification/train/mapping.json 动态加载。
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


# ============================================================
# Test 1: 配置 & CategoryRegistry
# ============================================================

class TestConfig(unittest.TestCase):

    def test_default_config(self):
        from garbage_classifier.config import ModelConfig, get_default_config
        cfg = get_default_config()
        self.assertEqual(cfg.yolo_model_name, "yolo26m")
        self.assertEqual(cfg.convnext_version, "small")
        self.assertEqual(cfg.num_categories, 4)
        # 默认 None，使用时从 registry 动态读取
        self.assertIsNone(cfg.num_fine_categories)
        self.assertEqual(cfg.attr_input_size, 224)
        self.assertTrue(cfg.pretrained)

    def test_custom_config(self):
        from garbage_classifier.config import ModelConfig
        cfg = ModelConfig(
            yolo_model_name="yolo26x",
            yolo_conf_threshold=0.5,
            device="cuda:0",
            use_supcon=False,
        )
        self.assertEqual(cfg.yolo_model_name, "yolo26x")
        self.assertEqual(cfg.yolo_conf_threshold, 0.5)
        self.assertFalse(cfg.use_supcon)

    def test_enums(self):
        from garbage_classifier.config import GarbageCategory
        self.assertEqual(len(GarbageCategory), 4)
        self.assertEqual(GarbageCategory.RECYCLABLE, 0)
        self.assertEqual(GarbageCategory.OTHER, 3)

    def test_yolo_model_path_default(self):
        from garbage_classifier.config import ModelConfig
        cfg = ModelConfig()
        self.assertEqual(cfg.yolo_model_path, "weights/yolo26m_garbage.pt")


class TestRegistry(unittest.TestCase):
    """验证 CategoryRegistry 从 mapping.json 正确加载"""

    @classmethod
    def setUpClass(cls):
        # 强制重新加载，确保用例间状态一致
        from garbage_classifier.config import reset_registry, get_registry
        reset_registry()
        cls.registry = get_registry()
        if not cls.registry.is_loaded():
            raise unittest.SkipTest(
                "mapping.json 未找到或加载失败，跳过依赖 registry 的测试"
            )

    def test_registry_loaded(self):
        self.assertTrue(self.registry.is_loaded())
        self.assertGreater(self.registry.num_fine, 0)

    def test_fine_categories_unique(self):
        ids = [f.id for f in self.registry.fine_categories]
        self.assertEqual(len(ids), len(set(ids)), "fine_id 出现重复")

    def test_category_to_fines_consistency(self):
        """每个 fine 的 category_id 与 category_to_fines 反向映射一致"""
        r = self.registry
        for cat_id in range(4):
            for fine_id in r.category_to_fines[cat_id]:
                self.assertEqual(r.fine_to_category[fine_id], cat_id)

    def test_all_fines_have_advice(self):
        for fine in self.registry.fine_categories:
            self.assertIsInstance(fine.advice, str)
            self.assertGreater(
                len(fine.advice), 0,
                f"细类 {fine.display_name} (ID={fine.id}) 缺少 advice"
            )

    def test_offsets_match_first_fine(self):
        """每个大类的 offset 等于该大类下最小的 fine_id"""
        r = self.registry
        for cat_id in range(4):
            ids = r.get_category_fine_ids(cat_id)
            if ids:
                self.assertEqual(r.offsets[cat_id], min(ids),
                                 f"cat={cat_id} offset 不一致")
            else:
                self.assertEqual(r.offsets[cat_id], 0)

    def test_get_fine_by_name_round_trip(self):
        """所有 folder_name 都能通过 get_fine_by_name 查回"""
        r = self.registry
        for folder_name, fine_id in r._name_to_id.items():
            fine = r.get_fine_by_name(folder_name)
            self.assertIsNotNone(fine, f"无法查回: {folder_name}")
            self.assertEqual(fine.id, fine_id)

    def test_local_global_round_trip(self):
        """local_to_global / global_to_local 互为逆运算"""
        r = self.registry
        for cat_id in range(4):
            ids = r.get_category_fine_ids(cat_id)
            for local_id, global_id in enumerate(ids):
                self.assertEqual(r.local_to_global(cat_id, local_id), global_id)
                self.assertEqual(r.global_to_local(global_id), local_id)

    def test_get_num_fine_from_config(self):
        from garbage_classifier.config import ModelConfig
        cfg = ModelConfig()
        # 未显式设置时，从 registry 读取
        self.assertEqual(cfg.get_num_fine(), self.registry.num_fine)


# ============================================================
# Test 2: 标签映射（仅大类相关，细类标签已迁移到 registry）
# ============================================================

class TestLabelMapping(unittest.TestCase):

    def test_category_labels_complete(self):
        from garbage_classifier.engine.label_mapping import CATEGORY_CN, CATEGORY_EN
        from garbage_classifier.config import GarbageCategory
        for g in GarbageCategory:
            self.assertIn(int(g), CATEGORY_CN)
            self.assertIn(int(g), CATEGORY_EN)

    def test_category_colors(self):
        from garbage_classifier.engine.label_mapping import CATEGORY_COLOR
        from garbage_classifier.config import GarbageCategory
        for g in GarbageCategory:
            self.assertIn(int(g), CATEGORY_COLOR)
            color = CATEGORY_COLOR[int(g)]
            self.assertEqual(len(color), 3)


# ============================================================
# Test 3: 规则引擎
# ============================================================

class TestRuleEngine(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from garbage_classifier.config import reset_registry, get_registry
        from garbage_classifier.engine.rule_engine import RuleEngine
        from garbage_classifier.config import GarbageCategory as G
        reset_registry()
        cls.registry = get_registry()
        if not cls.registry.is_loaded():
            raise unittest.SkipTest("registry 未加载，跳过 RuleEngine 测试")
        cls.engine = RuleEngine()
        cls.G = G

    def test_all_mappings_valid(self):
        """所有细类都能正确映射到四大类"""
        for fine in self.registry.fine_categories:
            cat_id, advice = self.engine.classify(fine.id)
            self.assertIn(cat_id, range(4))
            self.assertIsInstance(advice, str)
            self.assertGreater(len(advice), 0)

    def test_category_consistency_with_registry(self):
        """RuleEngine 返回的 cat_id 必须与 registry 中 fine.category_id 一致"""
        r = self.registry
        for fine in r.fine_categories:
            cat_id, _ = self.engine.classify(fine.id)
            self.assertEqual(
                cat_id, fine.category_id,
                f"{fine.display_name}: rule_engine cat={cat_id}, registry cat={fine.category_id}"
            )

    def test_recyclables(self):
        r = self.registry
        for fine_id in r.category_to_fines[int(self.G.RECYCLABLE)]:
            cat_id, _ = self.engine.classify(fine_id)
            self.assertEqual(cat_id, int(self.G.RECYCLABLE))

    def test_kitchen_waste(self):
        r = self.registry
        for fine_id in r.category_to_fines[int(self.G.KITCHEN_WASTE)]:
            cat_id, _ = self.engine.classify(fine_id)
            self.assertEqual(cat_id, int(self.G.KITCHEN_WASTE))

    def test_hazardous(self):
        r = self.registry
        for fine_id in r.category_to_fines[int(self.G.HAZARDOUS)]:
            cat_id, _ = self.engine.classify(fine_id)
            self.assertEqual(cat_id, int(self.G.HAZARDOUS))

    def test_other(self):
        r = self.registry
        for fine_id in r.category_to_fines[int(self.G.OTHER)]:
            cat_id, _ = self.engine.classify(fine_id)
            self.assertEqual(cat_id, int(self.G.OTHER))

    def test_batch(self):
        r = self.registry
        # 从每个大类各取第一个 fine_id
        ids = [r.get_category_fine_ids(c)[0] for c in range(4) if r.get_category_fine_ids(c)]
        results = self.engine.classify_batch(ids)
        self.assertEqual(len(results), len(ids))
        for (cat_id, _), fine_id in zip(results, ids):
            self.assertEqual(cat_id, r.fine_to_category[fine_id])

    def test_invalid_id_raises(self):
        with self.assertRaises(KeyError):
            self.engine.classify(99999)

    def test_custom_rules(self):
        from garbage_classifier.engine.rule_engine import RuleEngine
        first_fine = self.registry.fine_categories[0]
        custom = dict(self.engine.rule_table)
        custom[first_fine.id] = (int(self.G.OTHER), "custom")
        engine2 = RuleEngine(rule_table=custom)
        cat_id, adv = engine2.classify(first_fine.id)
        self.assertEqual(cat_id, int(self.G.OTHER))
        self.assertEqual(adv, "custom")

    def test_incomplete_table_raises(self):
        from garbage_classifier.engine.rule_engine import RuleEngine
        # registry 已加载，传入空表应触发校验失败
        with self.assertRaises(ValueError):
            RuleEngine(rule_table={})

    def test_explain(self):
        first_fine = self.registry.fine_categories[0]
        text = self.engine.explain(first_fine.id)
        self.assertIn(first_fine.display_name, text)

    def test_batch_empty(self):
        """空列表应返回空"""
        results = self.engine.classify_batch([])
        self.assertEqual(results, [])


# ============================================================
# Test 4: 数据结构
# ============================================================

class TestDataStructures(unittest.TestCase):

    def test_detection_result(self):
        from garbage_classifier.utils.visualization import DetectionResult
        dr = DetectionResult(box=(10, 20, 100, 200), confidence=0.95, class_id=0)
        self.assertEqual(dr.box, (10, 20, 100, 200))
        self.assertEqual(dr.confidence, 0.95)

    def test_classification_result(self):
        from garbage_classifier.utils.visualization import ClassificationResult
        cr = ClassificationResult(
            box=(10, 20, 100, 200),
            detection_conf=0.95,
            category_id=0,
            category_name="可回收物",
            subcategory_id=0,
            subcategory_name="塑料瓶",
            confidence=0.88,
            disposal_advice="投入蓝色可回收物桶",
        )
        self.assertEqual(cr.category_name, "可回收物")
        self.assertEqual(cr.subcategory_name, "塑料瓶")
        self.assertAlmostEqual(cr.confidence, 0.88)
        self.assertGreater(len(cr.disposal_advice), 0)


# ============================================================
# Test 5: 图像工具（需要 cv2）
# ============================================================

class TestImageUtils(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        try:
            import cv2  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("opencv-python 未安装")

    def test_load_image(self):
        from garbage_classifier.utils.image_utils import load_image
        import cv2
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
            load_image("/nonexistent/foo.jpg")

    def test_resize(self):
        from garbage_classifier.utils.image_utils import resize_image
        img = np.random.randint(0, 255, (300, 400, 3), dtype=np.uint8)
        r = resize_image(img, 224, keep_ratio=True)
        self.assertEqual(r.shape, (224, 224, 3))
        r2 = resize_image(img, (224, 224), keep_ratio=False)
        self.assertEqual(r2.shape, (224, 224, 3))

    def test_crop_roi(self):
        from garbage_classifier.utils.image_utils import crop_roi
        img = np.random.randint(0, 255, (500, 500, 3), dtype=np.uint8)
        roi = crop_roi(img, (100, 100, 300, 300))
        self.assertEqual(roi.shape, (200, 200, 3))

    def test_crop_roi_margin(self):
        from garbage_classifier.utils.image_utils import crop_roi
        img = np.random.randint(0, 255, (500, 500, 3), dtype=np.uint8)
        roi = crop_roi(img, (200, 200, 300, 300), margin=0.5)
        self.assertEqual(roi.shape, (200, 200, 3))

    def test_preprocess(self):
        from garbage_classifier.utils.image_utils import (
            preprocess_for_attr_net, preprocess_for_attribute_net,
            preprocess_for_yolo,
        )
        roi = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        t = preprocess_for_attr_net(roi, target_size=224)
        self.assertEqual(t.shape, (1, 3, 224, 224))
        self.assertEqual(t.dtype, np.float32)
        # 别名测试
        t2 = preprocess_for_attribute_net(roi, target_size=224)
        self.assertTrue(np.allclose(t, t2))

        img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        t3 = preprocess_for_yolo(img, target_size=640)
        self.assertEqual(t3.shape, (1, 3, 640, 640))


# ============================================================
# Test 6: 导入
# ============================================================

class TestImports(unittest.TestCase):

    def test_top_level_imports(self):
        import garbage_classifier
        self.assertTrue(hasattr(garbage_classifier, "__version__"))
        self.assertEqual(garbage_classifier.__version__, "1.0.0")

    def test_public_api(self):
        import garbage_classifier as gc
        names = [
            "GarbageClassificationPipeline",
            "GarbageDetector",
            "HierarchicalClassifier",
            "HierarchicalClassifierWrapper",
            "RuleEngine",
            "ModelConfig",
            "GarbageCategory",
            # 新增的动态类别 API
            "CategoryRegistry",
            "FineCategory",
            "get_registry",
        ]
        for name in names:
            self.assertTrue(hasattr(gc, name), f"缺少导出: {name}")

    def test_submodule_imports(self):
        from garbage_classifier import models, engine, utils, config
        self.assertTrue(hasattr(models, "GarbageClassificationPipeline"))
        self.assertTrue(hasattr(engine, "RuleEngine"))
        self.assertTrue(hasattr(engine, "SupConTrainer"))
        self.assertTrue(hasattr(config, "ModelConfig"))


# ============================================================
# Test 7: 数据集类别体系完整性
# ============================================================

class TestCategorySystemIntegrity(unittest.TestCase):
    """验证 registry 中每个大类的细类集合符合基本完整性约束"""

    @classmethod
    def setUpClass(cls):
        from garbage_classifier.config import reset_registry, get_registry
        reset_registry()
        cls.registry = get_registry()
        if not cls.registry.is_loaded():
            raise unittest.SkipTest("registry 未加载")

    def test_every_category_has_at_least_one_fine(self):
        r = self.registry
        for cat_id in range(4):
            self.assertGreater(
                len(r.category_to_fines[cat_id]), 0,
                f"大类 {cat_id} 没有任何细类"
            )

    def test_fine_id_within_reasonable_range(self):
        """fine_id 应在 [0, num_fine * 2) 范围内（允许合并后跳号）"""
        r = self.registry
        upper_bound = r.num_fine * 2
        for fine in r.fine_categories:
            self.assertGreaterEqual(fine.id, 0)
            self.assertLess(fine.id, upper_bound,
                            f"fine_id={fine.id} 超出合理范围")

    def test_folder_name_prefixed_with_category(self):
        """所有 folder_name 应以大类前缀开头（兼容历史命名"可回收垃圾_"）"""
        r = self.registry
        valid_prefixes = (
            "可回收物_", "可回收垃圾_",   # 历史遗留：废纸及纸盒文件夹用"可回收垃圾_"
            "有害垃圾_", "厨余垃圾_", "其他垃圾_",
        )
        # _name_to_id 包含所有原始 folder_name（含合并类别）
        for folder_name in r._name_to_id.keys():
            self.assertTrue(
                folder_name.startswith(valid_prefixes),
                f"folder_name 缺少大类前缀: {folder_name}"
            )


# ============================================================
# Test 8: TACO 清洗器
# ============================================================

class TestTacoCleaner(unittest.TestCase):

    def _make_coco_data(self, annotations, images=None, categories=None):
        """构建最小 COCO 格式字典"""
        if images is None:
            images = [{"id": 1, "file_name": "test.jpg", "width": 640, "height": 480}]
        if categories is None:
            categories = [
                {"id": 0, "name": "Clear plastic bottle"},
                {"id": 58, "name": "Unlabeled litter"},
            ]
        return {
            "images": images,
            "annotations": annotations,
            "categories": categories,
        }

    def test_iou_identical(self):
        from garbage_classifier.data.taco_cleaner import _compute_iou
        box = [10, 20, 100, 200]
        self.assertAlmostEqual(_compute_iou(box, box), 1.0)

    def test_iou_disjoint(self):
        from garbage_classifier.data.taco_cleaner import _compute_iou
        iou = _compute_iou([0, 0, 50, 50], [100, 100, 50, 50])
        self.assertEqual(iou, 0.0)

    def test_iou_partial(self):
        from garbage_classifier.data.taco_cleaner import _compute_iou
        # 两个 100×100 的框，错开 50px → IoU ≈ 0.1429
        iou = _compute_iou([0, 0, 100, 100], [50, 50, 100, 100])
        self.assertAlmostEqual(iou, 50 * 50 / (20000 - 2500), places=4)

    def test_filter_by_category(self):
        from garbage_classifier.data.taco_cleaner import _filter_by_category
        data = self._make_coco_data([
            {"id": 1, "image_id": 1, "category_id": 0, "bbox": [10, 20, 100, 200]},
            {"id": 2, "image_id": 1, "category_id": 58, "bbox": [50, 60, 80, 90]},
            {"id": 3, "image_id": 1, "category_id": 0, "bbox": [200, 200, 50, 50]},
        ])
        cleaned = _filter_by_category(data, [58])
        self.assertEqual(len(cleaned["annotations"]), 2)
        for ann in cleaned["annotations"]:
            self.assertNotEqual(ann["category_id"], 58)
        # 类别定义中也移除了 58
        cat_ids = {c["id"] for c in cleaned["categories"]}
        self.assertNotIn(58, cat_ids)

    def test_filter_small_boxes(self):
        from garbage_classifier.data.taco_cleaner import _filter_small_boxes
        data = self._make_coco_data([
            {"id": 1, "image_id": 1, "category_id": 0, "bbox": [10, 20, 200, 300]},   # 正常
            {"id": 2, "image_id": 1, "category_id": 0, "bbox": [0, 0, 10, 10]},         # 太小
            {"id": 3, "image_id": 1, "category_id": 0, "bbox": [0, 0, 100, 30]},        # 宽高ok 面积ok
            {"id": 4, "image_id": 1, "category_id": 0, "bbox": [0, 0, 16, 16]},         # 边界: 16×16=256 ✓
        ])
        cleaned = _filter_small_boxes(data, min_dim=16, min_area=256)
        # id=2 被过滤 (10×10=100 < 256, dim<16), id=4 保留 (16×16=256 刚好卡线)
        self.assertEqual(len(cleaned["annotations"]), 3)
        kept_ids = {a["id"] for a in cleaned["annotations"]}
        self.assertEqual(kept_ids, {1, 3, 4})

    def test_filter_small_boxes_boundary(self):
        """15×15=225 应被过滤，16×16=256 保留"""
        from garbage_classifier.data.taco_cleaner import _filter_small_boxes
        data = self._make_coco_data([
            {"id": 1, "image_id": 1, "category_id": 0, "bbox": [0, 0, 15, 15]},
            {"id": 2, "image_id": 1, "category_id": 0, "bbox": [0, 0, 16, 16]},
        ])
        cleaned = _filter_small_boxes(data, min_dim=16, min_area=256)
        kept_ids = {a["id"] for a in cleaned["annotations"]}
        self.assertEqual(kept_ids, {2})

    def test_remove_near_duplicates(self):
        from garbage_classifier.data.taco_cleaner import _remove_near_duplicates
        data = self._make_coco_data([
            {"id": 1, "image_id": 1, "category_id": 0, "bbox": [10, 20, 100, 200]},
            {"id": 2, "image_id": 1, "category_id": 0, "bbox": [12, 22, 98, 198]},   # IoU≈0.96 → 重复
            {"id": 3, "image_id": 1, "category_id": 0, "bbox": [400, 400, 50, 50]},   # 不重叠
        ])
        cleaned = _remove_near_duplicates(data, iou_threshold=0.85)
        kept_ids = {a["id"] for a in cleaned["annotations"]}
        # id=1 保留（id更小），id=2 被去重，id=3 保留
        self.assertEqual(kept_ids, {1, 3})

    def test_different_categories_not_merged(self):
        """不同类别的重叠框不应去重"""
        from garbage_classifier.data.taco_cleaner import _remove_near_duplicates
        data = self._make_coco_data([
            {"id": 1, "image_id": 1, "category_id": 0, "bbox": [10, 20, 100, 200]},
            {"id": 2, "image_id": 1, "category_id": 1, "bbox": [12, 22, 98, 198]},   # 不同类
        ], categories=[
            {"id": 0, "name": "Clear plastic bottle"},
            {"id": 1, "name": "Glass bottle"},
        ])
        cleaned = _remove_near_duplicates(data, iou_threshold=0.85)
        # 不同类别，即使重叠也不合并
        self.assertEqual(len(cleaned["annotations"]), 2)

    def test_clean_end_to_end(self):
        from garbage_classifier.data.taco_cleaner import clean_taco_annotations
        import tempfile
        data = self._make_coco_data([
            {"id": 1, "image_id": 1, "category_id": 0, "bbox": [10, 20, 200, 300]},   # ✓ 正常
            {"id": 2, "image_id": 1, "category_id": 58, "bbox": [50, 60, 80, 90]},     # ✗ Unlabeled litter
            {"id": 3, "image_id": 1, "category_id": 0, "bbox": [0, 0, 8, 8]},          # ✗ 太小
            {"id": 4, "image_id": 1, "category_id": 0, "bbox": [15, 25, 195, 295]},   # ✗ 与 id=1 重复
        ])
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
            json.dump(data, f)
            input_path = f.name
        output_path = input_path.replace(".json", "_cleaned.json")
        try:
            result = clean_taco_annotations(input_path, output_path)
            self.assertEqual(len(result["annotations"]), 1)
            self.assertEqual(result["annotations"][0]["id"], 1)
            # 验证输出文件存在
            self.assertTrue(Path(output_path).exists())
            # 验证输出可解析
            with open(output_path, "r") as f2:
                reloaded = json.load(f2)
            self.assertEqual(len(reloaded["annotations"]), 1)
        finally:
            for p in [input_path, output_path]:
                if os.path.exists(p):
                    os.unlink(p)


# ============================================================
# Test 9: 数据集自动发现
# ============================================================

class TestDiscovery(unittest.TestCase):

    def test_discover_detection_legacy_taco(self):
        from garbage_classifier.data.discovery import discover_detection_datasets
        import tempfile, json
        # 创建模拟旧 TACO 路径
        with tempfile.TemporaryDirectory() as tmp:
            data_root = Path(tmp)
            taco_dir = data_root / "taco" / "TACO-master" / "data"
            taco_dir.mkdir(parents=True)
            # 写入最小 COCO JSON
            coco = {
                "images": [{"id": 1, "file_name": "img.jpg", "width": 640, "height": 480}],
                "annotations": [
                    {"id": 1, "image_id": 1, "category_id": 5, "bbox": [10, 20, 100, 200]}
                ],
                "categories": [{"id": 5, "name": "Clear plastic bottle"}],
            }
            with open(taco_dir / "annotations.json", "w") as f:
                json.dump(coco, f)
            # 创建假图片
            (taco_dir / "img.jpg").touch()

            specs = discover_detection_datasets(str(data_root))
            self.assertEqual(len(specs), 1)
            self.assertEqual(specs[0].name, "taco")

    def test_discover_detection_new_convention(self):
        from garbage_classifier.data.discovery import discover_detection_datasets
        import tempfile, json
        with tempfile.TemporaryDirectory() as tmp:
            data_root = Path(tmp)
            det_dir = data_root / "detection" / "my_dataset"
            det_dir.mkdir(parents=True)
            coco = {
                "images": [{"id": 1, "file_name": "img.jpg", "width": 640, "height": 480}],
                "annotations": [
                    {"id": 1, "image_id": 1, "category_id": 0, "bbox": [10, 20, 100, 200]}
                ],
                "categories": [{"id": 0, "name": "Clear plastic bottle"}],
            }
            with open(det_dir / "annotations.json", "w") as f:
                json.dump(coco, f)
            (det_dir / "img.jpg").touch()

            specs = discover_detection_datasets(str(data_root))
            self.assertEqual(len(specs), 1)
            self.assertEqual(specs[0].name, "my_dataset")

    def test_discover_classification_new_convention(self):
        from garbage_classifier.data.discovery import discover_classification_datasets
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            data_root = Path(tmp)
            cls_dir = data_root / "classification" / "my_cls"
            # 创建 GENERIC_MAPPING 中存在的类别文件夹
            (cls_dir / "plastic").mkdir(parents=True)
            (cls_dir / "metal").mkdir(parents=True)
            (cls_dir / "cardboard").mkdir(parents=True)
            # 创建一张测试图片
            (cls_dir / "plastic" / "img.jpg").touch()

            specs = discover_classification_datasets(str(data_root))
            self.assertEqual(len(specs), 1)
            self.assertEqual(specs[0].name, "my_cls")
            self.assertIn("plastic", specs[0].mapping)
            self.assertIn("metal", specs[0].mapping)
            self.assertIn("cardboard", specs[0].mapping)


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    unittest.main(verbosity=2)
