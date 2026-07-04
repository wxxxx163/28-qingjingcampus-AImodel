"""数据集发现、清洗、转换、加载模块"""

from garbage_classifier.data.discovery import (
    DetectionDatasetSpec,
    ClassificationDatasetSpec,
    discover_detection_datasets,
    discover_classification_datasets,
)
from garbage_classifier.data.detection_dataset import (
    convert_coco_to_yolo,
    convert_taco_to_yolo,
    merge_detection_datasets,
    create_detection_yaml,
)
from garbage_classifier.data.classification_dataset import (
    GarbageClassificationDataset,
    create_classification_dataset,
    create_classification_dataset_legacy,
    TRASHNET_NAME_MAP,
    GENERIC_NAME_MAP,
    _resolve_fine_id,
)
from garbage_classifier.data.taco_cleaner import (
    clean_taco_annotations,
)

__all__ = [
    # discovery
    "DetectionDatasetSpec",
    "ClassificationDatasetSpec",
    "discover_detection_datasets",
    "discover_classification_datasets",
    # detection
    "convert_coco_to_yolo",
    "convert_taco_to_yolo",
    "merge_detection_datasets",
    "create_detection_yaml",
    # classification
    "GarbageClassificationDataset",
    "create_classification_dataset",
    "create_classification_dataset_legacy",
    "TRASHNET_NAME_MAP",
    "GENERIC_NAME_MAP",
    "_resolve_fine_id",
    # cleaning
    "clean_taco_annotations",
]
