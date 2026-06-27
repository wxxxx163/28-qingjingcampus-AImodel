from garbage_classifier.models.detection import GarbageDetector
from garbage_classifier.models.attribute_net import AttributeNet, AttributeClassifier
from garbage_classifier.models.pipeline import GarbageClassificationPipeline

__all__ = [
    "GarbageDetector",
    "AttributeNet",
    "AttributeClassifier",
    "GarbageClassificationPipeline",
]
