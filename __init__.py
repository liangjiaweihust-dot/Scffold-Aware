"""Scaffold_aware_fishing: Murcko scaffold assignment + analog target-spectrum decoding."""

from scaffold_aware_fishing.config import ScaffoldAwareFishingConfig
from scaffold_aware_fishing.pipeline.core import ScaffoldAwareFishingPipeline
from scaffold_aware_fishing.scaffold import ScaffoldClassifier, ScaffoldClassificationResult

__all__ = [
    "ScaffoldAwareFishingConfig",
    "ScaffoldAwareFishingPipeline",
    "ScaffoldClassifier",
    "ScaffoldClassificationResult",
]
__version__ = "0.2.0"
