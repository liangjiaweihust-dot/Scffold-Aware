from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict

import numpy as np

from scaffold_aware_fishing.models.cluster import ClusterResult


class Clusterer(ABC):
    @abstractmethod
    def fit(self, distance_matrix: np.ndarray, compound_ids: list[str]) -> ClusterResult:
        raise NotImplementedError
