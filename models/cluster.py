from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ClusterAssignment:
    compound_id: str
    cluster_id: int
    is_outlier: bool = False


@dataclass
class ClusterResult:
    assignments: List[ClusterAssignment]
    medoid_by_cluster: Dict[int, str]
    intra_mean_distance: Dict[int, float]
    inter_mean_distance: float
    cut_report: Dict[str, Any] = field(default_factory=dict)
    consensus_distance: Optional[Any] = None  # np.ndarray stored separately on disk

    def cluster_ids(self) -> List[int]:
        return sorted({a.cluster_id for a in self.assignments if not a.is_outlier})

    def members(self, cluster_id: int) -> List[str]:
        return [a.compound_id for a in self.assignments if a.cluster_id == cluster_id and not a.is_outlier]
