from __future__ import annotations

from typing import Dict, List

import numpy as np

from scaffold_aware_fishing.clustering.base import Clusterer
from scaffold_aware_fishing.clustering.cut_selection import apply_cut
from scaffold_aware_fishing.config import ScaffoldAwareFishingConfig
from scaffold_aware_fishing.models.cluster import ClusterAssignment, ClusterResult


def _medoid(indices: List[int], dist: np.ndarray) -> int:
    if len(indices) == 1:
        return indices[0]
    sub = dist[np.ix_(indices, indices)]
    return indices[int(np.argmin(sub.sum(axis=1)))]


class HierarchicalClusterer(Clusterer):
    def __init__(self, config: ScaffoldAwareFishingConfig) -> None:
        self.config = config

    def fit(self, distance_matrix: np.ndarray, compound_ids: list[str]) -> ClusterResult:
        labels, report = apply_cut(
            distance_matrix,
            cut_method=self.config.cut_method,
            linkage_method=self.config.linkage,
            fixed_k=self.config.fixed_k,
            threshold=self.config.consensus_distance_threshold,
            gap_bootstrap=self.config.gap_bootstrap,
        )
        return _build_result(distance_matrix, compound_ids, labels, report)


def _build_result(
    dist: np.ndarray,
    compound_ids: List[str],
    labels: np.ndarray,
    report: Dict,
) -> ClusterResult:
    n = len(compound_ids)
    assignments: List[ClusterAssignment] = []
    medoids: Dict[int, str] = {}
    intra: Dict[int, float] = {}

    clusters = sorted(set(int(x) for x in labels))
    idx_by_cluster: Dict[int, List[int]] = {c: [] for c in clusters}
    for i, c in enumerate(labels):
        idx_by_cluster[int(c)].append(i)

    for c, idxs in idx_by_cluster.items():
        med_i = _medoid(idxs, dist)
        medoids[c] = compound_ids[med_i]
        if len(idxs) > 1:
            sub = dist[np.ix_(idxs, idxs)]
            intra[c] = float(sub[np.triu_indices(len(idxs), k=1)].mean())
        else:
            intra[c] = 0.0

    # inter-cluster mean
    inter_vals = []
    for i in range(n):
        for j in range(i + 1, n):
            if labels[i] != labels[j]:
                inter_vals.append(dist[i, j])
    inter_mean = float(np.mean(inter_vals)) if inter_vals else 0.0

    for i, cid in enumerate(compound_ids):
        c = int(labels[i])
        assignments.append(ClusterAssignment(compound_id=cid, cluster_id=c, is_outlier=False))

    report = dict(report)
    report["n_clusters"] = len(clusters)
    return ClusterResult(
        assignments=assignments,
        medoid_by_cluster=medoids,
        intra_mean_distance=intra,
        inter_mean_distance=inter_mean,
        cut_report=report,
    )
