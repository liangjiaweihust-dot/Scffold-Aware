from __future__ import annotations

import numpy as np

from scaffold_aware_fishing.clustering.base import Clusterer
from scaffold_aware_fishing.clustering.hierarchical import HierarchicalClusterer, _build_result
from scaffold_aware_fishing.config import ScaffoldAwareFishingConfig


class HDBSCANClusterer(Clusterer):
    def __init__(self, config: ScaffoldAwareFishingConfig) -> None:
        self.config = config
        self._fallback = HierarchicalClusterer(config)

    def fit(self, distance_matrix: np.ndarray, compound_ids: list[str]) -> ClusterResult:
        try:
            import hdbscan
        except ImportError:
            result = self._fallback.fit(distance_matrix, compound_ids)
            result.cut_report["fallback"] = "hdbscan not installed"
            return result

        n = len(compound_ids)
        min_size = self.config.hdbscan_min_cluster_size or max(3, n // 20)
        clusterer = hdbscan.HDBSCAN(
            metric="precomputed",
            min_cluster_size=min_size,
            min_samples=max(2, min_size // 2),
        )
        labels = clusterer.fit_predict(distance_matrix)
        if (labels >= 0).sum() == 0:
            result = self._fallback.fit(distance_matrix, compound_ids)
            result.cut_report["fallback"] = "hdbscan all noise"
            return result

        # remap -1 outliers, shift labels to 1..K
        uniq = sorted(set(labels.tolist()))
        remap = {old: (new + 1 if old >= 0 else -1) for new, old in enumerate([u for u in uniq if u >= 0])}
        new_labels = np.array([remap[int(x)] if int(x) >= 0 else -1 for x in labels])

        report = {"cut_method": "hdbscan", "min_cluster_size": min_size, "n_noise": int((new_labels < 0).sum())}
        # use positive labels only for medoid; outliers get cluster -1
        pos_labels = new_labels.copy()
        pos_labels[pos_labels < 0] = max(pos_labels.max() + 1, 1)

        result = _build_result(distance_matrix, compound_ids, pos_labels, report)
        for a in result.assignments:
            idx = compound_ids.index(a.compound_id)
            if new_labels[idx] < 0:
                a.cluster_id = -1
                a.is_outlier = True
        return result


def auto_clusterer(config: ScaffoldAwareFishingConfig, n_compounds: int) -> Clusterer:
    method = config.cluster_method
    if method == "auto":
        if n_compounds >= 50:
            method = "hdbscan"
        else:
            method = "hierarchical"
    if method == "hdbscan":
        return HDBSCANClusterer(config)
    return HierarchicalClusterer(config)
