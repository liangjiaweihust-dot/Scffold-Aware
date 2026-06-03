from __future__ import annotations

from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from scaffold_aware_fishing.config import ScaffoldAwareFishingConfig, TPSWeights
from scaffold_aware_fishing.models.cluster import ClusterResult
from scaffold_aware_fishing.models.drugclip import RankingsMap
from scaffold_aware_fishing.models.target import TargetPriorityRow
from scaffold_aware_fishing.promiscuity.metrics import AnalogPromiscuityMetrics


class TargetClassifier:
    def __init__(self, config: ScaffoldAwareFishingConfig) -> None:
        self.config = config

    def classify(
        self,
        landscape: pd.DataFrame,
        rankings: RankingsMap,
        cluster_result: ClusterResult,
        promiscuity: Dict[str, AnalogPromiscuityMetrics],
    ) -> Dict[str, List[str]]:
        if landscape.empty:
            return {}

        cluster_cols = [
            c for c in landscape.columns
            if isinstance(c, (int, np.integer)) or (isinstance(c, str) and str(c).isdigit())
        ]
        cluster_ids = [int(c) for c in cluster_cols]
        n_clusters = max(len(cluster_ids), 1)
        cts_threshold = float(landscape["mean_cts"].quantile(self.config.cts_top_quantile))

        support: Dict[str, Set[str]] = {}
        for cid, rnk in rankings.items():
            for h in rnk.hits:
                support.setdefault(h.target, set()).add(cid)

        prom_scores = [m.entropy_norm + m.decay_slope + m.n_effective for m in promiscuity.values()]
        p80 = float(np.quantile(prom_scores, self.config.promiscuity_target_percentile)) if prom_scores else 0.0

        types: Dict[str, List[str]] = {}
        for _, row in landscape.iterrows():
            t = str(row["target"])
            t_types: List[str] = []
            mean_cts = float(row.get("mean_cts", 0))
            best_cts = float(row.get("best_cts", 0))
            cts_vals = [float(row[c]) for c in cluster_ids if c in row.index]
            n_clusters_present = sum(1 for v in cts_vals if v > 0)
            coverage = n_clusters_present / n_clusters

            if coverage >= self.config.cluster_coverage_thresh and mean_cts >= cts_threshold:
                t_types.append("scaffold-conserved")

            spec = best_cts / (sum(cts_vals) + 1e-12)
            if spec > self.config.specificity_thresh and best_cts > mean_cts * 1.2:
                t_types.append("cluster-specific")

            if len(support.get(t, set())) <= 1:
                t_types.append("analog-specific")

            if len(cluster_ids) >= 3:
                dists = [cluster_result.intra_mean_distance.get(c, 0) + cluster_result.inter_mean_distance for c in cluster_ids]
                cts_list = [float(row.get(c, 0)) for c in cluster_ids]
                if len(set(dists)) > 1:
                    rho, _ = spearmanr(dists, cts_list)
                    if np.isfinite(rho) and abs(rho) > self.config.spearman_thresh:
                        t_types.append("divergence-sensitive")

            sup = support.get(t, set())
            if sup:
                prom_frac = sum(1 for cid in sup if promiscuity.get(cid) and promiscuity[cid].is_promiscuous) / len(sup)
                weighted = float(np.mean([
                    promiscuity[cid].entropy_norm + promiscuity[cid].decay_slope + promiscuity[cid].n_effective
                    for cid in sup if cid in promiscuity
                ])) if sup else 0.0
                if prom_frac >= self.config.promiscuity_analog_fraction or weighted >= p80:
                    t_types.append("promiscuity-associated")

            if n_clusters_present >= 2 and mean_cts < cts_threshold * 0.5:
                t_types.append("low-confidence recurrent")

            types[t] = t_types or ["unclassified"]
        return types


class TargetPriorityScorer:
    def __init__(self, config: ScaffoldAwareFishingConfig) -> None:
        self.config = config

    def score(
        self,
        landscape: pd.DataFrame,
        type_map: Dict[str, List[str]],
        rankings: RankingsMap,
        *,
        weights: TPSWeights | None = None,
    ) -> List[TargetPriorityRow]:
        w = weights or self.config.tps
        rows: List[TargetPriorityRow] = []
        if landscape.empty:
            return rows

        cluster_cols = [
            c for c in landscape.columns
            if isinstance(c, (int, np.integer)) or (isinstance(c, str) and str(c).isdigit())
        ]
        n_clusters = max(len(cluster_cols), 1)

        for _, row in landscape.iterrows():
            t = str(row["target"])
            cts_vals = [float(row[c]) for c in cluster_cols if c in row.index]
            coverage = sum(1 for v in cts_vals if v > 0) / n_clusters
            best_cts = float(row.get("best_cts", 0))
            mean_cts = float(row.get("mean_cts", 0))

            ranks = []
            for rnk in rankings.values():
                for h in rnk.hits:
                    if h.target == t:
                        ranks.append(h.rank)
            best_rank = min(ranks) if ranks else float("nan")
            mean_rank = float(np.mean(ranks)) if ranks else float("nan")
            rank_stab = 1.0 - (float(np.std(ranks)) / max(self.config.top_k, 1)) if len(ranks) >= 2 else 0.0

            prom_pen = 1.0 if "promiscuity-associated" in type_map.get(t, []) else 0.0
            tps = (
                w.w_coverage * coverage
                + w.w_best_cts * best_cts
                + w.w_mean_cts * mean_cts
                + w.w_rank_stability * max(rank_stab, 0)
                - w.w_promiscuity_penalty * prom_pen
            )

            warnings = []
            if "analog-specific" in type_map.get(t, []):
                warnings.append("single analog only")
            if "promiscuity-associated" in type_map.get(t, []):
                warnings.append("promiscuity-associated")
            if "cluster-specific" in type_map.get(t, []):
                warnings.append("cluster-specific")

            rows.append(
                TargetPriorityRow(
                    target=t,
                    tps=tps,
                    types=type_map.get(t, []),
                    cluster_coverage=coverage,
                    supporting_analogs=len(ranks),
                    best_rank=best_rank,
                    mean_rank=mean_rank,
                    best_cluster=int(row.get("best_cluster", -1)) if pd.notna(row.get("best_cluster")) else -1,
                    warnings=warnings,
                )
            )
        rows.sort(key=lambda r: r.tps, reverse=True)
        return rows
