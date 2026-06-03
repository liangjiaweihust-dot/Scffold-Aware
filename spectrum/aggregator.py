from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np
import pandas as pd

from scaffold_aware_fishing.config import CTSWeights, ScaffoldAwareFishingConfig
from scaffold_aware_fishing.models.cluster import ClusterResult
from scaffold_aware_fishing.models.drugclip import RankingsMap
from scaffold_aware_fishing.models.target import TargetSpectrumRow


class ClusterTargetSpectrumAggregator:
    def __init__(self, config: ScaffoldAwareFishingConfig) -> None:
        self.config = config

    def aggregate(
        self,
        rankings: RankingsMap,
        cluster_result: ClusterResult,
        *,
        weights: CTSWeights | None = None,
    ) -> Tuple[List[TargetSpectrumRow], pd.DataFrame]:
        w = weights or self.config.cts
        rows: List[TargetSpectrumRow] = []
        cluster_ids = cluster_result.cluster_ids()

        # compound-wise score z-scores
        all_scores: List[float] = []
        for r in rankings.values():
            all_scores.extend([h.score for h in r.hits])
        mu, sd = float(np.mean(all_scores)), float(np.std(all_scores)) + 1e-12

        targets = sorted({h.target for r in rankings.values() for h in r.hits})

        for c in cluster_ids:
            members = cluster_result.members(c)
            n_c = len(members)
            if n_c == 0:
                continue
            for t in targets:
                ranks_t: List[float] = []
                scores_norm: List[float] = []
                n_present = 0
                for cid in members:
                    rnk = rankings[cid]
                    hit = next((h for h in rnk.hits if h.target == t), None)
                    if hit is None:
                        continue
                    n_present += 1
                    ranks_t.append(float(hit.rank))
                    scores_norm.append((hit.score - mu) / sd)

                if n_present == 0:
                    continue

                recurrence = n_present / n_c
                rank_strength = float(
                    np.mean([1.0 / math.log2(r + 1) for r in ranks_t])
                )
                score_strength = float(np.mean(scores_norm)) if scores_norm else 0.0
                if len(ranks_t) >= 2:
                    rank_stability = 1.0 - float(np.std(ranks_t)) / max(self.config.top_k, 1)
                else:
                    rank_stability = float("nan")

                rs = rank_stability if np.isfinite(rank_stability) else 0.0
                cts = (
                    w.alpha * recurrence
                    + w.beta * rank_strength
                    + w.gamma * score_strength
                    + w.delta * max(rs, 0.0)
                )
                rows.append(
                    TargetSpectrumRow(
                        target=t,
                        cluster_id=c,
                        recurrence=recurrence,
                        rank_strength=rank_strength,
                        score_strength=score_strength,
                        rank_stability=rs if np.isfinite(rank_stability) else float("nan"),
                        cts=cts,
                        n_supporting=n_present,
                    )
                )

        long_df = pd.DataFrame([r.__dict__ for r in rows])
        if long_df.empty:
            return rows, pd.DataFrame()

        pivot = long_df.pivot(index="target", columns="cluster_id", values="cts").fillna(0.0)
        pivot["best_cluster"] = pivot.idxmax(axis=1)
        pivot["best_cts"] = pivot.max(axis=1)
        pivot["mean_cts"] = pivot[[c for c in cluster_ids if c in pivot.columns]].mean(axis=1)
        pivot = pivot.reset_index()
        return rows, pivot
