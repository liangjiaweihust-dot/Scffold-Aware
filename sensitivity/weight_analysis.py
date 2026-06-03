from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np
import pandas as pd

from scaffold_aware_fishing.config import CTSWeights, ScaffoldAwareFishingConfig, TPSWeights
from scaffold_aware_fishing.models.cluster import ClusterResult
from scaffold_aware_fishing.models.drugclip import RankingsMap
from scaffold_aware_fishing.models.target import TargetPriorityRow
from scaffold_aware_fishing.classification.types import TargetClassifier, TargetPriorityScorer
from scaffold_aware_fishing.promiscuity.metrics import compute_analog_promiscuity
from scaffold_aware_fishing.spectrum.aggregator import ClusterTargetSpectrumAggregator


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / max(len(a | b), 1)


def _spearman_rank(x: List[float], y: List[float]) -> float:
    from scipy.stats import spearmanr
    if len(x) < 2:
        return float("nan")
    rho, _ = spearmanr(x, y)
    return float(rho) if np.isfinite(rho) else float("nan")


class WeightSensitivityAnalyzer:
    def __init__(self, config: ScaffoldAwareFishingConfig) -> None:
        self.config = config

    def run(
        self,
        rankings: RankingsMap,
        cluster_result: ClusterResult,
        *,
        default_landscape: pd.DataFrame,
        default_priority: List[TargetPriorityRow],
    ) -> pd.DataFrame:
        rows = []
        agg = ClusterTargetSpectrumAggregator(self.config)
        classifier = TargetClassifier(self.config)
        scorer = TargetPriorityScorer(self.config)
        prom = compute_analog_promiscuity(rankings, percentile=self.config.promiscuity_percentile)

        default_cts_top = set(default_landscape.nlargest(20, "best_cts")["target"].astype(str))
        default_tps_top = set(r.target for r in default_priority[:20])
        default_tps_map = {r.target: r.tps for r in default_priority}

        # CTS presets
        all_cts_tops: dict[str, set] = {}
        for preset in self.config.cts_presets:
            _, landscape = agg.aggregate(rankings, cluster_result, weights=preset)
            top = set(landscape.nlargest(20, "best_cts")["target"].astype(str)) if not landscape.empty else set()
            all_cts_tops[preset.name] = top
            rows.append({
                "analysis": "CTS",
                "preset": preset.name,
                "top20_jaccard_vs_default": _jaccard(top, default_cts_top),
                "spearman_vs_default": float("nan"),
                "stable_in_all_presets": "",
                "top5_targets": ";".join(list(top)[:5]),
            })

        if all_cts_tops:
            stable_cts = set.intersection(*all_cts_tops.values()) if all_cts_tops else set()
            rows.append({
                "analysis": "CTS",
                "preset": "_stable_core",
                "top20_jaccard_vs_default": float("nan"),
                "spearman_vs_default": float("nan"),
                "stable_in_all_presets": ";".join(sorted(stable_cts)[:30]),
                "top5_targets": "",
            })

        # TPS presets
        all_tps_tops: dict[str, set] = {}
        for preset in self.config.tps_presets:
            type_map = classifier.classify(default_landscape, rankings, cluster_result, prom)
            pri = scorer.score(default_landscape, type_map, rankings, weights=preset)
            top = set(r.target for r in pri[:20])
            all_tps_tops[preset.name] = top
            tps_map = {r.target: r.tps for r in pri}
            common = sorted(set(default_tps_map) & set(tps_map))
            sp = _spearman_rank([default_tps_map[t] for t in common], [tps_map[t] for t in common])
            rows.append({
                "analysis": "TPS",
                "preset": preset.name,
                "top20_jaccard_vs_default": _jaccard(top, default_tps_top),
                "spearman_vs_default": sp,
                "stable_in_all_presets": "",
                "top5_targets": ";".join(list(top)[:5]),
            })

        if all_tps_tops:
            stable_tps = set.intersection(*all_tps_tops.values())
            rows.append({
                "analysis": "TPS",
                "preset": "_stable_core",
                "top20_jaccard_vs_default": float("nan"),
                "spearman_vs_default": float("nan"),
                "stable_in_all_presets": ";".join(sorted(stable_tps)[:30]),
                "top5_targets": "",
            })

        return pd.DataFrame(rows)
