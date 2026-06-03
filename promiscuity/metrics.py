from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from scaffold_aware_fishing.models.drugclip import CompoundTargetRanking, DrugCLIPHit


@dataclass
class AnalogPromiscuityMetrics:
    compound_id: str
    entropy_norm: float
    decay_slope: float
    n_effective: float
    is_promiscuous: bool = False


def _softmax(scores: np.ndarray) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64)
    s = s - s.max()
    e = np.exp(s)
    return e / (e.sum() + 1e-12)


def score_entropy_norm(hits: List[DrugCLIPHit]) -> float:
    if not hits:
        return 0.0
    p = _softmax(np.array([h.score for h in hits]))
    h = -float(np.sum(p * np.log(p + 1e-12)))
    return h / max(math.log(len(hits)), 1e-12)


def score_decay_slope(hits: List[DrugCLIPHit]) -> float:
    if len(hits) < 3:
        return 0.0
    ranks = np.array([max(h.rank, 1) for h in hits], dtype=np.float64)
    scores = np.array([max(h.score, 1e-8) for h in hits], dtype=np.float64)
    x = np.log(ranks)
    y = np.log(scores)
    # linear regression slope
    x_c = x - x.mean()
    y_c = y - y.mean()
    denom = float(np.dot(x_c, x_c)) + 1e-12
    slope = float(np.dot(x_c, y_c) / denom)
    return -slope  # slower decay -> larger promiscuity


def effective_target_number(hits: List[DrugCLIPHit]) -> float:
    if not hits:
        return 0.0
    p = _softmax(np.array([h.score for h in hits]))
    return float(1.0 / (np.sum(p * p) + 1e-12))


def compute_analog_promiscuity(
    rankings: Dict[str, CompoundTargetRanking],
    *,
    percentile: float = 0.75,
) -> Dict[str, AnalogPromiscuityMetrics]:
    raw: Dict[str, AnalogPromiscuityMetrics] = {}
    for cid, ranking in rankings.items():
        hits = ranking.hits
        raw[cid] = AnalogPromiscuityMetrics(
            compound_id=cid,
            entropy_norm=score_entropy_norm(hits),
            decay_slope=score_decay_slope(hits),
            n_effective=effective_target_number(hits),
        )

    ent_vals = [m.entropy_norm for m in raw.values()]
    dec_vals = [m.decay_slope for m in raw.values()]
    neff_vals = [m.n_effective for m in raw.values()]
    t_ent = float(np.quantile(ent_vals, percentile)) if ent_vals else 0.0
    t_dec = float(np.quantile(dec_vals, percentile)) if dec_vals else 0.0
    t_ne = float(np.quantile(neff_vals, percentile)) if neff_vals else 0.0

    for m in raw.values():
        m.is_promiscuous = (
            m.entropy_norm >= t_ent and m.decay_slope >= t_dec and m.n_effective >= t_ne
        )
    return raw
