from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class TargetSpectrumRow:
    target: str
    cluster_id: int
    recurrence: float
    rank_strength: float
    score_strength: float
    rank_stability: float
    cts: float
    n_supporting: int


@dataclass
class TargetPriorityRow:
    target: str
    tps: float
    types: List[str] = field(default_factory=list)
    cluster_coverage: float = 0.0
    supporting_analogs: int = 0
    best_rank: float = float("nan")
    mean_rank: float = float("nan")
    best_cluster: int = -1
    warnings: List[str] = field(default_factory=list)
