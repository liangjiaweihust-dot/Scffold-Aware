from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass(frozen=True)
class DrugCLIPHit:
    rank: int
    target: str
    score: float


@dataclass
class CompoundTargetRanking:
    compound_id: str
    hits: List[DrugCLIPHit] = field(default_factory=list)

    def top_k(self, k: int) -> List[DrugCLIPHit]:
        return sorted(self.hits, key=lambda h: h.rank)[:k]


RankingsMap = Dict[str, CompoundTargetRanking]
