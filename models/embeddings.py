from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np


@dataclass
class EmbeddingBundle:
    compound_ids: List[str]
    morgan: np.ndarray
    chemberta: np.ndarray
    gneprop: np.ndarray
    gneprop_valid: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        n = len(self.compound_ids)
        for name, arr in (("morgan", self.morgan), ("chemberta", self.chemberta), ("gneprop", self.gneprop)):
            if arr.shape[0] != n:
                raise ValueError(f"{name} rows {arr.shape[0]} != n compounds {n}")
