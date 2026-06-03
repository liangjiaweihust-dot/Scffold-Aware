from __future__ import annotations

import numpy as np


def normalize_matrix(mat: np.ndarray, method: str = "minmax") -> np.ndarray:
    m = np.asarray(mat, dtype=np.float64).copy()
    if method == "minmax":
        lo, hi = float(m.min()), float(m.max())
        if hi <= lo + 1e-12:
            return np.zeros_like(m)
        return (m - lo) / (hi - lo)
    if method == "zscore":
        mu, sd = float(m.mean()), float(m.std())
        if sd < 1e-12:
            return np.zeros_like(m)
        return (m - mu) / sd
    raise ValueError(f"Unknown norm method: {method}")
