from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.metrics import silhouette_score


def _k_range(n: int) -> List[int]:
    if n < 4:
        return [1]
    return list(range(2, min(8, n // 2) + 1))


def select_k_silhouette(distance_matrix: np.ndarray, *, linkage_method: str = "average") -> Tuple[int, Dict[str, Any]]:
    n = distance_matrix.shape[0]
    if n < 4:
        return 1, {"cut_method": "silhouette", "k_selected": 1, "reason": "n<4 fixed k=1", "silhouette_by_k": {}}

    condensed = distance_matrix[np.triu_indices(n, k=1)]
    Z = linkage(condensed, method=linkage_method)
    scores: Dict[int, float] = {}
    for k in _k_range(n):
        labels = fcluster(Z, t=k, criterion="maxclust")
        if len(set(labels)) < 2:
            continue
        # silhouette on precomputed distances
        sc = float(silhouette_score(distance_matrix, labels, metric="precomputed"))
        scores[k] = sc

    if not scores:
        return 1, {"cut_method": "silhouette", "k_selected": 1, "reason": "no valid k", "silhouette_by_k": {}}

    best_score = max(scores.values())
    candidates = sorted(k for k, v in scores.items() if abs(v - best_score) < 1e-9)
    k_sel = candidates[0]
    return k_sel, {
        "cut_method": "silhouette",
        "k_selected": k_sel,
        "silhouette_by_k": {str(k): v for k, v in scores.items()},
        "chosen_k_reason": f"max silhouette={best_score:.4f}, tie→min k",
        "linkage": linkage_method,
    }


def select_k_gap(distance_matrix: np.ndarray, *, linkage_method: str = "average", n_refs: int = 20) -> Tuple[int, Dict[str, Any]]:
    n = distance_matrix.shape[0]
    if n < 4:
        return 1, {"cut_method": "gap", "k_selected": 1, "reason": "n<4"}

    rng = np.random.default_rng(42)
    condensed = distance_matrix[np.triu_indices(n, k=1)]
    Z = linkage(condensed, method=linkage_method)
    ks = _k_range(n)
    gaps = []
    sks = []
    for k in ks:
        labels = fcluster(Z, t=k, criterion="maxclust")
        wk = _within_cluster_dispersion(distance_matrix, labels)
        ref_w = []
        for _ in range(n_refs):
            perm = rng.permutation(n)
            d_perm = distance_matrix[np.ix_(perm, perm)]
            lbl_p = fcluster(linkage(d_perm[np.triu_indices(n, k=1)], method=linkage_method), t=k, criterion="maxclust")
            ref_w.append(_within_cluster_dispersion(d_perm, lbl_p))
        mu = float(np.mean(ref_w))
        sd = float(np.std(ref_w)) + 1e-12
        gap = mu - wk
        sk = sd * np.sqrt(1 + 1.0 / n_refs)
        gaps.append(gap)
        sks.append(sk)

    k_sel = ks[-1]
    for i, k in enumerate(ks[:-1]):
        if gaps[i] >= gaps[i + 1] - sks[i + 1]:
            k_sel = k
            break
    return k_sel, {
        "cut_method": "gap",
        "k_selected": k_sel,
        "gaps": {str(ks[i]): float(gaps[i]) for i in range(len(ks))},
        "linkage": linkage_method,
    }


def select_k_fixed_threshold(
    distance_matrix: np.ndarray,
    *,
    threshold: float,
    linkage_method: str = "average",
) -> Tuple[int, Dict[str, Any]]:
    n = distance_matrix.shape[0]
    condensed = distance_matrix[np.triu_indices(n, k=1)]
    Z = linkage(condensed, method=linkage_method)
    labels = fcluster(Z, t=threshold, criterion="distance")
    k_sel = len(set(labels))
    return k_sel, {
        "cut_method": "fixed_threshold",
        "k_selected": k_sel,
        "threshold": threshold,
        "linkage": linkage_method,
    }


def _within_cluster_dispersion(dist: np.ndarray, labels: np.ndarray) -> float:
    total = 0.0
    count = 0
    for c in set(labels):
        idx = np.where(labels == c)[0]
        if len(idx) < 2:
            continue
        sub = dist[np.ix_(idx, idx)]
        total += float(sub.sum()) / (len(idx) * (len(idx) - 1))
        count += 1
    return total / max(count, 1)


def apply_cut(
    distance_matrix: np.ndarray,
    *,
    cut_method: str,
    linkage_method: str = "average",
    fixed_k: int | None = None,
    threshold: float = 0.35,
    gap_bootstrap: int = 20,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    n = distance_matrix.shape[0]
    condensed = distance_matrix[np.triu_indices(n, k=1)]
    Z = linkage(condensed, method=linkage_method)

    if cut_method == "silhouette":
        k, report = select_k_silhouette(distance_matrix, linkage_method=linkage_method)
    elif cut_method == "gap":
        k, report = select_k_gap(distance_matrix, linkage_method=linkage_method, n_refs=gap_bootstrap)
    elif cut_method == "fixed_threshold":
        k, report = select_k_fixed_threshold(distance_matrix, threshold=threshold, linkage_method=linkage_method)
        labels = fcluster(Z, t=threshold, criterion="distance")
        report["Z"] = "stored_in_memory"
        return labels.astype(int), report
    elif cut_method == "fixed_k":
        k = fixed_k or 2
        report = {"cut_method": "fixed_k", "k_selected": k, "linkage": linkage_method}
    else:
        raise ValueError(f"Unknown cut_method: {cut_method}")

    labels = fcluster(Z, t=k, criterion="maxclust")
    return labels.astype(int), report
