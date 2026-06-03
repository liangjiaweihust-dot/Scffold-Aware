from __future__ import annotations

import numpy as np
from rdkit import DataStructs


def pairwise_tanimoto_distance(fp_matrix: np.ndarray) -> np.ndarray:
    n = fp_matrix.shape[0]
    dist = np.zeros((n, n), dtype=np.float64)
    fps = [DataStructs.CreateFromBitString("".join(str(int(x)) for x in row)) for row in fp_matrix]
    for i in range(n):
        for j in range(i, n):
            if i == j:
                d = 0.0
            else:
                sim = DataStructs.TanimotoSimilarity(fps[i], fps[j])
                d = 1.0 - float(sim)
            dist[i, j] = dist[j, i] = d
    return dist


def pairwise_cosine_distance(emb: np.ndarray) -> np.ndarray:
    from sklearn.metrics.pairwise import cosine_distances

    return cosine_distances(np.asarray(emb, dtype=np.float64))
