from __future__ import annotations

import numpy as np

from scaffold_aware_fishing.config import ScaffoldAwareFishingConfig
from scaffold_aware_fishing.distance.normalize import normalize_matrix
from scaffold_aware_fishing.distance.pairwise import pairwise_cosine_distance, pairwise_tanimoto_distance
from scaffold_aware_fishing.models.embeddings import EmbeddingBundle


class ConsensusDistanceBuilder:
    def __init__(self, config: ScaffoldAwareFishingConfig) -> None:
        self.config = config

    def build(self, bundle: EmbeddingBundle) -> np.ndarray:
        d_m = pairwise_tanimoto_distance(bundle.morgan)
        d_c = pairwise_cosine_distance(bundle.chemberta)
        d_g = pairwise_cosine_distance(bundle.gneprop)

        if bundle.gneprop_valid is not None and not bundle.gneprop_valid.all():
            # For invalid gneprop rows, use mean of morgan+chemberta only for those pairs
            valid = bundle.gneprop_valid.astype(bool)
            d_g = d_g.copy()
            for i in np.where(~valid)[0]:
                d_g[i, :] = 0.5 * (d_m[i, :] + d_c[i, :])
                d_g[:, i] = d_g[i, :]

        nm = normalize_matrix(d_m, self.config.dist_norm)
        nc = normalize_matrix(d_c, self.config.dist_norm)
        ng = normalize_matrix(d_g, self.config.dist_norm)

        w_sum = self.config.w_morgan + self.config.w_chemberta + self.config.w_gneprop
        w1 = self.config.w_morgan / w_sum
        w2 = self.config.w_chemberta / w_sum
        w3 = self.config.w_gneprop / w_sum
        return w1 * nm + w2 * nc + w3 * ng
