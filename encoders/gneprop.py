from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from scaffold_aware_fishing.encoders.base import AbstractEncoder

_REPO = Path(__file__).resolve().parents[2]


class GNEpropEmbedder(AbstractEncoder):
    name = "gneprop"

    def __init__(
        self,
        *,
        gneprop_root: str = "/data/soft/gneprop",
        conda_env: str = "gneprop",
        use_conda_run: bool = True,
        log_dir: str | None = None,
    ) -> None:
        self.gneprop_root = gneprop_root
        self.conda_env = conda_env
        self.use_conda_run = use_conda_run
        self.log_dir = log_dir or tempfile.mkdtemp(prefix="scaffold_aware_fishing_gneprop_")

    def encode(self, smiles_list: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Returns (embeddings, valid_mask)."""
        if str(_REPO) not in sys.path:
            sys.path.insert(0, str(_REPO))
        from iterative_al.gneprop_runner import run_gneprop_phase0_pool_embed

        pool_csv = Path(self.log_dir) / "gneprop_pool.csv"
        out_npy = Path(self.log_dir) / "gneprop_emb.npy"
        df = pd.DataFrame({"SMILES": smiles_list, "Activity": [0.0] * len(smiles_list)})
        df.to_csv(pool_csv, index=False)
        run_gneprop_phase0_pool_embed(
            str(pool_csv),
            str(out_npy),
            self.log_dir,
            self.gneprop_root,
            self.conda_env,
        )
        emb = np.load(out_npy).astype(np.float64)
        valid = np.isfinite(emb).all(axis=1)
        return emb, valid
