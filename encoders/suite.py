from __future__ import annotations

from pathlib import Path

import numpy as np

from scaffold_aware_fishing.config import ScaffoldAwareFishingConfig
from scaffold_aware_fishing.encoders.chemberta import ChemBERTaEncoder
from scaffold_aware_fishing.encoders.gneprop import GNEpropEmbedder
from scaffold_aware_fishing.encoders.morgan import MorganFingerprintEncoder
from scaffold_aware_fishing.models.compound import ScaffoldSet
from scaffold_aware_fishing.models.embeddings import EmbeddingBundle


class MultiModalEncoderSuite:
    def __init__(self, config: ScaffoldAwareFishingConfig) -> None:
        self.config = config
        self.morgan = MorganFingerprintEncoder(
            radius=config.morgan_radius,
            n_bits=config.morgan_bits,
        )
        self.chemberta = ChemBERTaEncoder(
            model_name=config.chemberta_model,
            batch_size=config.chemberta_batch_size,
            max_length=config.chemberta_max_length,
            device=config.chemberta_device,
        )
        self.gneprop = GNEpropEmbedder(
            gneprop_root=config.gneprop_root,
            conda_env=config.gneprop_conda_env,
            use_conda_run=config.gneprop_use_conda_run,
            log_dir=str(Path(config.out_dir) / "embeddings" / "gneprop_logs"),
        )

    def encode_all(self, scaffold: ScaffoldSet, *, cache_dir: Path) -> EmbeddingBundle:
        cache_dir.mkdir(parents=True, exist_ok=True)
        ids = scaffold.compound_ids
        smi = scaffold.smiles_list

        morgan_path = cache_dir / "morgan.npy"
        cb_path = cache_dir / "chemberta.npy"
        gn_path = cache_dir / "gneprop.npy"
        gn_valid_path = cache_dir / "gneprop_valid.npy"
        ids_path = cache_dir / "compound_ids.txt"

        if self.config.skip_if_cached and all(p.is_file() for p in (morgan_path, cb_path, gn_path, ids_path)):
            morgan = np.load(morgan_path)
            chemberta = np.load(cb_path)
            gneprop = np.load(gn_path)
            valid = np.load(gn_valid_path) if gn_valid_path.is_file() else None
            cached_ids = ids_path.read_text().strip().split("\n")
            if cached_ids == ids:
                return EmbeddingBundle(ids, morgan, chemberta, gneprop, valid)

        morgan = self.morgan.encode(smi)
        chemberta = self.chemberta.encode(smi)
        gneprop, valid = self.gneprop.encode(smi)

        np.save(morgan_path, morgan)
        np.save(cb_path, chemberta)
        np.save(gn_path, gneprop)
        np.save(gn_valid_path, valid)
        ids_path.write_text("\n".join(ids))
        return EmbeddingBundle(ids, morgan, chemberta, gneprop, valid)
