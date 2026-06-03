from __future__ import annotations

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem

from scaffold_aware_fishing.encoders.base import AbstractEncoder


class MorganFingerprintEncoder(AbstractEncoder):
    name = "morgan"

    def __init__(self, *, radius: int = 2, n_bits: int = 2048) -> None:
        self.radius = radius
        self.n_bits = n_bits

    def encode(self, smiles_list: list[str]) -> np.ndarray:
        rows = []
        for smi in smiles_list:
            mol = Chem.MolFromSmiles(str(smi))
            if mol is None:
                rows.append(np.zeros(self.n_bits, dtype=np.float32))
                continue
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, self.radius, nBits=self.n_bits)
            arr = np.zeros((self.n_bits,), dtype=np.float32)
            DataStructs.ConvertToNumpyArray(fp, arr)
            rows.append(arr)
        return np.vstack(rows) if rows else np.zeros((0, self.n_bits), dtype=np.float32)
