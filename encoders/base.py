from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class AbstractEncoder(ABC):
    name: str = "encoder"

    @abstractmethod
    def encode(self, smiles_list: list[str]) -> np.ndarray:
        raise NotImplementedError
