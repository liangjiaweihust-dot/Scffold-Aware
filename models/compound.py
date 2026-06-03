from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class CompoundRecord:
    compound_id: str
    smiles: str
    scaffold_id: str


@dataclass
class ScaffoldSet:
    scaffold_id: str
    compounds: List[CompoundRecord]

    @property
    def compound_ids(self) -> List[str]:
        return [c.compound_id for c in self.compounds]

    @property
    def smiles_list(self) -> List[str]:
        return [c.smiles for c in self.compounds]

    def __len__(self) -> int:
        return len(self.compounds)
