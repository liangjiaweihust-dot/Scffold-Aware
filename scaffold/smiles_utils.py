"""SMILES parsing, sanitization, and Murcko scaffold extraction."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple

from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")


class SmilesParseStatus(str, Enum):
    OK = "ok"
    CANONICALIZED = "canonicalized"
    LARGEST_FRAGMENT = "largest_fragment"
    UNSANITIZED = "unsanitized"
    INVALID = "invalid"


@dataclass(frozen=True)
class SmilesParseResult:
    compound_id: str
    input_smiles: str
    canonical_smiles: Optional[str]
    status: SmilesParseStatus
    message: str = ""


def _mol_from_smiles_relaxed(smiles: str) -> Tuple[Optional[Chem.Mol], SmilesParseStatus, str]:
    """Try several strategies for non-standard SMILES."""
    raw = (smiles or "").strip()
    if not raw:
        return None, SmilesParseStatus.INVALID, "empty SMILES"

    mol = Chem.MolFromSmiles(raw)
    if mol is not None:
        try:
            canon = Chem.MolToSmiles(mol, canonical=True)
            status = SmilesParseStatus.CANONICALIZED if canon != raw else SmilesParseStatus.OK
            return Chem.MolFromSmiles(canon), status, ""
        except Exception as exc:
            return mol, SmilesParseStatus.OK, str(exc)

    if "." in raw:
        frags = raw.split(".")
        best_mol = None
        best_n = -1
        for frag in frags:
            m = Chem.MolFromSmiles(frag.strip())
            if m is not None and m.GetNumHeavyAtoms() > best_n:
                best_n = m.GetNumHeavyAtoms()
                best_mol = m
        if best_mol is not None:
            return best_mol, SmilesParseStatus.LARGEST_FRAGMENT, "used largest fragment after '.' split"

    mol = Chem.MolFromSmiles(raw, sanitize=False)
    if mol is not None:
        try:
            Chem.SanitizeMol(mol)
            return mol, SmilesParseStatus.UNSANITIZED, "parsed with sanitize=False then SanitizeMol"
        except Exception as exc:
            return None, SmilesParseStatus.INVALID, f"sanitize failed: {exc}"

    return None, SmilesParseStatus.INVALID, "MolFromSmiles returned None"


def parse_smiles(compound_id: str, smiles: str) -> SmilesParseResult:
    mol, status, msg = _mol_from_smiles_relaxed(smiles)
    if mol is None:
        return SmilesParseResult(compound_id, smiles, None, status, msg)
    try:
        canon = Chem.MolToSmiles(mol, canonical=True)
    except Exception as exc:
        return SmilesParseResult(compound_id, smiles, None, SmilesParseStatus.INVALID, str(exc))
    return SmilesParseResult(compound_id, smiles, canon, status, msg)


def murcko_scaffold_smiles(mol: Chem.Mol) -> Optional[str]:
    """Bemis–Murcko scaffold as canonical SMILES."""
    try:
        scaff = MurckoScaffold.GetScaffoldForMol(mol)
        if scaff is None or scaff.GetNumAtoms() == 0:
            return None
        return Chem.MolToSmiles(scaff, canonical=True)
    except Exception:
        return None
