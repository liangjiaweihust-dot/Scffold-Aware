from __future__ import annotations

import pytest

from scaffold_aware_fishing.scaffold.smiles_utils import SmilesParseStatus, parse_smiles, murcko_scaffold_smiles
from rdkit import Chem


def test_parse_standard_smiles():
    r = parse_smiles("A", "CCO")
    assert r.status in (SmilesParseStatus.OK, SmilesParseStatus.CANONICALIZED)
    assert r.canonical_smiles == "CCO"


def test_parse_salt_takes_largest_fragment():
    r = parse_smiles("B", "CC(=O)Oc1ccccc1C(=O)O.Cl")
    assert r.canonical_smiles is not None
    assert r.status in (SmilesParseStatus.OK, SmilesParseStatus.LARGEST_FRAGMENT)


def test_parse_invalid():
    r = parse_smiles("C", "not_a_smiles")
    assert r.status == SmilesParseStatus.INVALID
    assert r.canonical_smiles is None


def test_murcko_aspirin_family():
    mol = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)OC")
    scaff = murcko_scaffold_smiles(mol)
    assert scaff is not None
    mol2 = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)N")
    assert murcko_scaffold_smiles(mol2) == scaff
