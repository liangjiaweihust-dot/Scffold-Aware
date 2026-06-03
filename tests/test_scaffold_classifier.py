from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from scaffold_aware_fishing.scaffold import ScaffoldClassifier


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_classify_demo_pool(tmp_path):
    clf = ScaffoldClassifier(export_per_scaffold=True)
    result = clf.classify_csv(EXAMPLES / "demo_pool.csv", tmp_path)

    slim = pd.read_csv(tmp_path / "compounds_annotated.csv")
    assert list(slim.columns) == ["compound_id", "smiles", "scaffold_id"]
    assert len(slim) == 13

    summary = pd.read_csv(tmp_path / "scaffold_summary.csv")
    assert "rank" in summary.columns
    assert "n_compounds" in summary.columns
    assert summary.iloc[0]["n_compounds"] >= summary.iloc[-1]["n_compounds"]

    assert (tmp_path / "by_scaffold").is_dir()
    assert len(result.groups) >= 2

    invalid = pd.read_csv(tmp_path / "compounds_invalid.csv")
    assert "INVALID" in set(invalid["scaffold_id"])


def test_classify_missing_smiles_column(tmp_path):
    df = pd.DataFrame({"compound_id": ["A"], "smi": ["CCO"]})
    path = tmp_path / "bad.csv"
    df.to_csv(path, index=False)
    clf = ScaffoldClassifier()
    with pytest.raises(ValueError, match="SMILES"):
        clf.classify_csv(path, tmp_path / "out")
