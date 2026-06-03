from __future__ import annotations

from pathlib import Path

import pytest

from scaffold_aware_fishing.io.loader import AnalogLoader


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_load_without_scaffold_raises(tmp_path):
    df_path = EXAMPLES / "demo_pool.csv"
    with pytest.raises(ValueError, match="classify-scaffolds"):
        AnalogLoader.load_csv(df_path)


def test_load_annotated(tmp_path):
    from scaffold_aware_fishing.scaffold import ScaffoldClassifier

    clf = ScaffoldClassifier(export_per_scaffold=True)
    out = tmp_path / "ann"
    clf.classify_csv(EXAMPLES / "demo_pool.csv", out)
    ann = out / "by_scaffold" / "Scaffold_01.csv"
    if not ann.is_file():
        ann = out / "compounds_annotated.csv"
    scaffold = AnalogLoader.load_csv(ann)
    assert len(scaffold) >= 1
    assert scaffold.compound_ids
