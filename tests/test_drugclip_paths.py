"""Tests for bundled DrugCLIP path resolution."""

from pathlib import Path

from scaffold_aware_fishing.config import ScaffoldAwareFishingConfig
from scaffold_aware_fishing.drugclip_paths import (
    bundled_drugclip_main,
    bundled_drugclip_root,
    default_drugclip_paths,
    drugclip_bundle_present,
)


def test_bundled_paths_under_vendor():
    root = bundled_drugclip_root()
    assert root.name == "drugclip"
    assert "vendor" in root.parts
    main = bundled_drugclip_main()
    assert main.name == "DrugCLIP-main"


def test_default_drugclip_paths_keys():
    paths = default_drugclip_paths()
    assert set(paths) == {
        "python_bin",
        "drugclip_main",
        "checkpoint",
        "pocket_dir",
        "data_dir",
    }
    assert paths["drugclip_main"].endswith("DrugCLIP-main")
    assert paths["checkpoint"].endswith("checkpoint_best.pt")


def test_config_from_yaml_uses_bundled_when_present():
    cfg = ScaffoldAwareFishingConfig()
    paths = default_drugclip_paths()
    for key in ("drugclip_main", "checkpoint", "pocket_dir", "data_dir"):
        assert getattr(cfg, key) == paths[key]

    if drugclip_bundle_present():
        assert Path(cfg.checkpoint).is_file()
        assert (Path(cfg.drugclip_main) / "batch_predict_targets.py").is_file()
