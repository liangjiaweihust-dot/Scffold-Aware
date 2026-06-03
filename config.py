#!/usr/bin/env python3
"""Scaffold_aware_fishing configuration."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from scaffold_aware_fishing.drugclip_paths import (
    apply_bundled_drugclip_defaults,
    default_drugclip_paths,
    drugclip_bundle_present,
    resolve_drugclip_python,
)

try:
    import yaml
except ImportError:
    yaml = None  # type: ignore


@dataclass
class CTSWeights:
    alpha: float = 0.4
    beta: float = 0.3
    gamma: float = 0.2
    delta: float = 0.1
    name: str = "default"

    def as_tuple(self) -> Tuple[float, float, float, float]:
        return (self.alpha, self.beta, self.gamma, self.delta)


@dataclass
class TPSWeights:
    w_coverage: float = 0.35
    w_best_cts: float = 0.25
    w_mean_cts: float = 0.20
    w_rank_stability: float = 0.10
    w_promiscuity_penalty: float = 0.10
    name: str = "default"

    def as_dict(self) -> Dict[str, float]:
        return {
            "coverage": self.w_coverage,
            "best_cts": self.w_best_cts,
            "mean_cts": self.w_mean_cts,
            "rank_stability": self.w_rank_stability,
            "promiscuity_penalty": self.w_promiscuity_penalty,
        }


def default_cts_presets() -> List[CTSWeights]:
    return [
        CTSWeights(0.4, 0.3, 0.2, 0.1, "default"),
        CTSWeights(0.6, 0.2, 0.1, 0.1, "recurrence_heavy"),
        CTSWeights(0.2, 0.5, 0.2, 0.1, "rank_heavy"),
        CTSWeights(0.2, 0.2, 0.5, 0.1, "score_heavy"),
        CTSWeights(0.25, 0.25, 0.25, 0.25, "balanced"),
    ]


def default_tps_presets() -> List[TPSWeights]:
    return [
        TPSWeights(0.35, 0.25, 0.20, 0.10, 0.10, "default"),
        TPSWeights(0.55, 0.20, 0.15, 0.05, 0.05, "coverage_heavy"),
        TPSWeights(0.20, 0.40, 0.25, 0.10, 0.05, "cts_heavy"),
        TPSWeights(0.25, 0.20, 0.20, 0.25, 0.10, "stability_heavy"),
    ]


@dataclass
class ScaffoldAwareFishingConfig:
    # DrugCLIP — defaults point at bundled vendor/drugclip/ when present
    python_bin: str = field(default_factory=resolve_drugclip_python)
    drugclip_main: str = field(default_factory=lambda: default_drugclip_paths()["drugclip_main"])
    checkpoint: str = field(default_factory=lambda: default_drugclip_paths()["checkpoint"])
    pocket_dir: str = field(default_factory=lambda: default_drugclip_paths()["pocket_dir"])
    data_dir: str = field(default_factory=lambda: default_drugclip_paths()["data_dir"])
    top_k: int = 100
    drugclip_limit: Optional[int] = None

    # Encoders
    morgan_radius: int = 2
    morgan_bits: int = 2048
    chemberta_model: str = "DeepChem/ChemBERTa-77M-MLM"
    chemberta_batch_size: int = 32
    chemberta_max_length: int = 512
    chemberta_device: str = ""
    gneprop_root: str = "/data/soft/gneprop"
    gneprop_conda_env: str = "gneprop"
    gneprop_use_conda_run: bool = True

    # Distance fusion
    w_morgan: float = 1.0 / 3.0
    w_chemberta: float = 1.0 / 3.0
    w_gneprop: float = 1.0 / 3.0
    dist_norm: str = "minmax"  # minmax | zscore

    # Clustering
    cluster_method: str = "auto"  # auto | hierarchical | hdbscan
    linkage: str = "average"
    cut_method: str = "silhouette"  # silhouette | gap | fixed_threshold | fixed_k
    consensus_distance_threshold: float = 0.35
    fixed_k: Optional[int] = None
    gap_bootstrap: int = 20
    hdbscan_min_cluster_size: Optional[int] = None

    # CTS / TPS
    cts: CTSWeights = field(default_factory=CTSWeights)
    tps: TPSWeights = field(default_factory=TPSWeights)
    cts_presets: List[CTSWeights] = field(default_factory=default_cts_presets)
    tps_presets: List[TPSWeights] = field(default_factory=default_tps_presets)

    # Classification thresholds
    cluster_coverage_thresh: float = 0.6
    specificity_thresh: float = 0.6
    spearman_thresh: float = 0.6
    cts_top_quantile: float = 0.75
    promiscuity_percentile: float = 0.75
    promiscuity_target_percentile: float = 0.80
    promiscuity_analog_fraction: float = 0.50

    # I/O
    out_dir: str = "scaffold_aware_fishing/outputs/run"
    scaffold_id: str = "scaffold"
    skip_if_cached: bool = True
    random_state: int = 42
    pca_background_csv: Optional[str] = None  # fit PCA on this larger set; plot only --input compounds

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ScaffoldAwareFishingConfig":
        path = Path(path)
        raw = yaml.safe_load(path.read_text()) if yaml else json.loads(path.read_text())
        return cls.from_dict(raw or {})

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "ScaffoldAwareFishingConfig":
        cfg = cls()
        flat = dict(raw)
        if "cts" in flat and isinstance(flat["cts"], dict):
            cfg.cts = CTSWeights(**{k: v for k, v in flat.pop("cts").items() if k in ("alpha", "beta", "gamma", "delta", "name")})
        if "tps" in flat and isinstance(flat["tps"], dict):
            tps_d = flat.pop("tps")
            cfg.tps = TPSWeights(
                **{k: v for k, v in tps_d.items() if k in TPSWeights.__dataclass_fields__}
            )
        for f in fields(cls):
            if f.name in ("cts", "tps", "cts_presets", "tps_presets"):
                continue
            if f.name in flat:
                setattr(cfg, f.name, flat[f.name])
        apply_bundled_drugclip_defaults(cfg)
        return cfg

    def ensure_out_dirs(self) -> Path:
        root = Path(self.out_dir)
        for sub in ("embeddings", "distance", "clustering", "drugclip", "spectrum", "figures", "tables"):
            (root / sub).mkdir(parents=True, exist_ok=True)
        return root
