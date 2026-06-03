"""Resolve bundled DrugCLIP paths (vendor/drugclip/)."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Optional


def repo_root() -> Path:
    return Path(__file__).resolve().parent


def bundled_drugclip_root() -> Path:
    return repo_root() / "vendor" / "drugclip"


def bundled_drugclip_main() -> Path:
    return bundled_drugclip_root() / "DrugCLIP-main"


def bundled_checkpoint() -> Path:
    return bundled_drugclip_root() / "checkpoint_best.pt"


def bundled_pocket_dir() -> Path:
    return bundled_drugclip_root() / "all_pockets"


def bundled_data_dir() -> Path:
    return bundled_drugclip_main() / "data"


def drugclip_bundle_present() -> bool:
    main = bundled_drugclip_main()
    return (
        (main / "batch_predict_targets.py").is_file()
        and bundled_checkpoint().is_file()
        and bundled_pocket_dir().is_dir()
        and bundled_data_dir().is_dir()
    )


def resolve_drugclip_python(explicit: str = "") -> str:
    """Python interpreter for the DrugCLIP conda env."""
    if explicit:
        return explicit
    env = os.environ.get("SAF_DRUGCLIP_PYTHON", "").strip()
    if env:
        return env
    for candidate in (
        os.environ.get("CONDA_PREFIX", ""),
        os.path.expanduser("~/miniconda3/envs/drugclip"),
        os.path.expanduser("~/anaconda3/envs/drugclip"),
        "/spshared/apps/miniconda3/envs/drugclip",
    ):
        if not candidate:
            continue
        py = Path(candidate) / "bin" / "python"
        if py.is_file():
            return str(py)
    found = shutil.which("python3") or shutil.which("python")
    return found or "python3"


def default_drugclip_paths() -> dict[str, str]:
    """Bundled layout under vendor/drugclip/ (same as our production setup)."""
    root = bundled_drugclip_root()
    main = bundled_drugclip_main()
    return {
        "python_bin": resolve_drugclip_python(),
        "drugclip_main": str(main),
        "checkpoint": str(root / "checkpoint_best.pt"),
        "pocket_dir": str(root / "all_pockets"),
        "data_dir": str(main / "data"),
    }


def apply_bundled_drugclip_defaults(cfg: object, *, override_existing: bool = False) -> None:
    """Set DrugCLIP path fields on a ScaffoldAwareFishingConfig instance."""
    if not drugclip_bundle_present():
        return
    defaults = default_drugclip_paths()
    for key, value in defaults.items():
        if override_existing or not getattr(cfg, key, None):
            setattr(cfg, key, value)
            continue
        current = getattr(cfg, key, "")
        if isinstance(current, str) and (
            current.startswith("/data/soft/DRUGCLIP")
            or "/path/to/" in current
            or current == ""
        ):
            setattr(cfg, key, value)
