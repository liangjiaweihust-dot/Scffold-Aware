from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional, Sequence

import pandas as pd

from scaffold_aware_fishing.config import ScaffoldAwareFishingConfig
from scaffold_aware_fishing.io.drugclip_parser import load_rankings_from_dir, parse_drugclip_csv
from scaffold_aware_fishing.models.compound import ScaffoldSet
from scaffold_aware_fishing.models.drugclip import RankingsMap


def _safe_stem(compound_id: str) -> str:
    return re.sub(r"[^\w\-.]", "_", compound_id)


class DrugCLIPPredictor:
    def __init__(self, config: ScaffoldAwareFishingConfig) -> None:
        self.config = config

    @property
    def output_dir(self) -> Path:
        return Path(self.config.out_dir) / "drugclip"

    def seed_from_dir(self, source_dir: str | Path, compound_ids: Sequence[str]) -> None:
        """Copy existing per-compound DrugCLIP CSVs into out_dir/drugclip (skip if present)."""
        src = Path(source_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        for cid in compound_ids:
            dst = self.output_dir / f"{_safe_stem(cid)}.csv"
            if dst.is_file():
                continue
            for candidate in (src / f"{cid}.csv", src / f"{_safe_stem(cid)}.csv"):
                if candidate.is_file():
                    shutil.copy2(candidate, dst)
                    break

    def predict(self, scaffold: ScaffoldSet, *, force: bool = False) -> RankingsMap:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        ids = scaffold.compound_ids
        if not force and self.config.skip_if_cached:
            if all((self.output_dir / f"{_safe_stem(cid)}.csv").is_file() for cid in ids):
                return load_rankings_from_dir(self.output_dir, ids, top_k=self.config.top_k)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as tf:
            tmp_csv = Path(tf.name)
            pd.DataFrame(
                {"compound_id": ids, "smiles": scaffold.smiles_list}
            ).to_csv(tmp_csv, index=False)

        cmd = [
            self.config.python_bin,
            str(Path(self.config.drugclip_main) / "batch_predict_targets.py"),
            self.config.data_dir,
            "--user-dir",
            str(Path(self.config.drugclip_main) / "unimol"),
            "--path",
            self.config.checkpoint,
            "--task",
            "drugclip",
            "--arch",
            "drugclip",
            "--pocket-dir",
            self.config.pocket_dir,
            "--compounds-csv",
            str(tmp_csv),
            "--id-column",
            "compound_id",
            "--smiles-column",
            "smiles",
            "--output-dir",
            str(self.output_dir),
            "--top-k",
            str(self.config.top_k),
        ]
        if self.config.drugclip_limit:
            cmd.extend(["--limit", str(self.config.drugclip_limit)])

        subprocess.run(cmd, cwd=self.config.drugclip_main, check=True)
        tmp_csv.unlink(missing_ok=True)
        return load_rankings_from_dir(self.output_dir, ids, top_k=self.config.top_k)
