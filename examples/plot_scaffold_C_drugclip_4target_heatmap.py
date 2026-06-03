#!/usr/bin/env python3
"""3 compounds × 4 targets DrugCLIP z-score heatmap (Scaffold C trio)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from scaffold_aware_fishing.io.drugclip_parser import extract_drugclip_target_score_matrix, zscore_matrix
from scaffold_aware_fishing.visualization.plots import ScaffoldAwareFishingVisualizer

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "scaffold_aware_fishing/outputs/scaffold_C_real"
DRUGCLIP_DIR = OUT / "drugclip"
FIG_DIR = OUT / "figures"
TABLE_DIR = OUT / "tables"

COMPOUNDS = ["HY-W011209", "HY-B0069", "HY-A0005"]
TARGETS = ["KITH", "PHGDH", "PNPH", "NOS1"]


def main() -> None:
    raw = extract_drugclip_target_score_matrix(DRUGCLIP_DIR, COMPOUNDS, TARGETS)
    z = zscore_matrix(raw)

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    raw.to_csv(TABLE_DIR / "drugclip_3comp_4target_scores_raw.csv")
    z.to_csv(TABLE_DIR / "drugclip_3comp_4target_scores_zscore.csv")

    viz = ScaffoldAwareFishingVisualizer(FIG_DIR)
    main_pdf, leg_pdf = viz.plot_drugclip_target_zscore_heatmap(z)
    print(f"Raw scores:\n{raw.to_string()}\n")
    print(f"Z-score:\n{z.to_string()}\n")
    print(f"Wrote {main_pdf}")
    print(f"Wrote {leg_pdf}")


if __name__ == "__main__":
    main()
