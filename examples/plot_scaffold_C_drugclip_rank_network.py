#!/usr/bin/env python3
"""Scaffold C trio: DrugCLIP rank bipartite network (compounds top, targets bottom)."""

from __future__ import annotations

from pathlib import Path

from scaffold_aware_fishing.io.drugclip_parser import extract_drugclip_target_rank_matrix
from scaffold_aware_fishing.visualization.plots import ScaffoldAwareFishingVisualizer

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "scaffold_aware_fishing/outputs/scaffold_C_real"
DRUGCLIP_DIR = OUT / "drugclip"
FIG_DIR = OUT / "figures"
TABLE_DIR = OUT / "tables"

COMPOUNDS = ["HY-W011209", "HY-B0069", "HY-A0005"]
TARGETS = ["KITH", "PHGDH", "PNPH", "NOS1"]


def main() -> None:
    ranks = extract_drugclip_target_rank_matrix(DRUGCLIP_DIR, COMPOUNDS, TARGETS)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    ranks.to_csv(TABLE_DIR / "drugclip_3comp_4target_ranks.csv")

    viz = ScaffoldAwareFishingVisualizer(FIG_DIR)
    main_pdf, leg_pdf = viz.plot_drugclip_rank_bipartite_network(ranks, COMPOUNDS)
    print(ranks.to_string())
    print(f"\nWrote {main_pdf}")
    print(f"Wrote {leg_pdf}")


if __name__ == "__main__":
    main()
