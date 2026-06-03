#!/usr/bin/env python3
"""Scaffold-aware Fishing CLI — scaffold classification + target spectrum pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from scaffold_aware_fishing.config import ScaffoldAwareFishingConfig
from scaffold_aware_fishing.pipeline.core import ScaffoldAwareFishingPipeline
from scaffold_aware_fishing.scaffold import ScaffoldClassifier


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Scaffold-aware Fishing — Murcko scaffold assignment + analog target spectrum decoder",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Quick start:
  # Step 1: assign Murcko scaffolds (only need compound_id + smiles)
  scaffold_aware_fishing classify-scaffolds --input compounds.csv --out-dir scaffold_assignments

  # Step 2: run analysis on the largest scaffold group
  scaffold_aware_fishing run --input scaffold_assignments/by_scaffold/Scaffold_01.csv \\
    --out-dir results/Scaffold_01 --skip-drugclip --mock-drugclip

See README.md for full install and DrugCLIP setup.
""",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_cls = sub.add_parser(
        "classify-scaffolds",
        help="Assign Bemis–Murcko scaffold groups (Step 1)",
    )
    p_cls.add_argument("--input", type=str, required=True, help="CSV with compound_id + smiles")
    p_cls.add_argument("--out-dir", type=str, required=True, help="Output directory")
    p_cls.add_argument("--label-prefix", type=str, default="Scaffold", help="Scaffold label prefix")
    p_cls.add_argument("--min-compounds", type=int, default=1, help="Min compounds per scaffold")
    p_cls.add_argument(
        "--no-split",
        action="store_true",
        help="Do not write by_scaffold/*.csv per group",
    )

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--config", type=str, default="", help="YAML config path (optional)")
        p.add_argument("--input", type=str, required=True, help="Annotated or per-scaffold CSV")
        p.add_argument("--out-dir", type=str, default="", help="Output directory")
        p.add_argument("--scaffold-id", type=str, default="", help="Scaffold series label for outputs")
        p.add_argument(
            "--filter-scaffold",
            type=str,
            default="",
            help="If input is full annotated pool, keep only this scaffold_id",
        )
        p.add_argument("--top-k", type=int, default=100, help="DrugCLIP top-K hits")
        p.add_argument("--skip-gneprop", action="store_true", help="Morgan+ChemBERTa only")

    p_run = sub.add_parser("run", help="Full Scaffold-aware Fishing pipeline (Step 2)")
    add_common(p_run)
    p_run.add_argument("--skip-drugclip", action="store_true", help="Use cached drugclip/*.csv")
    p_run.add_argument(
        "--mock-drugclip",
        action="store_true",
        help="Synthetic DrugCLIP (testing only — not real pocket names)",
    )
    p_run.add_argument(
        "--drugclip-source-dir",
        type=str,
        default="",
        help="Copy existing DrugCLIP CSVs before predict",
    )
    p_run.add_argument("--drugclip-limit", type=int, default=None)
    p_run.add_argument(
        "--pca-background",
        type=str,
        default=None,
        help="Larger analog CSV to fit PCA background",
    )

    p_enc = sub.add_parser("encode-only", help="Compute embeddings only")
    add_common(p_enc)

    p_clu = sub.add_parser("cluster-only", help="Embeddings + clustering + Fig1")
    add_common(p_clu)

    p_dc = sub.add_parser("drugclip-only", help="DrugCLIP batch prediction only")
    add_common(p_dc)
    p_dc.add_argument("--drugclip-limit", type=int, default=None)

    args = ap.parse_args(argv)

    if args.command == "classify-scaffolds":
        clf = ScaffoldClassifier(
            label_prefix=args.label_prefix,
            min_compounds=args.min_compounds,
            export_per_scaffold=not args.no_split,
        )
        result = clf.classify_csv(args.input, args.out_dir)
        print(f"Wrote annotated table: {result.out_dir / 'compounds_annotated.csv'}")
        print(f"Wrote scaffold summary: {result.out_dir / 'scaffold_summary.csv'}")
        if result.groups:
            top = result.groups[0]
            print(
                f"Top scaffold: {top.scaffold_id} (n={top.count}) — "
                f"run Scaffold-aware Fishing on {result.out_dir / 'by_scaffold' / (top.scaffold_id + '.csv')}"
            )
        if len(result.invalid):
            print(f"Warning: {len(result.invalid)} compounds could not be parsed (see compounds_invalid.csv)")
        return 0

    if args.config:
        cfg = ScaffoldAwareFishingConfig.from_yaml(args.config)
    else:
        cfg = ScaffoldAwareFishingConfig()

    if args.out_dir:
        cfg.out_dir = args.out_dir
    if args.scaffold_id:
        cfg.scaffold_id = args.scaffold_id
    if args.top_k:
        cfg.top_k = args.top_k
    if getattr(args, "drugclip_limit", None):
        cfg.drugclip_limit = args.drugclip_limit
    if getattr(args, "pca_background", None) is not None:
        cfg.pca_background_csv = args.pca_background

    pipe = ScaffoldAwareFishingPipeline(cfg)
    filter_scaf = getattr(args, "filter_scaffold", "") or None

    if args.command == "run":
        result = pipe.run(
            args.input,
            skip_drugclip=args.skip_drugclip,
            skip_gneprop=args.skip_gneprop,
            mock_drugclip=args.mock_drugclip,
            drugclip_source_dir=args.drugclip_source_dir or None,
            filter_scaffold=filter_scaf,
        )
        print(f"Scaffold-aware Fishing complete: {result}")
        return 0
    if args.command == "encode-only":
        path = pipe.encode_only(args.input, skip_gneprop=args.skip_gneprop, filter_scaffold=filter_scaf)
        print(f"Embeddings: {path}")
        return 0
    if args.command == "cluster-only":
        report = pipe.cluster_only(args.input, skip_gneprop=args.skip_gneprop, filter_scaffold=filter_scaf)
        print(f"Cluster report: {report}")
        return 0
    if args.command == "drugclip-only":
        rankings = pipe.drugclip_only(args.input, filter_scaffold=filter_scaf)
        print(f"DrugCLIP rankings for {len(rankings)} compounds")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
