from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from scaffold_aware_fishing.models.drugclip import CompoundTargetRanking, DrugCLIPHit, RankingsMap


def _safe_stem(compound_id: str) -> str:
    return re.sub(r"[^\w\-.]", "_", compound_id)


def parse_drugclip_csv(path: Path, *, compound_id: str, top_k: int) -> CompoundTargetRanking:
    df = pd.read_csv(path)
    need = {"rank", "target", "score"}
    if not need.issubset(df.columns):
        raise ValueError(f"{path} must contain {sorted(need)}")
    hits: List[DrugCLIPHit] = []
    for _, row in df.head(top_k).iterrows():
        hits.append(
            DrugCLIPHit(
                rank=int(row["rank"]),
                target=str(row["target"]).strip(),
                score=float(row["score"]),
            )
        )
    return CompoundTargetRanking(compound_id=compound_id, hits=hits)


def load_rankings_from_dir(
    drugclip_dir: Path,
    compound_ids: List[str],
    *,
    top_k: int,
) -> RankingsMap:
    out: RankingsMap = {}
    for cid in compound_ids:
        stem = _safe_stem(cid)
        path = drugclip_dir / f"{stem}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing DrugCLIP result: {path}")
        out[cid] = parse_drugclip_csv(path, compound_id=cid, top_k=top_k)
    return out


def _score_by_target_name(df: pd.DataFrame, names: List[str]) -> float:
    sub = df[df["target"].astype(str).str.lower().isin(n.lower() for n in names)]
    if sub.empty:
        return float("nan")
    return float(sub["score"].max())


def _score_by_gene_symbol(df: pd.DataFrame, genes: List[str]) -> float:
    if "gene_symbol" not in df.columns:
        return float("nan")
    gs = df["gene_symbol"].fillna("").astype(str)
    mask = False
    for g in genes:
        mask = mask | gs.str.contains(g, case=False, regex=False)
    sub = df[mask]
    if sub.empty:
        return float("nan")
    return float(sub["score"].max())


def extract_drugclip_target_score_matrix(
    drugclip_dir: Path,
    compound_ids: List[str],
    target_labels: List[str],
) -> pd.DataFrame:
    """Rows = targets, columns = compounds; values = raw DrugCLIP scores."""
    resolver = {
        "KITH": lambda df: _score_by_target_name(df, ["kith"]),
        "PNPH": lambda df: _score_by_target_name(df, ["pnph"]),
        "NOS1": lambda df: _score_by_target_name(df, ["nos1"]),
        "PHGDH": lambda df: _score_by_target_name(df, ["pdbbind_5nzo", "5nzo"]),
    }
    rows: Dict[str, Dict[str, float]] = {}
    for gene in target_labels:
        fn = resolver.get(gene)
        if fn is None:
            raise KeyError(f"No resolver for target {gene}")
        rows[gene] = {}
        for cid in compound_ids:
            path = drugclip_dir / f"{_safe_stem(cid)}.csv"
            df = pd.read_csv(path)
            rows[gene][cid] = fn(df)
    return pd.DataFrame(rows).T[compound_ids]


def zscore_matrix(mat: pd.DataFrame) -> pd.DataFrame:
    """Global z-score over finite cells (ddof=0)."""
    vals = mat.to_numpy(dtype=float)
    finite = np.isfinite(vals)
    if finite.sum() < 2:
        return mat * float("nan")
    mu = float(vals[finite].mean())
    sd = float(vals[finite].std(ddof=0))
    if sd < 1e-12:
        sd = 1.0
    z = (vals - mu) / sd
    return pd.DataFrame(z, index=mat.index, columns=mat.columns)


def extract_drugclip_target_rank_matrix(
    drugclip_dir: Path,
    compound_ids: List[str],
    target_labels: List[str],
) -> pd.DataFrame:
    """Rows = targets, columns = compounds; values = DrugCLIP rank (NaN if absent)."""
    score_mat = extract_drugclip_target_score_matrix(drugclip_dir, compound_ids, target_labels)
    rank_mat = pd.DataFrame(index=score_mat.index, columns=score_mat.columns, dtype=float)
    resolver = {
        "KITH": ["kith"],
        "PNPH": ["pnph"],
        "NOS1": ["nos1"],
        "PHGDH": ["pdbbind_5nzo", "5nzo"],
    }

    for gene in target_labels:
        names = resolver.get(gene, [gene.lower()])
        for cid in compound_ids:
            df = pd.read_csv(drugclip_dir / f"{_safe_stem(cid)}.csv")
            df["target_l"] = df["target"].astype(str).str.lower()
            sub = df[df["target_l"].isin(n.lower() for n in names)]
            if sub.empty:
                rank_mat.loc[gene, cid] = float("nan")
            else:
                rank_mat.loc[gene, cid] = float(int(sub.iloc[0]["rank"]))
    return rank_mat
