"""Assign Murcko scaffold groups to compound libraries."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from rdkit import Chem

from scaffold_aware_fishing.scaffold.smiles_utils import murcko_scaffold_smiles, parse_smiles


@dataclass
class ScaffoldGroup:
    scaffold_id: str
    murcko_smiles: str
    count: int
    rank: int
    compound_ids: List[str] = field(default_factory=list)


@dataclass
class ScaffoldClassificationResult:
    annotated: pd.DataFrame
    summary: pd.DataFrame
    invalid: pd.DataFrame
    groups: List[ScaffoldGroup]
    out_dir: Path

    @property
    def top_scaffold(self) -> Optional[ScaffoldGroup]:
        return self.groups[0] if self.groups else None


class ScaffoldClassifier:
    """
    Classify compounds by Bemis–Murcko scaffold.

    Output annotated table: compound_id, smiles, scaffold_id (input + one annotation column).
    Summary table sorted by frequency (descending).
    """

    ID_COLUMN_ALIASES = ("compound_id", "id", "name", "compound")
    SMILES_COLUMN_ALIASES = ("smiles", "smile", "canonical_smiles")

    def __init__(
        self,
        *,
        label_prefix: str = "Scaffold",
        min_compounds: int = 1,
        export_per_scaffold: bool = True,
    ) -> None:
        self.label_prefix = label_prefix
        self.min_compounds = min_compounds
        self.export_per_scaffold = export_per_scaffold

    @staticmethod
    def _resolve_column(df: pd.DataFrame, aliases: Tuple[str, ...], label: str) -> str:
        lower = {c.lower(): c for c in df.columns}
        for a in aliases:
            if a in df.columns:
                return a
            if a in lower:
                return lower[a]
        raise ValueError(
            f"Missing {label} column. Expected one of {aliases}. Found: {list(df.columns)}"
        )

    def classify_dataframe(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        id_col = self._resolve_column(df, self.ID_COLUMN_ALIASES, "compound ID")
        smi_col = self._resolve_column(df, self.SMILES_COLUMN_ALIASES, "SMILES")

        rows: List[dict] = []
        for _, row in df.iterrows():
            cid = str(row[id_col]).strip()
            smi = str(row[smi_col]).strip()
            parsed = parse_smiles(cid, smi)
            murcko: Optional[str] = None
            if parsed.canonical_smiles:
                mol = Chem.MolFromSmiles(parsed.canonical_smiles)
                if mol is not None:
                    murcko = murcko_scaffold_smiles(mol)

            rows.append(
                {
                    "compound_id": cid,
                    "smiles": smi,
                    "canonical_smiles": parsed.canonical_smiles or "",
                    "murcko_smiles": murcko or "",
                    "parse_status": parsed.status.value,
                    "parse_note": parsed.message,
                    "scaffold_id": "",
                }
            )

        ann = pd.DataFrame(rows)
        valid = ann[ann["murcko_smiles"] != ""].copy()
        invalid = ann[ann["murcko_smiles"] == ""].copy()
        if len(invalid):
            invalid["scaffold_id"] = "INVALID"

        freq = valid.groupby("murcko_smiles").size().sort_values(ascending=False)
        murcko_to_label: Dict[str, str] = {}
        groups: List[ScaffoldGroup] = []
        rank = 0
        for murcko, count in freq.items():
            if int(count) < self.min_compounds:
                continue
            rank += 1
            label = f"{self.label_prefix}_{rank:02d}"
            murcko_to_label[str(murcko)] = label
            cids = valid.loc[valid["murcko_smiles"] == murcko, "compound_id"].tolist()
            groups.append(
                ScaffoldGroup(
                    scaffold_id=label,
                    murcko_smiles=str(murcko),
                    count=int(count),
                    rank=rank,
                    compound_ids=cids,
                )
            )

        valid["scaffold_id"] = valid["murcko_smiles"].map(murcko_to_label).fillna("UNASSIGNED")
        ann = pd.concat([valid, invalid], ignore_index=True)

        rank_map = {g.scaffold_id: g.rank for g in groups}
        ann["_sort_rank"] = ann["scaffold_id"].map(rank_map).fillna(9999)
        ann = ann.sort_values(["_sort_rank", "compound_id"]).drop(columns=["_sort_rank"])

        summary = pd.DataFrame(
            [
                {
                    "rank": g.rank,
                    "scaffold_id": g.scaffold_id,
                    "murcko_smiles": g.murcko_smiles,
                    "n_compounds": g.count,
                    "example_compound_id": g.compound_ids[0] if g.compound_ids else "",
                }
                for g in groups
            ]
        )

        return ann, summary, invalid

    def classify_csv(
        self,
        input_csv: str | Path,
        out_dir: str | Path,
    ) -> ScaffoldClassificationResult:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        df = pd.read_csv(input_csv)
        ann, summary, invalid = self.classify_dataframe(df)

        slim = ann[["compound_id", "smiles", "scaffold_id"]].copy()
        slim.to_csv(out / "compounds_annotated.csv", index=False)
        ann.to_csv(out / "compounds_annotated_full.csv", index=False)
        summary.to_csv(out / "scaffold_summary.csv", index=False)
        if len(invalid):
            invalid.to_csv(out / "compounds_invalid.csv", index=False)

        groups: List[ScaffoldGroup] = []
        for _, row in summary.iterrows():
            sid = str(row["scaffold_id"])
            cids = ann.loc[ann["scaffold_id"] == sid, "compound_id"].tolist()
            groups.append(
                ScaffoldGroup(
                    scaffold_id=sid,
                    murcko_smiles=str(row["murcko_smiles"]),
                    count=int(row["n_compounds"]),
                    rank=int(row["rank"]),
                    compound_ids=cids,
                )
            )

        if self.export_per_scaffold:
            by_dir = out / "by_scaffold"
            by_dir.mkdir(exist_ok=True)
            for g in groups:
                sub = slim[slim["scaffold_id"] == g.scaffold_id][["compound_id", "smiles", "scaffold_id"]]
                sub.to_csv(by_dir / f"{g.scaffold_id}.csv", index=False)

        return ScaffoldClassificationResult(
            annotated=ann,
            summary=summary,
            invalid=invalid,
            groups=groups,
            out_dir=out,
        )
