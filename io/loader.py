from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from scaffold_aware_fishing.models.compound import CompoundRecord, ScaffoldSet


class AnalogLoader:
    """Load compound table from CSV for Scaffold-aware Fishing analysis."""

    ID_ALIASES = ("compound_id", "id")
    SMILES_ALIASES = ("smiles", "smile", "canonical_smiles")
    SCAFFOLD_ALIASES = ("scaffold_id", "scaffold", "murcko_group")

    @staticmethod
    def _resolve_col(df: pd.DataFrame, aliases: tuple[str, ...]) -> Optional[str]:
        lower = {c.lower(): c for c in df.columns}
        for a in aliases:
            if a in df.columns:
                return a
            if a in lower:
                return lower[a]
        return None

    @staticmethod
    def load_csv(
        path: str | Path,
        *,
        scaffold_id: Optional[str] = None,
        filter_scaffold: Optional[str] = None,
    ) -> ScaffoldSet:
        """
        Load compounds CSV.

        Required: compound_id (or id) + smiles.
        scaffold_id column optional if ``scaffold_id`` argument is given for all rows.
        Use ``filter_scaffold`` to keep one Murcko group from an annotated pool.
        """
        df = pd.read_csv(path)
        id_col = AnalogLoader._resolve_col(df, AnalogLoader.ID_ALIASES)
        smi_col = AnalogLoader._resolve_col(df, AnalogLoader.SMILES_ALIASES)
        scaf_col = AnalogLoader._resolve_col(df, AnalogLoader.SCAFFOLD_ALIASES)

        if id_col is None:
            raise ValueError(
                f"Missing compound ID column (expected compound_id or id) in {path}"
            )
        if smi_col is None:
            raise ValueError(
                f"Missing SMILES column (expected smiles) in {path}"
            )

        if filter_scaffold and scaf_col:
            df = df[df[scaf_col].astype(str) == str(filter_scaffold)].copy()
            if df.empty:
                raise ValueError(f"No rows with scaffold_id={filter_scaffold!r} in {path}")

        if scaf_col is None and scaffold_id is None:
            raise ValueError(
                "Missing scaffold_id column. Assign scaffolds first:\n"
                "  scaffold_aware_fishing classify-scaffolds --input your_pool.csv --out-dir scaffold_assignments/\n"
                "Then run Scaffold-aware Fishing on compounds_annotated.csv or by_scaffold/Scaffold_XX.csv"
            )

        sid_default = scaffold_id
        if sid_default is None and scaf_col is not None:
            sid_default = str(df[scaf_col].iloc[0])

        records: list[CompoundRecord] = []
        for _, row in df.iterrows():
            cid = str(row[id_col]).strip()
            smi = str(row[smi_col]).strip()
            sid = (
                str(row[scaf_col]).strip()
                if scaf_col is not None and pd.notna(row[scaf_col])
                else str(sid_default)
            )
            records.append(CompoundRecord(compound_id=cid, smiles=smi, scaffold_id=sid))

        if not records:
            raise ValueError(f"No compounds loaded from {path}")

        return ScaffoldSet(scaffold_id=str(sid_default), compounds=records)
