from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from scaffold_aware_fishing.models.cluster import ClusterResult
from scaffold_aware_fishing.models.target import TargetPriorityRow, TargetSpectrumRow


class ResultExporter:
    def __init__(self, out_dir: Path) -> None:
        self.out_dir = Path(out_dir)
        self.tables = self.out_dir / "tables"
        self.tables.mkdir(parents=True, exist_ok=True)

    def write_cluster_cut_report(self, report: Dict[str, Any]) -> Path:
        path = self.out_dir / "clustering" / "cluster_cut_report.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2))
        return path

    def write_assignments(self, result: ClusterResult) -> Path:
        rows = [
            {
                "compound_id": a.compound_id,
                "cluster_id": a.cluster_id,
                "is_outlier": a.is_outlier,
            }
            for a in result.assignments
        ]
        path = self.tables / "cluster_assignments.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
        return path

    def write_landscape(self, df: pd.DataFrame) -> Path:
        path = self.tables / "target_landscape.csv"
        df.to_csv(path, index=False)
        return path

    def write_priority(self, rows: List[TargetPriorityRow]) -> Path:
        recs = []
        for r in rows:
            recs.append(
                {
                    "target": r.target,
                    "tps": r.tps,
                    "type": ";".join(r.types),
                    "cluster_coverage": r.cluster_coverage,
                    "supporting_analogs": r.supporting_analogs,
                    "best_rank": r.best_rank,
                    "mean_rank": r.mean_rank,
                    "best_cluster": r.best_cluster,
                    "warning": ";".join(r.warnings),
                }
            )
        path = self.tables / "target_priority.csv"
        pd.DataFrame(recs).to_csv(path, index=False)
        return path

    def write_spectrum_long(self, rows: List[TargetSpectrumRow]) -> Path:
        path = self.tables / "target_spectrum_long.csv"
        pd.DataFrame([r.__dict__ for r in rows]).to_csv(path, index=False)
        return path

    def write_weight_sensitivity(self, df: pd.DataFrame) -> Path:
        path = self.tables / "weight_sensitivity.csv"
        df.to_csv(path, index=False)
        return path

    def write_promiscuity_metrics(self, df: pd.DataFrame) -> Path:
        path = self.tables / "promiscuity_metrics.csv"
        df.to_csv(path, index=False)
        return path

    def write_run_metadata(self, metadata: Dict[str, Any]) -> Path:
        path = self.out_dir / "run_metadata.json"
        path.write_text(json.dumps(metadata, indent=2))
        return path

    def write_pca_coordinates(self, df: pd.DataFrame) -> Path:
        path = self.tables / "pca_coordinates.csv"
        df.to_csv(path, index=False)
        return path

    def write_pca_coordinates_background(self, df: pd.DataFrame) -> Path:
        path = self.tables / "pca_coordinates_background.csv"
        df.to_csv(path, index=False)
        return path

    def write_narrative_md(
        self,
        *,
        scaffold_id: str,
        priority_rows: List[TargetPriorityRow],
        cluster_result: ClusterResult,
    ) -> Path:
        path = self.out_dir / "fishing_narrative.md"
        by_type: Dict[str, List[str]] = {}
        for r in priority_rows:
            for t in r.types:
                by_type.setdefault(t, []).append(r.target)

        lines = [
            f"# Scaffold_aware_fishing narrative — {scaffold_id}",
            "",
            f"- Compounds: {len(cluster_result.assignments)}",
            f"- Clusters: {len(cluster_result.cluster_ids())}",
            "",
            "## 1. Scaffold-conserved targets",
            "",
            "Stable across multiple structure clusters; may reflect core scaffold-driven binding.",
            "",
        ]
        for t in by_type.get("scaffold-conserved", [])[:15]:
            lines.append(f"- {t}")
        lines.extend(["", "## 2. Cluster-specific targets", ""])
        for t in by_type.get("cluster-specific", [])[:15]:
            lines.append(f"- {t}")
        lines.extend(["", "## 3. Analog-specific targets", ""])
        for t in by_type.get("analog-specific", [])[:15]:
            lines.append(f"- {t}")
        lines.extend(["", "## 4. Promiscuity-associated targets", ""])
        for t in by_type.get("promiscuity-associated", [])[:15]:
            lines.append(f"- {t}")
        path.write_text("\n".join(lines) + "\n")
        return path

    @staticmethod
    def save_matrix(path: Path, mat: np.ndarray, index: List[str], columns: Optional[List[str]] = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if columns is None:
            pd.DataFrame(mat, index=index, columns=index).to_csv(path)
        else:
            pd.DataFrame(mat, index=index, columns=columns).to_csv(path)
