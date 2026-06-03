from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from scaffold_aware_fishing.classification.types import TargetClassifier, TargetPriorityScorer
from scaffold_aware_fishing.clustering.hdbscan import auto_clusterer
from scaffold_aware_fishing.config import ScaffoldAwareFishingConfig
from scaffold_aware_fishing.distance.consensus import ConsensusDistanceBuilder
from scaffold_aware_fishing.drugclip.predictor import DrugCLIPPredictor
from scaffold_aware_fishing.encoders.suite import MultiModalEncoderSuite
from scaffold_aware_fishing.io.exporter import ResultExporter
from scaffold_aware_fishing.io.loader import AnalogLoader
from scaffold_aware_fishing.models.drugclip import RankingsMap
from scaffold_aware_fishing.promiscuity.metrics import compute_analog_promiscuity
from scaffold_aware_fishing.sensitivity.weight_analysis import WeightSensitivityAnalyzer
from scaffold_aware_fishing.spectrum.aggregator import ClusterTargetSpectrumAggregator
from scaffold_aware_fishing.visualization.plots import ScaffoldAwareFishingVisualizer


class ScaffoldAwareFishingPipeline:
    def __init__(self, config: ScaffoldAwareFishingConfig) -> None:
        self.config = config
        self.root = config.ensure_out_dirs()
        self.exporter = ResultExporter(self.root)

    def _load_scaffold(self, input_csv: str | Path, *, filter_scaffold: Optional[str] = None):
        sid = self.config.scaffold_id if self.config.scaffold_id != "scaffold" else None
        scaffold = AnalogLoader.load_csv(
            input_csv,
            scaffold_id=sid,
            filter_scaffold=filter_scaffold,
        )
        self.config.scaffold_id = scaffold.scaffold_id
        return scaffold

    def run(
        self,
        input_csv: str | Path,
        *,
        skip_drugclip: bool = False,
        skip_gneprop: bool = False,
        mock_drugclip: bool = False,
        drugclip_source_dir: str | Path | None = None,
        filter_scaffold: Optional[str] = None,
    ) -> dict:
        scaffold = self._load_scaffold(input_csv, filter_scaffold=filter_scaffold)
        if drugclip_source_dir:
            DrugCLIPPredictor(self.config).seed_from_dir(drugclip_source_dir, scaffold.compound_ids)

        # Step 2-3: embeddings + distance
        enc_suite = MultiModalEncoderSuite(self.config)
        emb_dir = self.root / "embeddings"
        if skip_gneprop:
            bundle = self._encode_without_gneprop(enc_suite, scaffold, emb_dir)
        else:
            bundle = enc_suite.encode_all(scaffold, cache_dir=emb_dir)

        dist_builder = ConsensusDistanceBuilder(self.config)
        dist = dist_builder.build(bundle)
        dist_path = self.root / "distance" / "consensus_distance.csv"
        ResultExporter.save_matrix(dist_path, dist, scaffold.compound_ids)

        # Step 4: clustering
        clusterer = auto_clusterer(self.config, len(scaffold))
        cluster_result = clusterer.fit(dist, scaffold.compound_ids)
        self.exporter.write_cluster_cut_report(cluster_result.cut_report)
        self.exporter.write_assignments(cluster_result)
        np.save(self.root / "clustering" / "consensus_distance.npy", dist)

        # Step 1: DrugCLIP
        drugclip_mode = "mock" if mock_drugclip else ("cached" if skip_drugclip else "drugclip")
        if mock_drugclip:
            rankings = self._mock_rankings(scaffold)
        elif skip_drugclip:
            from scaffold_aware_fishing.io.drugclip_parser import load_rankings_from_dir
            rankings = load_rankings_from_dir(
                self.root / "drugclip", scaffold.compound_ids, top_k=self.config.top_k
            )
        else:
            rankings = DrugCLIPPredictor(self.config).predict(scaffold)
            drugclip_mode = "drugclip"

        self.exporter.write_run_metadata(
            {
                "drugclip_mode": drugclip_mode,
                "mock_drugclip": mock_drugclip,
                "note": (
                    "Target names are synthetic TARGET_xxx placeholders when mock_drugclip=true. "
                    "Use real DrugCLIP (omit --mock-drugclip) for pocket/gene names like kith, PNPH."
                    if mock_drugclip
                    else "Target names come from DrugCLIP CSV 'target' column."
                ),
                "n_compounds": len(scaffold),
                "top_k": self.config.top_k,
            }
        )

        # Step 5-8: spectrum, classify, TPS
        agg = ClusterTargetSpectrumAggregator(self.config)
        spec_rows, landscape = agg.aggregate(rankings, cluster_result)
        self.exporter.write_spectrum_long(spec_rows)
        self.exporter.write_landscape(landscape)

        prom = compute_analog_promiscuity(rankings, percentile=self.config.promiscuity_percentile)
        prom_df = pd.DataFrame([p.__dict__ for p in prom.values()])
        self.exporter.write_promiscuity_metrics(prom_df)

        classifier = TargetClassifier(self.config)
        type_map = classifier.classify(landscape, rankings, cluster_result, prom)
        scorer = TargetPriorityScorer(self.config)
        priority = scorer.score(landscape, type_map, rankings)

        sens = WeightSensitivityAnalyzer(self.config).run(
            rankings, cluster_result, default_landscape=landscape, default_priority=priority
        )
        self.exporter.write_weight_sensitivity(sens)
        self.exporter.write_priority(priority)
        self.exporter.write_narrative_md(
            scaffold_id=scaffold.scaffold_id,
            priority_rows=priority,
            cluster_result=cluster_result,
        )

        # Step 9: figures
        viz = ScaffoldAwareFishingVisualizer(self.root / "figures")
        cluster_labels = {a.compound_id: a.cluster_id for a in cluster_result.assignments}

        bundle_pca_fit, cluster_labels_pca = self._pca_background_bundle(
            enc_suite, skip_gneprop=skip_gneprop, subset_ids=scaffold.compound_ids
        )
        if bundle_pca_fit is None:
            bundle_pca_fit = bundle
            cluster_labels_pca = cluster_labels

        pca_fig, pca_legend, pca_df, pca_all_df = viz.plot_cluster_pca(
            bundle_pca_fit,
            scaffold.compound_ids,
            cluster_labels_pca,
            config=self.config,
        )
        self.exporter.write_pca_coordinates(pca_df)
        if len(pca_all_df) > len(pca_df):
            self.exporter.write_pca_coordinates_background(pca_all_df)
        figs = [
            *viz.plot_consensus_heatmap(dist, scaffold.compound_ids, cluster_labels),
            pca_fig,
            pca_legend,
            viz.plot_landscape_heatmap(landscape),
            viz.plot_type_distribution(type_map),
            viz.plot_target_network(landscape),
            viz.plot_weight_sensitivity(sens),
        ]

        return {
            "n_compounds": len(scaffold),
            "n_clusters": len(cluster_result.cluster_ids()),
            "figures": [str(p) for p in figs],
            "out_dir": str(self.root),
        }

    def encode_only(
        self, input_csv: str | Path, *, skip_gneprop: bool = False, filter_scaffold: Optional[str] = None
    ) -> Path:
        scaffold = self._load_scaffold(input_csv, filter_scaffold=filter_scaffold)
        enc_suite = MultiModalEncoderSuite(self.config)
        emb_dir = self.root / "embeddings"
        if skip_gneprop:
            self._encode_without_gneprop(enc_suite, scaffold, emb_dir)
        else:
            enc_suite.encode_all(scaffold, cache_dir=emb_dir)
        return emb_dir

    def cluster_only(
        self, input_csv: str | Path, *, skip_gneprop: bool = False, filter_scaffold: Optional[str] = None
    ) -> dict:
        scaffold = self._load_scaffold(input_csv, filter_scaffold=filter_scaffold)
        enc_suite = MultiModalEncoderSuite(self.config)
        emb_dir = self.root / "embeddings"
        if skip_gneprop:
            bundle = self._encode_without_gneprop(enc_suite, scaffold, emb_dir)
        else:
            bundle = enc_suite.encode_all(scaffold, cache_dir=emb_dir)
        dist = ConsensusDistanceBuilder(self.config).build(bundle)
        cluster_result = auto_clusterer(self.config, len(scaffold)).fit(dist, scaffold.compound_ids)
        self.exporter.write_cluster_cut_report(cluster_result.cut_report)
        cluster_labels = {a.compound_id: a.cluster_id for a in cluster_result.assignments}
        viz = ScaffoldAwareFishingVisualizer(self.root / "figures")
        viz.plot_consensus_heatmap(dist, scaffold.compound_ids, cluster_labels)
        bundle_pca_fit, cluster_labels_pca = self._pca_background_bundle(
            enc_suite, skip_gneprop=skip_gneprop, subset_ids=scaffold.compound_ids
        )
        if bundle_pca_fit is None:
            bundle_pca_fit = bundle
            cluster_labels_pca = cluster_labels
        _, _, pca_df, pca_all_df = viz.plot_cluster_pca(
            bundle_pca_fit,
            scaffold.compound_ids,
            cluster_labels_pca,
            config=self.config,
        )
        self.exporter.write_pca_coordinates(pca_df)
        if len(pca_all_df) > len(pca_df):
            self.exporter.write_pca_coordinates_background(pca_all_df)
        return cluster_result.cut_report

    def _pca_background_bundle(self, enc_suite, *, skip_gneprop: bool, subset_ids: list):
        """Encode full background set for PCA; return cluster labels from n=17 clustering."""
        if not self.config.pca_background_csv:
            return None, {}
        bg_scaffold = AnalogLoader.load_csv(
            self.config.pca_background_csv, scaffold_id=self.config.scaffold_id
        )
        if len(bg_scaffold.compound_ids) <= len(subset_ids):
            return None, {}

        bg_emb_dir = self.root / "embeddings_pca_background"
        bg_emb_dir.mkdir(parents=True, exist_ok=True)
        if skip_gneprop:
            bundle_bg = self._encode_without_gneprop(enc_suite, bg_scaffold, bg_emb_dir)
        else:
            bundle_bg = enc_suite.encode_all(bg_scaffold, cache_dir=bg_emb_dir)

        dist_bg = ConsensusDistanceBuilder(self.config).build(bundle_bg)
        n_bg = len(bg_scaffold.compound_ids)
        if n_bg >= 4:
            cfg_pca = replace(self.config, cut_method="fixed_k", fixed_k=3)
            cluster_bg = auto_clusterer(cfg_pca, n_bg).fit(dist_bg, bg_scaffold.compound_ids)
        else:
            cluster_bg = auto_clusterer(self.config, n_bg).fit(dist_bg, bg_scaffold.compound_ids)
        labels = {a.compound_id: a.cluster_id for a in cluster_bg.assignments}
        return bundle_bg, labels

    def drugclip_only(self, input_csv: str | Path, *, filter_scaffold: Optional[str] = None) -> RankingsMap:
        scaffold = self._load_scaffold(input_csv, filter_scaffold=filter_scaffold)
        return DrugCLIPPredictor(self.config).predict(scaffold)

    def _encode_without_gneprop(self, enc_suite, scaffold, emb_dir):
        from scaffold_aware_fishing.models.embeddings import EmbeddingBundle
        morgan = enc_suite.morgan.encode(scaffold.smiles_list)
        chemberta = enc_suite.chemberta.encode(scaffold.smiles_list)
        gneprop = np.zeros((len(scaffold), chemberta.shape[1]), dtype=np.float64)
        valid = np.zeros(len(scaffold), dtype=bool)
        np.save(emb_dir / "morgan.npy", morgan)
        np.save(emb_dir / "chemberta.npy", chemberta)
        np.save(emb_dir / "gneprop.npy", gneprop)
        np.save(emb_dir / "gneprop_valid.npy", valid)
        (emb_dir / "compound_ids.txt").write_text("\n".join(scaffold.compound_ids))
        return EmbeddingBundle(scaffold.compound_ids, morgan, chemberta, gneprop, valid)

    @staticmethod
    def _mock_rankings(scaffold) -> RankingsMap:
        """Synthetic DrugCLIP for offline testing."""
        from scaffold_aware_fishing.models.drugclip import CompoundTargetRanking, DrugCLIPHit
        import hashlib

        targets = [f"TARGET_{i:03d}" for i in range(1, 51)]
        out = {}
        for cid in scaffold.compound_ids:
            h = int(hashlib.md5(cid.encode()).hexdigest()[:8], 16)
            hits = []
            for r, t in enumerate(targets, start=1):
                score = 0.5 + 0.49 * ((h + r * 17) % 100) / 100.0
                hits.append(DrugCLIPHit(rank=r, target=t, score=score))
            hits.sort(key=lambda x: -x.score)
            hits = [
                DrugCLIPHit(rank=i, target=h.target, score=h.score)
                for i, h in enumerate(hits, start=1)
            ]
            out[cid] = CompoundTargetRanking(compound_id=cid, hits=hits[:100])
        return out
