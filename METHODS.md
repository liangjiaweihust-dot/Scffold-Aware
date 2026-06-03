# Methods — Scaffold_aware_fishing

**Scaffold_aware_fishing** decodes **cluster-level target spectra** for scaffold analog series: multi-modal embeddings → consensus clustering → DrugCLIP Top-K predictions → **Cluster Target Spectrum (CTS)** → target typing and **Target Priority Score (TPS)**.

This document matches the implementation in this repository and can be adapted for a paper Methods section.

> Chinese version: [METHODS_zh.md](METHODS_zh.md)

---

## 1. Workflow overview

### Step 0 (optional): Murcko scaffold assignment

`classify-scaffolds` groups compounds by Bemis–Murcko scaffold when `scaffold_id` is unknown. Output: `compound_id`, `smiles`, `scaffold_id`.

### Step 1–2: Main pipeline (`run`)

```
Input CSV (compound_id, SMILES, scaffold_id)
  → Multi-modal embeddings (Morgan + ChemBERTa + GNEprop)
  → Consensus distance matrix
  → Clustering (hierarchical / HDBSCAN + automatic cut)
  → DrugCLIP target prediction (Top-K per compound)
  → CTS aggregation → target × cluster landscape
  → Promiscuity metrics
  → Six-type target classification + TPS ranking
  → Weight sensitivity analysis
  → Standard figures and tables
```

**Note:** Analysis clustering uses the `--input` subset. **Fig1b PCA** can fit on a larger background set (`pca_background_csv`) with fixed k=3 for visualization only.

---

## 2. Multi-modal encodings

| Modality | Method | Default |
|----------|--------|---------|
| Morgan | RDKit Morgan fingerprint, Tanimoto distance | radius=2, 2048 bits |
| ChemBERTa | `DeepChem/ChemBERTa-77M-MLM`, [CLS] token | dim=384 |
| GNEprop | Graph NN via optional `gneprop` conda env | optional; `--skip-gneprop` |

**Consensus distance:** each modality matrix is min-max normalized, then fused with equal weights (1/3 each by default):

\[
D = w_M \tilde{d}_M + w_C \tilde{d}_C + w_G \tilde{d}_G
\]

Invalid GNEprop rows use the mean of Morgan and ChemBERTa distances for that pair.

---

## 3. Clustering

- **n < 50:** average-linkage hierarchical clustering on precomputed distances
- **n ≥ 50:** HDBSCAN (precomputed metric)
- **Default cut:** silhouette score over k ∈ {2, …, min(8, n/2)}; if n < 4, k=1
- Alternatives: gap statistic, fixed distance threshold, fixed k

---

## 4. DrugCLIP

Bundled under `vendor/drugclip/` (same layout as our production server):

| Asset | Path |
|-------|------|
| Source + batch script | `vendor/drugclip/DrugCLIP-main/` |
| Weights | `vendor/drugclip/checkpoint_best.pt` (~1.2 GB) |
| Pocket library | `vendor/drugclip/all_pockets/` (~19,560 targets) |

Batch command (invoked by `DrugCLIPPredictor`):

```bash
{python_bin} batch_predict_targets.py {data_dir} \
  --user-dir ./unimol --path {checkpoint} \
  --task drugclip --arch drugclip \
  --pocket-dir {pocket_dir} \
  --compounds-csv ... --output-dir .../drugclip --top-k 100
```

**Runtime:** separate Conda env `drugclip` (PyTorch + RDKit 2022.9.5 + Uni-Core). Install via `bash install_drugclip.sh`.

Default **Top-K = 100** per compound. Output: `drugclip/{compound_id}.csv` with columns `rank`, `target`, `score`.

Modes: live prediction, `--skip-drugclip` (cache), `--mock-drugclip` (synthetic targets for testing).

Paths resolve automatically; override `python_bin` only for custom installs.

---

## 5. Cluster Target Spectrum (CTS)

For each target *t* and cluster *c* with n_c members:

| Component | Formula (concept) |
|-----------|-------------------|
| Recurrence R | fraction of cluster members with target t in Top-K |
| Rank strength | mean of 1/log₂(rank+1) |
| Score strength | mean z-score of DrugCLIP scores (global μ, σ) |
| Rank stability | 1 − std(ranks)/Top-K (≥2 ranks) |

**CTS** (default weights α=0.4, β=0.3, γ=0.2, δ=0.1):

\[
\text{CTS} = \alpha R + \beta \cdot \text{RS}_{rank} + \gamma \cdot \text{SS} + \delta \cdot \max(\text{RS}_{stab}, 0)
\]

Landscape matrix: rows = targets, columns = clusters, values = CTS.

---

## 6. Target typing and TPS

**Six labels** (non-exclusive): `scaffold-conserved`, `cluster-specific`, `analog-specific`, `divergence-sensitive`, `promiscuity-associated`, `low-confidence recurrent`, plus `unclassified`.

**TPS** (default weights): coverage 0.35, best CTS 0.25, mean CTS 0.20, rank stability 0.10, promiscuity penalty 0.10.

**Promiscuity:** normalized entropy, score-decay slope, and effective target number must all exceed the 75th percentile within the set (AND rule).

---

## 7. Outputs

```
out_dir/
├── tables/target_priority.csv
├── tables/target_landscape.csv
├── tables/cluster_assignments.csv
├── drugclip/*.csv
├── figures/fig1–fig5.pdf
├── fishing_narrative.md
└── run_metadata.json
```

---

## 8. Default configuration

See `examples/demo_config.yaml` and `examples/scaffold_C_config.yaml`. DrugCLIP paths default to `vendor/drugclip/`; GNEprop remains optional (`--skip-gneprop` or configure `gneprop_root`).

---

## 9. Citation

Please cite DrugCLIP, ChemBERTa, RDKit, and note `scaffold_aware_fishing.__version__` when using this software.
