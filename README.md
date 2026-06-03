# Scaffold-Aware Fishing

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20526446.svg)](https://doi.org/10.5281/zenodo.20526446)

**Scaffold-aware target fishing** for medicinal chemistry analog series: automatically group compounds by Murcko scaffold, cluster by multi-modal chemical similarity, predict targets with DrugCLIP, and summarize results as **Cluster Target Spectrum (CTS)** and **Target Priority Score (TPS)**.

Repository: [github.com/liangjiaweihust-dot/Scffold-Aware](https://github.com/liangjiaweihust-dot/Scffold-Aware)  
Model data: [Zenodo 20526446](https://zenodo.org/records/20526446) · DOI [10.5281/zenodo.20526446](https://doi.org/10.5281/zenodo.20526446)

---

## Table of contents

- [Overview](#overview)
- [Requirements](#requirements)
- [Download](#download)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Detailed usage](#detailed-usage)
- [Input and output](#input-and-output)
- [Configuration](#configuration)
- [Models and dependencies](#models-and-dependencies)
- [Command reference](#command-reference)
- [Python API](#python-api)
- [Project structure](#project-structure)
- [Troubleshooting](#troubleshooting)
- [Citation](#citation)
- [License](#license)

---

## Overview

You often start with a compound library (IDs + SMILES) and need to know:

1. Which compounds share the same **parent scaffold**
2. How they split into **structural sub-clusters**
3. Which **protein targets** they may hit, at cluster level

Scaffold-Aware Fishing automates this in two steps:

| Step | Command | Input | Output |
|------|---------|-------|--------|
| **1** | `classify-scaffolds` | `compound_id`, `smiles` | `scaffold_id` per compound + per-scaffold CSVs |
| **2** | `run` | annotated CSV | clustering, DrugCLIP hits, CTS/TPS tables, figures |

```mermaid
flowchart LR
  A[Compound pool CSV] --> B[classify-scaffolds]
  B --> C[by_scaffold/*.csv]
  C --> D[run pipeline]
  D --> E[Embeddings]
  E --> F[Clustering]
  F --> G[DrugCLIP Top-K]
  G --> H[CTS / TPS / Figures]
```

Methods documentation: [METHODS.md](METHODS.md) · [METHODS_zh.md](METHODS_zh.md) (Chinese)

---

## Requirements

| Component | Version / notes |
|-----------|-----------------|
| **OS** | Linux recommended (tested on RHEL/CentOS 8+) |
| **Conda** | [Miniconda](https://docs.conda.io/en/latest/miniconda.html) or Anaconda |
| **Python** | 3.9+ (3.10 recommended) |
| **Disk** | ~10 GB free (code ~50 MB + Zenodo data ~8 GB) |
| **GPU** | Optional but recommended for DrugCLIP and ChemBERTa |
| **Network** | Required for first-time ChemBERTa download (~300 MB from HuggingFace) |

Two Conda environments are created by `install.sh`:

| Environment | Role |
|-------------|------|
| `scaffold_aware_fishing` | Main pipeline: RDKit, clustering, CTS/TPS, plotting |
| `drugclip` | DrugCLIP inference only: PyTorch, RDKit 2022.9.5, Uni-Core |

---

## Download

### 1. Clone the code (GitHub)

```bash
git clone https://github.com/liangjiaweihust-dot/Scffold-Aware.git
cd Scffold-Aware
```

The repository contains **source code** and small DrugCLIP scripts under `vendor/drugclip/DrugCLIP-main/`.  
Large model files are **not** on GitHub — download from Zenodo (step 2).

### 2. Download model data (Zenodo)

Open **[https://zenodo.org/records/20526446](https://zenodo.org/records/20526446)** and download:

| File | Size | Purpose |
|------|------|---------|
| `checkpoint_best.pt` | 1.2 GB | DrugCLIP pretrained weights |
| `all_pockets1.zip` | 6.9 GB | Protein pocket library (~19,560 targets) |

**Where files must end up** (pipeline auto-detects — no manual path editing):

```
Scffold-Aware/
└── vendor/drugclip/
    ├── DrugCLIP-main/          ← already in git clone
    ├── checkpoint_best.pt      ← from Zenodo
    └── all_pockets/            ← unzip all_pockets1.zip here
        ├── kith/pocket.lmdb
        ├── pnph/pocket.lmdb
        └── ...
```

#### Option A — automatic download (recommended)

```bash
cd Scffold-Aware
bash scripts/download_drugclip_data.sh
bash scripts/verify_drugclip_data.sh
```

Download URLs for record `20526446` are built in. To override, copy and edit:

```bash
cp vendor/drugclip/zenodo_urls.env.example vendor/drugclip/zenodo_urls.env
```

#### Option B — manual download

1. Download `checkpoint_best.pt` and `all_pockets1.zip` from the browser.
2. Install into the correct paths:

```bash
bash scripts/download_drugclip_data.sh \
  --checkpoint ~/Downloads/checkpoint_best.pt \
  --all-pockets ~/Downloads/all_pockets1.zip
```

3. Verify:

```bash
bash scripts/verify_drugclip_data.sh
```

Expected output:

```
  OK  DrugCLIP-main/batch_predict_targets.py
  OK  checkpoint_best.pt (~1.2 GB)
  OK  all_pockets/ (19560 targets, full library)
All required DrugCLIP paths present.
```

More detail: [vendor/drugclip/README.md](vendor/drugclip/README.md)

---

## Installation

### One-step install (recommended)

After downloading Zenodo data (above):

```bash
cd Scffold-Aware
bash install.sh
conda activate scaffold_aware_fishing
```

`install.sh` will:

1. Create `scaffold_aware_fishing` conda env with RDKit
2. `pip install -e ".[dev]"` and run unit tests
3. Create `drugclip` conda env via `install_drugclip.sh` (PyTorch + Uni-Core)

Verify:

```bash
python -m scaffold_aware_fishing --help
saf --help                    # short alias after pip install
```

### Manual install

```bash
conda create -n scaffold_aware_fishing python=3.10 -y
conda activate scaffold_aware_fishing
conda install -c conda-forge rdkit -y
pip install -e ".[dev]"

# ChemBERTa encoder (recommended for Step 2 clustering)
pip install -e ".[chemberta]"

# DrugCLIP runtime (separate env)
bash install_drugclip.sh
```

### Install without DrugCLIP (testing only)

```bash
INSTALL_DRUGCLIP=0 bash install.sh
# Use --mock-drugclip in run (synthetic target names, not real genes)
```

### Optional: GNEprop encoder

GNEprop is **not** bundled. If you have a local GNEprop install (`/data/soft/gneprop` + `gneprop` conda env), omit `--skip-gneprop`. Otherwise use:

```bash
python -m scaffold_aware_fishing run ... --skip-gneprop
```

---

## Quick start

~5 minutes, no DrugCLIP download required:

```bash
conda activate scaffold_aware_fishing

# Step 1: scaffold assignment (demo data)
python -m scaffold_aware_fishing classify-scaffolds \
  --input examples/demo_pool.csv \
  --out-dir outputs/scaffold_assignments

# Step 2: mock run (offline test)
python -m scaffold_aware_fishing run \
  --input outputs/scaffold_assignments/by_scaffold/Scaffold_01.csv \
  --out-dir outputs/demo_run \
  --mock-drugclip \
  --skip-gneprop
```

Check outputs under `outputs/demo_run/tables/` and `outputs/demo_run/figures/`.

---

## Detailed usage

### Step 1 — Scaffold assignment

**When to use:** You have a compound pool but no `scaffold_id` column.

**Input CSV** — required columns:

| Column | Aliases | Description |
|--------|---------|-------------|
| `compound_id` | `id` | Unique compound ID |
| `smiles` | `smile` | SMILES string |

```bash
python -m scaffold_aware_fishing classify-scaffolds \
  --input my_compounds.csv \
  --out-dir outputs/scaffold_assignments \
  --label-prefix Scaffold
```

**Outputs:**

| File | Description |
|------|-------------|
| `compounds_annotated.csv` | All compounds with `scaffold_id` |
| `scaffold_summary.csv` | Scaffolds ranked by frequency |
| `by_scaffold/Scaffold_01.csv` | One CSV per scaffold, ready for Step 2 |
| `compounds_invalid.csv` | SMILES that could not be parsed (if any) |

The CLI prints the largest group, e.g. `Top scaffold: Scaffold_01 (n=10)`.

**Tips:**

- Non-standard SMILES are repaired when possible (desalt, largest fragment).
- Use `--min-compounds 3` to ignore rare scaffolds when splitting files.
- Use `--no-split` if you only need `compounds_annotated.csv`.

---

### Step 2 — Target spectrum pipeline

**When to use:** You have `compound_id`, `smiles`, and `scaffold_id` (from Step 1 or pre-labeled).

#### Production run (real DrugCLIP)

Requires Zenodo data + `drugclip` env installed:

```bash
conda activate scaffold_aware_fishing

python -m scaffold_aware_fishing run \
  --input outputs/scaffold_assignments/by_scaffold/Scaffold_01.csv \
  --out-dir outputs/run_Scaffold_01 \
  --skip-gneprop
```

Add ChemBERTa for better clustering:

```bash
pip install -e ".[chemberta]"   # once, in scaffold_aware_fishing env

python -m scaffold_aware_fishing run \
  --input outputs/scaffold_assignments/by_scaffold/Scaffold_01.csv \
  --out-dir outputs/run_Scaffold_01 \
  --skip-gneprop
```

#### Analyze one scaffold from a full annotated pool

```bash
python -m scaffold_aware_fishing run \
  --input outputs/scaffold_assignments/compounds_annotated.csv \
  --filter-scaffold Scaffold_01 \
  --out-dir outputs/run_Scaffold_01 \
  --skip-gneprop
```

#### Scaffold C example (included data)

Top-3 compounds (W011209, B0069, A0005):

```bash
python -m scaffold_aware_fishing run \
  --config examples/scaffold_C_top3_config.yaml \
  --input examples/scaffold_C_top3_analogs.csv \
  --out-dir outputs/scaffold_C_top3 \
  --skip-drugclip \
  --skip-gneprop
```

Use `--skip-drugclip` only if `drugclip/*.csv` already exist in `out-dir`, or add real DrugCLIP for live prediction.

#### PCA background (optional)

Fit PCA on a larger analog set, highlight a subset in Fig1b:

```bash
python -m scaffold_aware_fishing run \
  --input examples/scaffold_C_top3_analogs.csv \
  --pca-background examples/scaffold_C_analogs.csv \
  --out-dir outputs/scaffold_C_pca \
  --skip-gneprop
```

Or set `pca_background_csv` in a YAML config.

---

### What Step 2 does internally

1. **Encode** — Morgan fingerprint + ChemBERTa (+ optional GNEprop)
2. **Consensus distance** — fuse three modalities (equal weights by default)
3. **Cluster** — hierarchical clustering or HDBSCAN with automatic k selection
4. **DrugCLIP** — Top-K target prediction per compound (default K=100)
5. **CTS** — aggregate compound-level hits to cluster × target landscape
6. **Classify & score** — six target types + TPS priority ranking
7. **Export** — tables, Fig1–Fig5 PDFs, narrative markdown

---

## Input and output

### Step 2 input

| Column | Required | Notes |
|--------|----------|-------|
| `compound_id` | yes | |
| `smiles` | yes | |
| `scaffold_id` | yes* | From Step 1, or `--scaffold-id` for all rows |

\* Run `classify-scaffolds` first if missing.

### Step 2 output directory

```
out_dir/
├── embeddings/                  # cached Morgan / ChemBERTa / GNEprop vectors
├── distance/
│   └── consensus_distance.csv
├── clustering/
│   └── cluster_assignments.csv
├── drugclip/
│   └── {compound_id}.csv        # rank, target, score per compound
├── tables/
│   ├── target_landscape.csv     # target × cluster CTS matrix
│   ├── target_priority.csv      # TPS ranking + target types
│   ├── promiscuity_metrics.csv
│   └── weight_sensitivity.csv
├── figures/
│   ├── fig1_analog_consensus_heatmap.pdf
│   ├── fig1b_analog_cluster_pca.pdf
│   ├── fig2_target_cluster_landscape.pdf
│   ├── fig3_target_type_distribution.pdf
│   ├── fig4_target_cluster_network.pdf
│   └── fig5_weight_sensitivity.pdf
├── fishing_narrative.md         # human-readable summary
└── run_metadata.json
```

**Key result files:**

- `target_priority.csv` — ranked targets with TPS scores and type labels
- `target_landscape.csv` — how each target distributes across structural clusters
- `drugclip/*.csv` — raw DrugCLIP Top-K per compound (`kith`, `pnph`, `pdbbind_*`, …)

---

## Configuration

Optional YAML config (see `examples/demo_config.yaml`):

```bash
python -m scaffold_aware_fishing run \
  --config examples/demo_config.yaml \
  --input my.csv \
  --out-dir outputs/my_run
```

Common settings:

```yaml
scaffold_id: Scaffold_C
out_dir: outputs/my_run
top_k: 100                    # DrugCLIP hits per compound

cluster_method: auto          # auto | hierarchical | hdbscan
cut_method: silhouette        # silhouette | gap | fixed_k
linkage: average

cts:                          # CTS component weights
  alpha: 0.4                  # recurrence
  beta: 0.3                   # rank strength
  gamma: 0.2                  # score strength
  delta: 0.1                  # rank stability

tps:                          # TPS component weights
  w_coverage: 0.35
  w_best_cts: 0.25
  w_mean_cts: 0.20
  w_rank_stability: 0.10
  w_promiscuity_penalty: 0.10

skip_if_cached: true          # reuse embeddings / drugclip CSVs
pca_background_csv: examples/scaffold_C_analogs.csv   # optional
```

DrugCLIP paths default to `vendor/drugclip/` — **do not edit** unless using a custom install.

---

## Models and dependencies

| Model / tool | Role | Bundled? | How to get |
|--------------|------|----------|------------|
| **RDKit Morgan** | Structure fingerprint | via conda | `conda install rdkit` |
| **ChemBERTa-77M-MLM** | SMILES embedding | no | `pip install -e ".[chemberta]"` + HuggingFace auto-download |
| **GNEprop** | Graph embedding | no | Local install only; use `--skip-gneprop` otherwise |
| **DrugCLIP** | Target prediction | **Zenodo** | `bash scripts/download_drugclip_data.sh` |

DrugCLIP data citation: [10.5281/zenodo.20526446](https://doi.org/10.5281/zenodo.20526446)

---

## Command reference

```bash
# --- Step 1 ---
python -m scaffold_aware_fishing classify-scaffolds \
  --input POOL.csv --out-dir OUT/

# --- Step 2 ---
python -m scaffold_aware_fishing run \
  --input ANNOTATED.csv --out-dir OUT/ [--config CONFIG.yaml]

# --- Sub-commands ---
python -m scaffold_aware_fishing encode-only    --input ... --out-dir ...
python -m scaffold_aware_fishing cluster-only   --input ... --out-dir ...
python -m scaffold_aware_fishing drugclip-only  --input ... --out-dir ...

# --- Useful flags ---
--filter-scaffold Scaffold_01   # subset from annotated pool
--skip-gneprop                  # Morgan + ChemBERTa only
--skip-drugclip                 # reuse existing out_dir/drugclip/*.csv
--mock-drugclip                 # fake TARGET_001… names (testing)
--pca-background LARGER.csv     # PCA background compounds
--top-k 100                     # DrugCLIP hits per compound
```

---

## Python API

```python
from scaffold_aware_fishing import (
    ScaffoldClassifier,
    ScaffoldAwareFishingConfig,
    ScaffoldAwareFishingPipeline,
)

# Step 1
clf = ScaffoldClassifier(label_prefix="Scaffold")
result = clf.classify_csv("compounds.csv", "outputs/scaffold_assignments/")
print(result.top_scaffold.scaffold_id, result.top_scaffold.count)

# Step 2
cfg = ScaffoldAwareFishingConfig.from_yaml("examples/demo_config.yaml")
cfg.out_dir = "outputs/my_run"
pipe = ScaffoldAwareFishingPipeline(cfg)
pipe.run(
    "outputs/scaffold_assignments/by_scaffold/Scaffold_01.csv",
    skip_gneprop=True,
    mock_drugclip=False,   # set True for offline test
)
```

---

## Project structure

```
.
├── scaffold/              # Murcko classification + SMILES repair
├── encoders/              # Morgan, ChemBERTa, GNEprop
├── distance/              # Consensus distance fusion
├── clustering/            # Hierarchical / HDBSCAN
├── drugclip/              # DrugCLIP Python wrapper
├── vendor/drugclip/       # DrugCLIP assets (Zenodo download target)
├── spectrum/              # CTS aggregation
├── classification/        # Target typing + TPS
├── pipeline/              # Main pipeline orchestration
├── visualization/         # Fig1–Fig5
├── scripts/               # download_drugclip_data.sh, verify, etc.
├── examples/              # Demo CSVs and configs
├── tests/
├── install.sh
├── install_drugclip.sh
└── cli.py
```

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `Missing checkpoint_best.pt` | Run `bash scripts/download_drugclip_data.sh` |
| `No module named rdkit` | `conda install -c conda-forge rdkit` |
| DrugCLIP subprocess fails | `conda activate drugclip` then test imports; set `export SAF_DRUGCLIP_PYTHON=$(which python)` |
| `drugclip_mode: mock` in metadata | Remove `--mock-drugclip` for real predictions |
| Only 1 cluster (n<4 compounds) | Normal for tiny sets; use ≥4 analogs or `--pca-background` for visualization |
| ChemBERTa slow / OOM | Use `--skip-gneprop`; ensure GPU; reduce pool size |
| GNEprop not found | Use `--skip-gneprop` (default for most users) |

Full guide: [TROUBLESHOOTING.md](TROUBLESHOOTING.md)

---

## Citation

If you use this software, please cite:

- **This tool:** Scaffold-Aware Fishing — [github.com/liangjiaweihust-dot/Scffold-Aware](https://github.com/liangjiaweihust-dot/Scffold-Aware)
- **Model data:** [10.5281/zenodo.20526446](https://doi.org/10.5281/zenodo.20526446)
- **DrugCLIP** (NeurIPS 2023)
- **ChemBERTa** (`DeepChem/ChemBERTa-77M-MLM`)
- **RDKit**

Package version: `python -c "import scaffold_aware_fishing; print(scaffold_aware_fishing.__version__)"`

---

## License

MIT — see [LICENSE](LICENSE).
