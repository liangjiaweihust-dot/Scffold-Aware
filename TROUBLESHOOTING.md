# Troubleshooting — Scaffold_aware_fishing

## Installation

### `ModuleNotFoundError: No module named 'rdkit'`

Install RDKit via Conda:

```bash
conda install -c conda-forge rdkit -y
```

Avoid `pip install rdkit` — PyPI builds vary by platform.

### `import scaffold_aware_fishing` fails after `pip install -e .`

Install from the repository root (directory containing `setup.py` / `pyproject.toml`):

```bash
cd scaffold_aware_fishing
pip install -e ".[dev]"
```

### ChemBERTa / `No module named 'torch'`

ChemBERTa is optional but used by default during encoding:

```bash
pip install -e ".[chemberta]"
```

For a quick pipeline smoke test without GNEprop:

```bash
python -m scaffold_aware_fishing run ... --skip-gneprop
```

Note: `--skip-gneprop` still runs ChemBERTa unless you install `[chemberta]`. Tests only require RDKit.

---

## Step 1: Scaffold assignment

### Many compounds labeled `INVALID`

**Cause:** RDKit could not parse the SMILES.

**Fix:**
1. Check `compounds_annotated_full.csv` columns `parse_status` / `parse_note`
2. Salts/mixtures are handled automatically (largest fragment after `.` split)
3. Convert InChI/CAS to SMILES first if needed
4. Fix SMILES manually and re-run `classify-scaffolds`

### Every compound gets its own scaffold (Scaffold_01 … Scaffold_N)

**Cause:** High structural diversity or subtle SMILES differences.

**Fix:** This is valid. Pick the largest group in `scaffold_summary.csv` (`n_compounds`) for Step 2.

### `Missing SMILES column`

Accepted column names:

- ID: `compound_id`, `id`, `name`, `compound`
- SMILES: `smiles`, `smile`, `canonical_smiles`

---

## Step 2: Analysis

### `Missing scaffold_id column`

Run Step 1 first, or use a per-scaffold CSV:

```bash
python -m scaffold_aware_fishing classify-scaffolds --input pool.csv --out-dir assignments/
python -m scaffold_aware_fishing run --input assignments/by_scaffold/Scaffold_01.csv --out-dir run1/
```

### `n_clusters: 1` (only one structural cluster)

**Cause:** With fewer than 4 compounds, silhouette cut defaults to k=1.

**Fix:** Use ≥4 analogs per scaffold, or set `--pca-background` to a larger set for PCA figures only.

### DrugCLIP errors / path not found

DrugCLIP is **bundled** under `vendor/drugclip/`. After `bash install.sh`:

1. Confirm assets exist:
   ```bash
   ls vendor/drugclip/checkpoint_best.pt
   ls vendor/drugclip/DrugCLIP-main/batch_predict_targets.py
   ```
2. Confirm the `drugclip` conda env:
   ```bash
   conda activate drugclip
   python -c "import torch, unicore, rdkit; print('OK')"
   ```
3. If the main env cannot find DrugCLIP Python, set:
   ```bash
   export SAF_DRUGCLIP_PYTHON="$(conda run -n drugclip which python)"
   ```

Missing bundle (incomplete download)? Run `bash scripts/copy_drugclip_bundle.sh` on the source machine, or use `--mock-drugclip` for offline pipeline testing only.

Optional YAML overrides (custom install only):

```yaml
python_bin: /path/to/envs/drugclip/bin/python
drugclip_main: /path/to/DrugCLIP-main
checkpoint: /path/to/checkpoint_best.pt
pocket_dir: /path/to/all_pockets
```

3. For offline testing without GPU: `--mock-drugclip` (targets are `TARGET_001` placeholders, not real genes)

### `run_metadata.json` shows `drugclip_mode: mock`

Mock mode was used. Remove `--mock-drugclip` and ensure `vendor/drugclip/` + `drugclip` env are installed (`bash install.sh`).

### Chinese characters missing in figures

Install a CJK font (e.g. Noto Sans CJK) or Arial Unicode MS on the plotting machine.

---

## Performance (typical)

| Step | Time |
|------|------|
| classify-scaffolds | seconds (thousands of SMILES) |
| encode (3 compounds, `--skip-gneprop`) | ~1 min |
| DrugCLIP | ~5–10 min / compound (depends on pocket library size) |

Reuse cached DrugCLIP CSVs:

```bash
python -m scaffold_aware_fishing run ... --skip-drugclip
```

(requires existing `out_dir/drugclip/*.csv`)

---

## Getting help

```bash
python -m scaffold_aware_fishing --help
python -m scaffold_aware_fishing classify-scaffolds --help
python -m scaffold_aware_fishing run --help
pytest tests/ -v
```

For GitHub issues, include:

- `run_metadata.json`
- `clustering/cluster_cut_report.json`
- Full error log
- First 5 rows of input CSV (redacted if needed)
