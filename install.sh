#!/usr/bin/env bash
# Scaffold_aware_fishing one-step installer (two Conda envs + bundled DrugCLIP)
# Usage: bash install.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
ENV_NAME="${SAF_ENV:-scaffold_aware_fishing}"
PYTHON="${PYTHON_VERSION:-3.10}"
INSTALL_DRUGCLIP="${INSTALL_DRUGCLIP:-1}"

echo "==> Scaffold_aware_fishing installer"
echo "    Main env:     ${ENV_NAME}"
echo "    DrugCLIP env: ${DRUGCLIP_ENV:-drugclip} (bundled under vendor/drugclip/)"

if [[ ! -f "$ROOT/vendor/drugclip/checkpoint_best.pt" ]]; then
  echo "WARNING: Bundled DrugCLIP assets missing under vendor/drugclip/"
  echo "         Copy from release zip or run scripts/copy_drugclip_bundle.sh"
fi

if command -v conda &>/dev/null; then
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh"
  echo "==> Creating conda env: ${ENV_NAME} (python=${PYTHON})"
  if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    conda activate "$ENV_NAME"
  else
    conda create -n "${ENV_NAME}" "python=${PYTHON}" -y
    conda activate "${ENV_NAME}"
  fi
  echo "==> Installing RDKit (Murcko scaffolds)"
  conda install -c conda-forge rdkit -y
else
  echo "ERROR: conda not found. Install Miniconda: https://docs.conda.io/en/latest/miniconda.html"
  exit 1
fi

echo "==> Installing Scaffold_aware_fishing (editable)"
cd "$ROOT"
pip install -e ".[dev]"

echo "==> Verify main package"
python -c "import scaffold_aware_fishing; print('scaffold_aware_fishing', scaffold_aware_fishing.__version__)"
python -m scaffold_aware_fishing classify-scaffolds --help >/dev/null
pytest tests/ -q

if [[ "$INSTALL_DRUGCLIP" == "1" ]]; then
  echo ""
  echo "==> Installing DrugCLIP env (PyTorch + Uni-Core; uses vendor/drugclip/)"
  bash "$ROOT/install_drugclip.sh"
fi

echo ""
echo "Done."
echo "  conda activate ${ENV_NAME}          # main pipeline"
echo "  conda activate ${DRUGCLIP_ENV:-drugclip}  # DrugCLIP only (optional)"
echo ""
echo "Quick test (no GPU / no DrugCLIP run):"
echo "  python -m scaffold_aware_fishing classify-scaffolds --input examples/demo_pool.csv --out-dir /tmp/saf_demo"
echo "  python -m scaffold_aware_fishing run --input /tmp/saf_demo/by_scaffold/Scaffold_01.csv --out-dir /tmp/saf_run --mock-drugclip --skip-gneprop"
echo ""
echo "Production run (bundled DrugCLIP, no path editing):"
echo "  python -m scaffold_aware_fishing run --input /tmp/saf_demo/by_scaffold/Scaffold_01.csv --out-dir /tmp/saf_real --skip-gneprop"
