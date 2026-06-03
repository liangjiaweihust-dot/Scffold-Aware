#!/usr/bin/env bash
# Install DrugCLIP runtime (separate conda env) for Scaffold_aware_fishing.
# Bundled assets live in vendor/drugclip/ (DrugCLIP-main, checkpoint, all_pockets).
#
# Usage:
#   bash install_drugclip.sh
#   DRUGCLIP_ENV=my_drugclip bash install_drugclip.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
VENDOR="$ROOT/vendor/drugclip"
MAIN="$VENDOR/DrugCLIP-main"
ENV_NAME="${DRUGCLIP_ENV:-drugclip}"
PYTHON="${DRUGCLIP_PYTHON_VERSION:-3.10}"

if [[ ! -f "$MAIN/batch_predict_targets.py" ]]; then
  echo "ERROR: Missing bundled DrugCLIP at $VENDOR"
  echo "Expected: vendor/drugclip/DrugCLIP-main/batch_predict_targets.py"
  echo "Run from a full release tree, or copy from /data/soft/DRUGCLIP/ into vendor/drugclip/."
  exit 1
fi
if [[ ! -f "$VENDOR/checkpoint_best.pt" ]]; then
  echo "ERROR: Missing checkpoint: $VENDOR/checkpoint_best.pt (~1.2 GB)"
  exit 1
fi
if [[ ! -d "$VENDOR/all_pockets" ]]; then
  echo "ERROR: Missing pocket library: $VENDOR/all_pockets"
  exit 1
fi

if ! command -v conda &>/dev/null; then
  echo "ERROR: conda not found. Install Miniconda first."
  exit 1
fi

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"

if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "==> Reusing conda env: $ENV_NAME"
  conda activate "$ENV_NAME"
else
  echo "==> Creating conda env: $ENV_NAME (python=$PYTHON)"
  conda create -n "$ENV_NAME" "python=${PYTHON}" -y
  conda activate "$ENV_NAME"
fi

export PYTHONNOUSERSITE=1

echo "==> PyTorch (CUDA if available)"
if ! python -c "import torch" 2>/dev/null; then
  conda install -y pytorch pytorch-cuda=11.8 -c pytorch -c nvidia 2>/dev/null \
    || pip install torch --index-url https://download.pytorch.org/whl/cu118 \
    || pip install torch
fi
python -c "import torch; print('PyTorch', torch.__version__, 'CUDA:', torch.cuda.is_available())"

echo "==> RDKit 2022.9.5 (required by DrugCLIP)"
if ! python -c "import rdkit" 2>/dev/null; then
  conda install -y -c conda-forge "rdkit=2022.09.5" \
    || pip install "rdkit-pypi==2022.9.5"
fi

echo "==> Python deps (requirements_drugclip.txt)"
pip install -r "$MAIN/requirements_drugclip.txt" -q

echo "==> Uni-Core (unicore)"
if ! python -c "import unicore" 2>/dev/null; then
  UNICORE_DIR="${UNICORE_DIR:-/tmp/Uni-Core}"
  if [[ ! -d "$UNICORE_DIR/.git" ]]; then
    git clone --depth 1 https://github.com/dptech-corp/Uni-Core.git "$UNICORE_DIR"
  fi
  (cd "$UNICORE_DIR" && pip install . -q)
fi

echo "==> Verify DrugCLIP imports"
python -c "
import lmdb, rdkit, torch, unicore
import sys
sys.path.insert(0, '$MAIN')
from unimol.tasks import drugclip  # noqa: F401
print('DrugCLIP stack OK')
"

PY_BIN="$(conda run -n "$ENV_NAME" which python)"
echo ""
echo "DrugCLIP env ready: $ENV_NAME"
echo "  python: $PY_BIN"
echo "  bundled main: $MAIN"
echo "  checkpoint:   $VENDOR/checkpoint_best.pt"
echo "  pockets:      $VENDOR/all_pockets ($(find "$VENDOR/all_pockets" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | wc -l) targets)"
echo ""
echo "Add to ~/.bashrc (optional):"
echo "  export SAF_DRUGCLIP_PYTHON=\"$PY_BIN\""
