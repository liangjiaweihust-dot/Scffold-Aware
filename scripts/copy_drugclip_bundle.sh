#!/usr/bin/env bash
# Copy DrugCLIP bundle from the lab server layout into vendor/drugclip/.
# Used when preparing a release upload; end users receive vendor/ pre-populated.
set -euo pipefail

SRC="${DRUGCLIP_SRC:-/data/soft/DRUGCLIP}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DST="$ROOT/vendor/drugclip"

if [[ ! -d "$SRC/DrugCLIP-main" ]]; then
  echo "ERROR: Source not found: $SRC/DrugCLIP-main"
  exit 1
fi

mkdir -p "$DST"
echo "==> DrugCLIP-main"
rsync -a --delete \
  --exclude '.git/' \
  --exclude 'protein/DUD-E/raw/' \
  "$SRC/DrugCLIP-main/" "$DST/DrugCLIP-main/"

echo "==> checkpoint_best.pt (~1.2 GB)"
rsync -a "$SRC/checkpoint_best.pt" "$DST/"

echo "==> all_pockets (dereference symlinks — ~7.6 GB, ~19,560 targets)"
rm -rf "$DST/all_pockets"
mkdir -p "$DST/all_pockets"
rsync -aL "$SRC/all_pockets/" "$DST/all_pockets/"

echo "Done: $DST"
du -sh "$DST" "$DST"/*
