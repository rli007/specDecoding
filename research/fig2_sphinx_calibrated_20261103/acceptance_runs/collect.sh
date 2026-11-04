#!/usr/bin/env bash
# Download the 2026-11-03 checkpoint acceptance stages from the Modal results
# volume, build acceptance_checkpoints.csv, and run the analysis into
# out_checkpoints/ (the committed acceptance.csv / figures stay untouched).
#
#   bash research/fig2_sphinx_calibrated_20261103/acceptance_runs/collect.sh
#
# Modal: the class workspace is the default profile; these runs live in
# ryan10035869.  `modal volume get` needs the destination directory to exist.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export MODAL_PROFILE=ryan10035869
DEST=run_logs/eagle3_search_20261103
HERE=research/fig2_sphinx_calibrated_20261103
mkdir -p "$DEST"
for stage in ckpt16_bf16 ckpt16_sphinx_mixed ckpt16_mxint8_pot ckpt16_mxfp8_pot ckpt16_mxfp4_pot ckpt16_nvfp4; do
  if [ ! -f "$DEST/$stage/run_metadata.json" ]; then
    # Destination is the PARENT directory: modal places the remote directory
    # under it by name (a non-existent destination path gets a single file).
    rm -rf "$DEST/$stage"
    modal volume get specdecoding-results "eagle3_search_20260907/$stage" "$DEST/"
  fi
done
python -B "$HERE/acceptance_runs/ingest.py" --stages "$DEST"/ckpt16_* --out "$HERE/acceptance_checkpoints.csv"
mkdir -p "$HERE/out_checkpoints"
# Costs: the *_r256 target family (256-slot KIVI residual chunk, the only one
# that can compile N=160; campaign.py --stage checkpoints_r256).
python -B "$HERE/analyze.py" --acceptance "$HERE/acceptance_checkpoints.csv" \
  --methods "$HERE/acceptance_runs/methods_checkpoints.json" --out "$HERE/out_checkpoints" \
  --residual-length 256 > /dev/null
python -B "$HERE/acceptance_runs/residual_check.py" --out "$HERE/out_checkpoints/residual_128_vs_256.csv"
echo "analysis in $HERE/out_checkpoints"
