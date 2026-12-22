#!/bin/bash
# Spatial-Forcing: 180 layouts x 6 instructions -> $OUT/<layout>.json (resumable, shardable with SCENES).
# Usage: source env.sh; [SCENES=0-17] [OUT=results/spatial_forcing/base] bash models/spatial_forcing/eval.sh
# The paper's launcher is legacy/run_sr180.sbatch; this script runs the same model code through spurdiag.runner.
set -euo pipefail
: "${SPURDIAG_ROOT:?source env.sh first}"
cd "$SPURDIAG_ROOT"
SCENES=${SCENES:-0-179}
OUT=${OUT:-$SPURDIAG_RESULTS/spatial_forcing/base}
export MUJOCO_GL=egl TOKENIZERS_PARALLELISM=false
mkdir -p "$OUT"
export OPENVLA_OFT_ROOT=${OPENVLA_OFT_ROOT:-$SPURDIAG_BACKBONES/openvla-oft}
export CKPT=${CKPT:-haofuly/spatial-forcing-7b-finetuned-libero-object}
export UNNORM_KEY=${UNNORM_KEY:-libero_object_no_noops}
export PYTHONPATH="$OPENVLA_OFT_ROOT:$SPURDIAG_BACKBONES/openpi/third_party/libero:${PYTHONPATH:-}"
"$OPENVLA_OFT_ROOT/.venv/bin/python" -m spurdiag.runner --model spatial_forcing --scenes "$SCENES" --out "$OUT"
