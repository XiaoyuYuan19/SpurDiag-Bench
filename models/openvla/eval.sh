#!/bin/bash
# OpenVLA: 180 layouts x 6 instructions -> $OUT/<layout>.json (resumable, shardable with SCENES).
# Usage: source env.sh; [SCENES=0-17] [OUT=results/openvla/base] bash models/openvla/eval.sh
# The paper's launcher is legacy/basket_grid_openvla_traj.py; this script runs the same model code through spurdiag.runner.
set -euo pipefail
: "${SPURDIAG_ROOT:?source env.sh first}"
cd "$SPURDIAG_ROOT"
SCENES=${SCENES:-0-179}
OUT=${OUT:-$SPURDIAG_RESULTS/openvla/base}
export MUJOCO_GL=egl TOKENIZERS_PARALLELISM=false
mkdir -p "$OUT"
export OPENVLA_ROOT=${OPENVLA_ROOT:-$SPURDIAG_BACKBONES/openvla}
export CKPT=${CKPT:-openvla/openvla-7b-finetuned-libero-object}
export PYTHONPATH="$OPENVLA_ROOT:$SPURDIAG_BACKBONES/openpi/third_party/libero:${PYTHONPATH:-}"
"$OPENVLA_ROOT/.venv/bin/python" -m spurdiag.runner --model openvla --scenes "$SCENES" --out "$OUT"
