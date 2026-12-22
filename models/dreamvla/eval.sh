#!/bin/bash
# DreamVLA: 180 layouts x 6 instructions -> $OUT/<layout>.json (resumable, shardable with SCENES).
# Usage: source env.sh; [SCENES=0-17] [OUT=results/dreamvla/base] bash models/dreamvla/eval.sh
# The paper's launcher is legacy/run_sr180.sbatch; this script runs the same model code through spurdiag.runner.
set -euo pipefail
: "${SPURDIAG_ROOT:?source env.sh first}"
cd "$SPURDIAG_ROOT"
SCENES=${SCENES:-0-179}
OUT=${OUT:-$SPURDIAG_RESULTS/dreamvla/base}
export MUJOCO_GL=egl TOKENIZERS_PARALLELISM=false
mkdir -p "$OUT"
export DREAMVLA_ROOT=${DREAMVLA_ROOT:-$SPURDIAG_BACKBONES/DreamVLA}
export DREAMVLA_ASSETS=${DREAMVLA_ASSETS:?directory with libero_obj_94.pth and vit_mae/mae_pretrain_vit_base.pth}
export ENSEMBLING_TEMP=${ENSEMBLING_TEMP:-0.01}
export PYTHONPATH="$DREAMVLA_ROOT:$SPURDIAG_BACKBONES/openpi/third_party/libero:${PYTHONPATH:-}"
"$DREAMVLA_ROOT/.venv/bin/python" -m spurdiag.runner --model dreamvla --scenes "$SCENES" --out "$OUT"
