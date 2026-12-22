#!/bin/bash
# FLOWER: 180 layouts x 6 instructions -> $OUT/<layout>.json (resumable, shardable with SCENES).
# Usage: source env.sh; [SCENES=0-17] [OUT=results/flower/base] bash models/flower/eval.sh
# The paper's launcher is legacy/run_sr180.sbatch; this script runs the same model code through spurdiag.runner.
set -euo pipefail
: "${SPURDIAG_ROOT:?source env.sh first}"
cd "$SPURDIAG_ROOT"
SCENES=${SCENES:-0-179}
OUT=${OUT:-$SPURDIAG_RESULTS/flower/base}
export MUJOCO_GL=egl TOKENIZERS_PARALLELISM=false
mkdir -p "$OUT"
export FLOWER_ROOT=${FLOWER_ROOT:-$SPURDIAG_BACKBONES/flower}
export CKPT_DIR=${CKPT_DIR:?snapshot dir of mbreuss/flower_libero_object}
export PYTHONPATH="$FLOWER_ROOT:$SPURDIAG_BACKBONES/openpi/third_party/libero:${PYTHONPATH:-}"
"$FLOWER_ROOT/.venv/bin/python" -m spurdiag.runner --model flower --scenes "$SCENES" --out "$OUT"
