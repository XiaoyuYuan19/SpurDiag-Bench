#!/bin/bash
# UniVLA: 180 layouts x 6 instructions -> $OUT/<layout>.json (resumable, shardable with SCENES).
# Usage: source env.sh; [SCENES=0-17] [OUT=results/univla/base] bash models/univla/eval.sh
# The paper's launcher is legacy/run_beval_180.sh; this script runs the same model code through spurdiag.runner.
set -euo pipefail
: "${SPURDIAG_ROOT:?source env.sh first}"
cd "$SPURDIAG_ROOT"
SCENES=${SCENES:-0-179}
OUT=${OUT:-$SPURDIAG_RESULTS/univla/base}
export MUJOCO_GL=egl TOKENIZERS_PARALLELISM=false
mkdir -p "$OUT"
export UNIVLA_ROOT=${UNIVLA_ROOT:-$SPURDIAG_BACKBONES/univla}
export CKPT=${CKPT:-$UNIVLA_ROOT/checkpoints/univla-7b-224-sft-libero/univla-libero-object}
export AD=${AD:-$CKPT/action_decoder.pt}
export UNIVLA_ATTN=sdpa
export PYTHONPATH="$UNIVLA_ROOT:$SPURDIAG_BACKBONES/openpi/third_party/libero:${PYTHONPATH:-}"
"$UNIVLA_ROOT/.venv/bin/python" -m spurdiag.runner --model univla --scenes "$SCENES" --out "$OUT"
