#!/bin/bash
# MemoryVLA: 180 layouts x 6 instructions -> $OUT/<layout>.json (resumable, shardable with SCENES).
# Usage: source env.sh; [SCENES=0-17] [OUT=results/memoryvla/base] bash models/memoryvla/eval.sh
# The paper's launcher is legacy/run_beval180.sh; this script runs the same model code through spurdiag.runner.
set -euo pipefail
: "${SPURDIAG_ROOT:?source env.sh first}"
cd "$SPURDIAG_ROOT"
SCENES=${SCENES:-0-179}
OUT=${OUT:-$SPURDIAG_RESULTS/memoryvla/base}
export MUJOCO_GL=egl TOKENIZERS_PARALLELISM=false
mkdir -p "$OUT"
export MEMVLA_ROOT=${MEMVLA_ROOT:-$SPURDIAG_BACKBONES/memvla}
CKPT=${CKPT:-$MEMVLA_ROOT/pretrained/memvla-libero-object/checkpoints/memvla-libero-object.pt}
UNNORM=${UNNORM:-libero_object_no_noops}
export PORT=${PORT:-8000}
export PYTHONPATH="$MEMVLA_ROOT:$SPURDIAG_BACKBONES/openpi/third_party/libero:${PYTHONPATH:-}"
(cd "$MEMVLA_ROOT" && "$MEMVLA_ROOT/.venv/bin/python" deploy.py --saved_model_path "$CKPT" --unnorm_key "$UNNORM" \
    --adaptive_ensemble_alpha 0.1 --cfg_scale 1.5 --port "$PORT" --action_chunking --action_chunking_window 8 \
    > "$OUT/server.log" 2>&1) &
SRV=$!; trap 'kill $SRV 2>/dev/null' EXIT
sleep 90
"$MEMVLA_ROOT/.venv/bin/python" -m spurdiag.runner --model memoryvla --scenes "$SCENES" --out "$OUT"
