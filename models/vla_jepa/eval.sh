#!/bin/bash
# VLA-JEPA: 180 layouts x 6 instructions -> $OUT/<layout>.json (resumable, shardable with SCENES).
# Usage: source env.sh; [SCENES=0-17] [OUT=results/vla_jepa/base] bash models/vla_jepa/eval.sh
# The paper's launcher is legacy/run_grid_jepa.sh; this script runs the same model code through spurdiag.runner.
set -euo pipefail
: "${SPURDIAG_ROOT:?source env.sh first}"
cd "$SPURDIAG_ROOT"
SCENES=${SCENES:-0-179}
OUT=${OUT:-$SPURDIAG_RESULTS/vla_jepa/base}
export MUJOCO_GL=egl TOKENIZERS_PARALLELISM=false
mkdir -p "$OUT"
export VLA_JEPA_ROOT=${VLA_JEPA_ROOT:-$SPURDIAG_BACKBONES/vla_jepa}
export CKPT=${CKPT:?path to VLA-JEPA-LIBERO.pt inside its run directory (config.yaml, dataset_statistics.json)}
export GRIP_MODE=${GRIP_MODE:-flip}      # flip for the released checkpoint, norm for our fine-tuned ones
export PORT=${PORT:-15100}
export UNIVLA_ATTN=sdpa
(cd "$VLA_JEPA_ROOT" && PYTHONPATH="$VLA_JEPA_ROOT" "$VLA_JEPA_ROOT/.venv/bin/python" \
    deployment/model_server/server_policy.py --ckpt_path "$CKPT" --port "$PORT" --cuda 0 > "$OUT/server.log" 2>&1) &
SRV=$!; trap 'kill $SRV 2>/dev/null' EXIT
sleep 90
export PYTHONPATH="$VLA_JEPA_ROOT:$SPURDIAG_BACKBONES/openpi/third_party/libero:${PYTHONPATH:-}"
"$VLA_JEPA_ROOT/.venv/bin/python" -m spurdiag.runner --model vla_jepa --scenes "$SCENES" --out "$OUT"
