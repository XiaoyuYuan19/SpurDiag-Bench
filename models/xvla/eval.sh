#!/bin/bash
# X-VLA: 180 layouts x 6 instructions -> $OUT/<layout>.json (resumable, shardable with SCENES).
# Usage: source env.sh; [SCENES=0-17] [OUT=results/xvla/base] bash models/xvla/eval.sh
# The paper's launcher is legacy/basket_grid_xvla_traj.py; this script runs the same model code through spurdiag.runner.
set -euo pipefail
: "${SPURDIAG_ROOT:?source env.sh first}"
cd "$SPURDIAG_ROOT"
SCENES=${SCENES:-0-179}
OUT=${OUT:-$SPURDIAG_RESULTS/xvla/base}
export MUJOCO_GL=egl TOKENIZERS_PARALLELISM=false
mkdir -p "$OUT"
export XVLA_ROOT=${XVLA_ROOT:-$SPURDIAG_BACKBONES/xvla}
CKPT=${CKPT:-2toINF/X-VLA-Libero}
export SERVER_PORT=${SERVER_PORT:-8010}
export MUJOCO_EGL_DEVICE_ID=0
export PYTHONPATH="$XVLA_ROOT:$SPURDIAG_BACKBONES/openpi/third_party/libero:${PYTHONPATH:-}"
(cd "$XVLA_ROOT" && "$XVLA_ROOT/.venv/bin/python" -m deploy --model_path "$CKPT" --port "$SERVER_PORT" \
    --host 127.0.0.1 --disable_slurm --output_dir "$OUT/server" > "$OUT/server.log" 2>&1) &
SRV=$!; trap 'kill $SRV 2>/dev/null' EXIT
sleep 90
"$XVLA_ROOT/.venv/bin/python" -m spurdiag.runner --model xvla --scenes "$SCENES" --out "$OUT"
