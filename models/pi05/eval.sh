#!/bin/bash
# π0.5: 180 layouts x 6 instructions -> $OUT/<layout>.json (resumable, shardable with SCENES).
# Usage: source env.sh; [SCENES=0-17] [OUT=results/pi05/base] bash models/pi05/eval.sh
# The paper's launcher is legacy/run_eval_180.sh; this script runs the same model code through spurdiag.runner.
set -euo pipefail
: "${SPURDIAG_ROOT:?source env.sh first}"
cd "$SPURDIAG_ROOT"
SCENES=${SCENES:-0-179}
OUT=${OUT:-$SPURDIAG_RESULTS/pi05/base}
export MUJOCO_GL=egl TOKENIZERS_PARALLELISM=false
mkdir -p "$OUT"
export OPENPI_ROOT=${OPENPI_ROOT:-$SPURDIAG_BACKBONES/openpi}
CKPT=${CKPT:-$OPENPI_ROOT/checkpoints/pi05_libero}     # released: gs://openpi-assets/checkpoints/pi05_libero
CONFIG=${CONFIG:-pi05_libero}
PORT=${PORT:-8000}
export PYTHONPATH="$OPENPI_ROOT/third_party/libero:${PYTHONPATH:-}"
"$OPENPI_ROOT/.venv/bin/python" "$OPENPI_ROOT/scripts/serve_policy.py" --env LIBERO --port "$PORT" \
    policy:checkpoint --policy.config "$CONFIG" --policy.dir "$CKPT" > "$OUT/server.log" 2>&1 &
SRV=$!; trap 'kill $SRV 2>/dev/null' EXIT
sleep 60
# the client needs LIBERO/robosuite: openpi installs them in examples/libero/.venv (uv sync there)
"$OPENPI_ROOT/examples/libero/.venv/bin/python" -m spurdiag.runner --model pi05 --scenes "$SCENES" --out "$OUT" --opt port=$PORT
