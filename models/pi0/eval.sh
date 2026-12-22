#!/bin/bash
# π0: 180 layouts x 6 instructions -> $OUT/<layout>.json (resumable, shardable with SCENES).
# Usage: source env.sh; [SCENES=0-17] [OUT=results/pi0/base] bash models/pi0/eval.sh
# The paper's launcher is legacy/run_eval_180_mask.sh; this script runs the same model code through spurdiag.runner.
set -euo pipefail
: "${SPURDIAG_ROOT:?source env.sh first}"
cd "$SPURDIAG_ROOT"
SCENES=${SCENES:-0-179}
OUT=${OUT:-$SPURDIAG_RESULTS/pi0/base}
export MUJOCO_GL=egl TOKENIZERS_PARALLELISM=false
mkdir -p "$OUT"
export OPENPI_ROOT=${OPENPI_ROOT:-$SPURDIAG_BACKBONES/openpi}
CKPT=${CKPT:-$OPENPI_ROOT/checkpoints/pi0_libero}      # released: gs://openpi-assets/checkpoints/pi0_libero
CONFIG=${CONFIG:-pi0_libero}
PORT=${PORT:-8000}
export PYTHONPATH="$OPENPI_ROOT/third_party/libero:${PYTHONPATH:-}"
"$OPENPI_ROOT/.venv/bin/python" "$OPENPI_ROOT/scripts/serve_policy.py" --env LIBERO --port "$PORT" \
    policy:checkpoint --policy.config "$CONFIG" --policy.dir "$CKPT" > "$OUT/server.log" 2>&1 &
SRV=$!; trap 'kill $SRV 2>/dev/null' EXIT
sleep 60
# the client needs LIBERO/robosuite: openpi installs them in examples/libero/.venv (uv sync there)
"$OPENPI_ROOT/examples/libero/.venv/bin/python" -m spurdiag.runner --model pi0 --scenes "$SCENES" --out "$OUT" --opt port=$PORT
