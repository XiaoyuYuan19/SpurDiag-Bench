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
# DreamVLA's model-side adapter modules are being restored from the archive (docs/RELEASE_TODO.md).
echo "DreamVLA adapter not yet available; see legacy/basket_grid_dreamvla.py and docs/RELEASE_TODO.md" >&2
exit 1
