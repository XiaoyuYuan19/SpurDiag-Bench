#!/bin/bash
# RynnVLA-002: 180 layouts x 6 instructions -> $OUT/<layout>.json (resumable, shardable with SCENES).
# Usage: source env.sh; [SCENES=0-17] [OUT=results/rynnvla/base] bash models/rynnvla/eval.sh
# The paper's launcher is legacy/run_sr180.sbatch; this script runs the same model code through spurdiag.runner.
set -euo pipefail
: "${SPURDIAG_ROOT:?source env.sh first}"
cd "$SPURDIAG_ROOT"
SCENES=${SCENES:-0-179}
OUT=${OUT:-$SPURDIAG_RESULTS/rynnvla/base}
export MUJOCO_GL=egl TOKENIZERS_PARALLELISM=false
mkdir -p "$OUT"
export RYNNVLA_ROOT=${RYNNVLA_ROOT:-$SPURDIAG_BACKBONES/rynnvla}
export CKPT=${CKPT:-$RYNNVLA_ROOT/rynnvla-002/ckpts/libero_object}
export TOK=${TOK:?snapshot dir of Alpha-VLLM/Lumina-mGPT-7B-768}
export YAML=${YAML:-$SPURDIAG_ROOT/models/rynnvla/legacy/his_2_third_view_wrist_w_state_5_256_nopretokenize.yaml}
export PYTHONPATH="$RYNNVLA_ROOT:$RYNNVLA_ROOT/rynnvla-002:$SPURDIAG_BACKBONES/openpi/third_party/libero:${PYTHONPATH:-}"
"$RYNNVLA_ROOT/.venv/bin/python" -m torch.distributed.run --standalone --nproc_per_node=1 \
    -m spurdiag.runner --model rynnvla --scenes "$SCENES" --out "$OUT"
