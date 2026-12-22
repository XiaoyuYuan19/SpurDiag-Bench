#!/bin/bash
# exp47 — OpenVLA-OFT and Spatial-Forcing 180x6 base eval.
# Reuses basket_grid_oft.py from exp38 (that file is not modified); results go under exp47 results.
# usage: sbatch --export=ALL,MODEL=oft|spatialforcing,CKPT_SRC=<dir>,TAG=base[,USE_PROPRIO=..]
#SBATCH --job-name=o47-sr180
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3:00:00
#SBATCH --array=0-35
#SBATCH --output=${SPURDIAG_ROOT}/experiments/47_fig1a_repro/logs/%x_%A_%a.log

set -uo pipefail
ROOT=${SPURDIAG_ROOT}
EXP="$ROOT/experiments/47_fig1a_repro"
E38="$ROOT/experiments/38_openvla_oft_official_basket"
source "$ROOT/env.sh"

CKPT_SRC=${CKPT_SRC:?set CKPT_SRC}
TAG=${TAG:?set TAG}
MODEL=${MODEL:-oft}
SH=${SLURM_ARRAY_TASK_ID:-0}
S=$(( SH * 5 ))
export SCENE_IDXS=$(seq -s, $S $((S+4)))

# one checkpoint view per shard: the official loader rewrites auto_map in config.json, so shards sharing a dir would clash.
V="$EXP/views/sr180_${MODEL}_${TAG}_$SH"
rm -rf "$V"; mkdir -p "$V"
for f in "$CKPT_SRC"/*; do
  b=$(basename "$f")
  case "$b" in
    config.json.back.*|modeling_prismatic.py.back.*) ;;
    *.safetensors|*.pt|lora_adapter) ln -sfn "$(readlink -f "$f")" "$V/$b" ;;
    *) if [ -d "$f" ]; then cp -a "$f" "$V/$b"; else cp -L "$f" "$V/$b"; fi ;;
  esac
done

VENV="$ROOT/backbone/univla/.venv"; PY="$VENV/bin/python"
# OFT parallel decoding needs the bidirectional attention from the moojink transformers fork.
# With TF_FORK=1 the fork src is prepended; this affects only this job and touches no venv.
TF_PREFIX=""
if [ "${TF_FORK:-0}" = 1 ]; then TF_PREFIX="$EXP/transformers_oft_fork/src:"; fi
export PYTHONPATH="${TF_PREFIX}$ROOT/backbone/openvla-oft:$ROOT/backbone/openvla-oft/_deps:$ROOT/backbone/openvla/_deps:$OPENPI_ROOT/third_party/libero${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=egl TOKENIZERS_PARALLELISM=false TF_CPP_MIN_LOG_LEVEL=2
export HF_HOME=${HF_HOME} HF_HUB_OFFLINE=1
export SB="$ROOT"
export UNNORM_KEY="${UNNORM_KEY:-libero_object_no_noops}"
export USE_PROPRIO="${USE_PROPRIO:-True}"
export USE_L1="${USE_L1:-True}"
export USE_DIFFUSION="${USE_DIFFUSION:-False}"
export JSON_DIR="$EXP/results/$MODEL/sr180_${TAG}"
export ACT_DIR=""
mkdir -p "$JSON_DIR" "$EXP/logs"

LIB="$OPENPI_ROOT/third_party/libero/libero/libero"
mkdir -p ~/.libero
printf "benchmark_root: %s\nbddl_files: %s/bddl_files\ninit_states: %s/init_files\ndatasets: %s/../datasets\nassets: %s/assets\n" \
  "$LIB" "$LIB" "$LIB" "$LIB" "$LIB" > ~/.libero/config.yaml

echo "host=$(hostname) shard=$SH scenes=$SCENE_IDXS MODEL=$MODEL TAG=$TAG proprio=$USE_PROPRIO unnorm=$UNNORM_KEY"
cd "$ROOT/backbone/openvla-oft"
"$PY" "$E38/basket_grid_oft.py" "$V"
echo "EXIT=$?"
