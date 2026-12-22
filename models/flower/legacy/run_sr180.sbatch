#!/bin/bash
# exp47 #20 — FLOWER 的 180x6 base eval。
# 用法: sbatch [--account=...] --export=ALL,TAG=base
#SBATCH --job-name=o47-sr180-flower
#SBATCH --account=project_2015603
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --array=0-35
#SBATCH --output=/scratch/project_2019711/xyuan/SpurDiag-Bench/experiments/47_fig1a_repro/logs/%x_%A_%a.log

set -uo pipefail
ROOT=/scratch/project_2019711/xyuan/SpurDiag-Bench
EXP="$ROOT/experiments/47_fig1a_repro"
FL="$ROOT/backbone/flower"
LIBERO="$ROOT/backbone/openpi/third_party/libero"
PY="$FL/.venv/bin/python"

TAG=${TAG:?set TAG}
SH=${SLURM_ARRAY_TASK_ID:-0}
S=$(( SH * 5 ))
export SCENE_IDXS=$(seq -s, $S $((S+4)))
export JSON_DIR="$EXP/results/flower/sr180_${TAG}"
export FLOWER_ROOT="$FL"
export SPURDIAG_ROOT="$ROOT"
export SB="$ROOT"
export CKPT_DIR=$(echo /scratch/project_2019711/xyuan/hf_cache/hub/models--mbreuss--flower_libero_object/snapshots/*)
mkdir -p "$JSON_DIR" "$EXP/logs"

export PYTHONPATH="$FL:$LIBERO${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME=/scratch/project_2019711/xyuan/hf_cache HF_HUB_OFFLINE=1
export MUJOCO_GL=egl TF_CPP_MIN_LOG_LEVEL=2 TOKENIZERS_PARALLELISM=false MKL_INTERFACE_LAYER=GNU

LIB="$LIBERO/libero/libero"; mkdir -p ~/.libero
printf "benchmark_root: %s\nbddl_files: %s/bddl_files\ninit_states: %s/init_files\ndatasets: %s/../datasets\nassets: %s/assets\n" \
  "$LIB" "$LIB" "$LIB" "$LIB" "$LIB" > ~/.libero/config.yaml

echo "host=$(hostname) shard=$SH scenes=$SCENE_IDXS ckpt=$CKPT_DIR"
cd "$FL"
"$PY" "$EXP/flower/basket_grid_flower.py"
echo "EXIT=$?"
