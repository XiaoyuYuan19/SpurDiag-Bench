#!/bin/bash
# exp47 #17 — DreamVLA 的 180x6 base eval。
# 用法: sbatch [--account=...] --export=ALL,TAG=base
#SBATCH --job-name=o47-sr180-dv
#SBATCH --account=project_2015603
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=4:00:00
#SBATCH --array=0-35
#SBATCH --output=/scratch/project_2019711/xyuan/SpurDiag-Bench/experiments/47_fig1a_repro/logs/%x_%A_%a.log

set -uo pipefail
ROOT=/scratch/project_2019711/xyuan/SpurDiag-Bench
EXP="$ROOT/experiments/47_fig1a_repro"
source "$ROOT/experiments/23_dreamvla/roihu_env.sh"

TAG=${TAG:?set TAG}
SH=${SLURM_ARRAY_TASK_ID:-0}
S=$(( SH * 5 ))
export SCENE_IDXS=$(seq -s, $S $((S+4)))
export JSON_DIR="$EXP/results/dreamvla/sr180_${TAG}"
export SPURDIAG_ROOT="$ROOT"
export SB="$ROOT"
export DREAMVLA_ROOT DREAMVLA_ASSETS
mkdir -p "$JSON_DIR" "$EXP/logs"

# libero 在 dreamvla env 里是 editable 装的，别把它的源码目录再塞进 PYTHONPATH（见 #16）
export PYTHONPATH="$DREAMVLA_ROOT"
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0
export TF_CPP_MIN_LOG_LEVEL=2 TOKENIZERS_PARALLELISM=false WANDB_MODE=offline

LIB="$ROOT/backbone/openpi/third_party/libero/libero/libero"; mkdir -p ~/.libero
printf "benchmark_root: %s\nbddl_files: %s/bddl_files\ninit_states: %s/init_files\ndatasets: %s/../datasets\nassets: %s/assets\n" \
  "$LIB" "$LIB" "$LIB" "$LIB" "$LIB" > ~/.libero/config.yaml

echo "host=$(hostname) shard=$SH scenes=$SCENE_IDXS"
cd "$DREAMVLA_ROOT"
"$DREAMVLA_PYTHON" "$EXP/dreamvla/basket_grid_dreamvla.py"
echo "EXIT=$?"
