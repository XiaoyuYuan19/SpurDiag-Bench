#!/bin/bash
# exp47 #12 / #23 — OpenVLA-OFT 与 Spatial-Forcing 的 180x6 base eval。
# 复用 exp38 的 basket_grid_oft.py（不改那个文件），结果落到 47 的 results 下。
# 用法: sbatch [--account=...] --export=ALL,MODEL=oft|spatialforcing,CKPT_SRC=<dir>,TAG=base[,USE_PROPRIO=..]
#SBATCH --job-name=o47-sr180
#SBATCH --account=project_2019711
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3:00:00
#SBATCH --array=0-35
#SBATCH --output=/scratch/project_2019711/xyuan/SpurDiag-Bench/experiments/47_fig1a_repro/logs/%x_%A_%a.log

set -uo pipefail
ROOT=/scratch/project_2019711/xyuan/SpurDiag-Bench
EXP="$ROOT/experiments/47_fig1a_repro"
E38="$ROOT/experiments/38_openvla_oft_official_basket"
source "$ROOT/env.sh"

CKPT_SRC=${CKPT_SRC:?set CKPT_SRC}
TAG=${TAG:?set TAG}
MODEL=${MODEL:-oft}
SH=${SLURM_ARRAY_TASK_ID:-0}
S=$(( SH * 5 ))
export SCENE_IDXS=$(seq -s, $S $((S+4)))

# 每片一份 checkpoint view：官方 loader 会改写 config.json 的 auto_map，多片同目录会打架。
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
# 见 #25：OFT 的 parallel decoding 需要 moojink transformers fork 的双向 attn。
# TF_FORK=1 时前置 fork 的 src，只影响本作业，不动任何 venv。
TF_PREFIX=""
if [ "${TF_FORK:-0}" = 1 ]; then TF_PREFIX="$EXP/transformers_oft_fork/src:"; fi
export PYTHONPATH="${TF_PREFIX}$ROOT/backbone/openvla-oft:$ROOT/backbone/openvla-oft/_deps:$ROOT/backbone/openvla/_deps:$OPENPI_ROOT/third_party/libero${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=egl TOKENIZERS_PARALLELISM=false TF_CPP_MIN_LOG_LEVEL=2
export HF_HOME=/scratch/project_2019711/xyuan/hf_cache HF_HUB_OFFLINE=1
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
