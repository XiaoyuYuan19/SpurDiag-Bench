#!/bin/bash
# exp47 #14 — RynnVLA-002 的 180x6 base eval。
# 用法: sbatch [--account=...] --export=ALL,TAG=base
#SBATCH --job-name=o47-sr180-rynn
#SBATCH --account=project_2011211
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=6:00:00
#SBATCH --array=0-35
#SBATCH --output=/scratch/project_2019711/xyuan/SpurDiag-Bench/experiments/47_fig1a_repro/logs/%x_%A_%a.log

set -uo pipefail
ROOT=/scratch/project_2019711/xyuan/SpurDiag-Bench
EXP="$ROOT/experiments/47_fig1a_repro"
RV="$ROOT/backbone/rynnvla"
LIBERO="$ROOT/backbone/openpi/third_party/libero"
PY="$RV/.venv/bin/python"
CKPT="$RV/rynnvla-002/ckpts/libero_object"
TOK="$RV/rynnvla-002/ckpts/models--Alpha-VLLM--Lumina-mGPT-7B-768/snapshots/9624463a82ea5ce814af9b561dcd08a31082c3af"
YAML="$RV/rynnvla-002/configs/libero_object/his_2_third_view_wrist_w_state_5_256_nopretokenize.yaml"

TAG=${TAG:?set TAG}
SH=${SLURM_ARRAY_TASK_ID:-0}
S=$(( SH * 5 ))
export SCENE_IDXS=$(seq -s, $S $((S+4)))
export JSON_DIR="$EXP/results/rynnvla/sr180_${TAG}"
export RYNNVLA_ROOT="$RV"
export SPURDIAG_ROOT="$ROOT"
export SB="$ROOT"
# 官方 solver 的 configure_logger 直接往 output_dir 写 common.log，但不建目录
mkdir -p "$JSON_DIR" "$EXP/logs" "$JSON_DIR/_rynn_out_$SH"

[ "$(uname -m)" = aarch64 ] || { echo "REFUSE: need aarch64 GPU node"; exit 2; }
export PYTHONPATH="$RV:$RV/rynnvla-002:$LIBERO${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME=/scratch/project_2019711/xyuan/hf_cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export TF_CPP_MIN_LOG_LEVEL=2 TOKENIZERS_PARALLELISM=false
MP=$((29700 + SH))

LIB="$LIBERO/libero/libero"; mkdir -p ~/.libero
printf "benchmark_root: %s\nbddl_files: %s/bddl_files\ninit_states: %s/init_files\ndatasets: %s/../datasets\nassets: %s/assets\n" \
  "$LIB" "$LIB" "$LIB" "$LIB" "$LIB" > ~/.libero/config.yaml

cd "$RV/rynnvla-002/evals_libero"
echo "host=$(hostname) shard=$SH scenes=$SCENE_IDXS"
"$PY" -m torch.distributed.run --standalone --nproc_per_node=1 --master_port="$MP" \
  "$EXP/rynnvla/basket_grid_rynnvla.py" \
    --device 0 --task_suite_name libero_object \
    --his his_2_third_view_wrist_w_state \
    --no_auto_resume --resume_path "$CKPT" --tokenizer_path "$TOK" \
    --eval_only True --model_size 7B \
    --batch_size 4 --accum_iter 1 --epochs 1 --warmup_epochs 0.01 \
    --lr 5e-6 --min_lr 5e-6 --wd 0.1 --clip_grad 4 \
    --action_dim 7 --time_horizon 5 \
    --data_config_train "$YAML" --data_config_val_ind "$YAML" --data_config_val_ood "$YAML" \
    --cache_ann_on_disk --num_workers 4 --output_dir "$JSON_DIR/_rynn_out_$SH" \
    --checkpointing --max_seq_len 8192 --unmask_image_logits \
    --dropout 0.05 --z_loss_weight 1e-5 --ckpt_max_keep 0 --resolution 256
echo "EXIT=$?"
