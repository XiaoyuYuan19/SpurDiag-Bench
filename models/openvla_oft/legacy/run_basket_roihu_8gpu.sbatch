#!/bin/bash
# OFT 8-GPU (2 nodes x 4 GH200). Official: batch8 x 8gpu x accum1 = eff64.
#SBATCH --job-name=oft-bsk8
#SBATCH --account=project_2019711
#SBATCH --partition=gpularge
#SBATCH --nodes=2
#SBATCH --gres=gpu:gh200:4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=868344M
#SBATCH --time=36:00:00
#SBATCH --output=/scratch/project_2019711/xyuan/SpurDiag-Bench/experiments/38_openvla_oft_official_basket/logs/%x_%j.log

set -euo pipefail
ROOT=/scratch/project_2019711/xyuan/SpurDiag-Bench
EXP="$ROOT/experiments/38_openvla_oft_official_basket"
source "$ROOT/env.sh"

FREEZE_AD=${FREEZE_AD:-False}
FREEZE_LORA=${FREEZE_LORA:-False}
USE_L1=${USE_L1:-True}
USE_DIFFUSION=${USE_DIFFUSION:-False}
USE_PROPRIO=${USE_PROPRIO:-False}
FREEZE_LAST_N=${FREEZE_LAST_N:-0}
NOTE=${NOTE:-basket_noprop_ora_pt}
DSET=${DSET:-spurdiag_basket_no_noops}
MAX_STEPS=${MAX_STEPS:-150005}
SAVE_FREQ=${SAVE_FREQ:-2000}
RESUME=${RESUME:-False}
RESUME_STEP=${RESUME_STEP:-0}
NGPU=8
ACCUM=1
MASTER_PORT=${MASTER_PORT:-29500}

BASE_REPO="$HF_HOME/hub/models--moojink--openvla-7b-oft-finetuned-libero-object"
DEFAULT_VLA=$(ls -d "$BASE_REPO"/snapshots/* 2>/dev/null | head -n1)
VLA_PATH=${VLA_PATH:-$DEFAULT_VLA}

VENV="$ROOT/backbone/univla/.venv"
TRUN="$VENV/bin/torchrun"
export PYTHONPATH="$ROOT/backbone/openvla-oft:$ROOT/backbone/openvla-oft/_deps:$ROOT/backbone/openvla/_deps${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 WANDB_MODE=offline
export WANDB_DIR="$EXP/wandb_${NOTE}"
export TOKENIZERS_PARALLELISM=false
export TF_CPP_MIN_LOG_LEVEL=2 TF_FORCE_GPU_ALLOW_GROWTH=true OMP_NUM_THREADS=8
export NCCL_ASYNC_ERROR_HANDLING=1
mkdir -p "$WANDB_DIR" "$EXP/runs/$NOTE" "$EXP/logs"
RUN_DIR="$EXP/runs/$NOTE"

echo "host=$(hostname) date=$(date -Is) nodes=$SLURM_JOB_NODELIST"
nvidia-smi -L || true
echo "USE_L1=$USE_L1 USE_PROPRIO=$USE_PROPRIO NOTE=$NOTE FREEZE_AD=$FREEZE_AD DSET=$DSET MAX_STEPS=$MAX_STEPS SAVE_FREQ=$SAVE_FREQ"
echo "VLA_PATH=$VLA_PATH NGPU=$NGPU ACCUM=$ACCUM eff-batch=$((8 * ACCUM * NGPU))"

cd "$ROOT/backbone/openvla-oft"
RESUME_ARGS=()
if [ "$RESUME" = "True" ]; then
  RESUME_ARGS=(--resume True --resume_step "$RESUME_STEP")
fi
MASTER=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
export MASTER_ADDR=$MASTER MASTER_PORT
echo "MASTER=$MASTER port=$MASTER_PORT"

srun "$TRUN" \
  --nnodes 2 --nproc_per_node 4 \
  --rdzv_id "$SLURM_JOB_ID" --rdzv_backend c10d --rdzv_endpoint "$MASTER:$MASTER_PORT" \
  vla-scripts/finetune.py \
  --vla_path "$VLA_PATH" \
  --data_root_dir "$TFDS_DATA_DIR" \
  --dataset_name "$DSET" \
  --run_root_dir "$RUN_DIR" \
  --use_l1_regression "$USE_L1" \
  --use_diffusion "$USE_DIFFUSION" \
  --use_film False \
  --num_images_in_input 2 \
  --use_proprio "$USE_PROPRIO" \
  --batch_size 8 \
  --grad_accumulation_steps "$ACCUM" \
  --learning_rate 5e-4 \
  --num_steps_before_decay 100000 \
  --max_steps "$MAX_STEPS" \
  --save_freq "$SAVE_FREQ" \
  --save_latest_checkpoint_only False \
  --image_aug True \
  --lora_rank 32 \
  --freeze_last_n_llm_layers "$FREEZE_LAST_N" \
  --freeze_action_head "$FREEZE_AD" \
  --freeze_lora "$FREEZE_LORA" \
  --wandb_entity yuanx4 \
  --wandb_project oft-basket \
  --run_id_note "${NOTE}--roihu-${NGPU}gpu" \
  "${RESUME_ARGS[@]}"
echo "EXIT=$? at $(date -Is)"
