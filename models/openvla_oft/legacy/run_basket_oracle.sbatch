#!/bin/bash
# Playbook step 3 oracle: official OFT recipe, only dataset swapped.
# From released OFT-object PT, data = spurdiag_basket_no_noops 1.1.0 (4x).
# Same 8 GPU / batch 8 / 150005 / L1 / 2 img+proprio as run_fidelity_object.sbatch.
# Does not cancel 19968380 or 19970199. Separate run dir.
#SBATCH --job-name=oft-bsk-ora
#SBATCH --account=ellis_users
#SBATCH --partition=gpu-h200-141g-ellis
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=512G
#SBATCH --time=4-00:00:00
#SBATCH --output=/scratch/cs/sentientai-behavior/xyuan/SpurDiag-Bench/experiments/38_openvla_oft_official_basket/logs/bsk_ora_%j.out
#SBATCH --error=/scratch/cs/sentientai-behavior/xyuan/SpurDiag-Bench/experiments/38_openvla_oft_official_basket/logs/bsk_ora_%j.err

set -euo pipefail
EXP="/scratch/cs/sentientai-behavior/xyuan/SpurDiag-Bench/experiments/38_openvla_oft_official_basket"
ROOT="/scratch/cs/sentientai-behavior/xyuan/SpurDiag-Bench"
# shellcheck disable=SC1091
source "$ROOT/env.sh"

echo "host=$(hostname) date=$(date -Is) ngpu=$(nvidia-smi -L | wc -l)"
nvidia-smi -L

module load cuda/12.6.2 || true
PY="$OPENVLA_OFT_ROOT/envs/openvla-oft/bin/python"
TRUN="$OPENVLA_OFT_ROOT/envs/openvla-oft/bin/torchrun"

if ! "$PY" -c "import flash_attn" 2>/dev/null; then
  echo "installing flash-attn"
  "$PY" -m pip install packaging ninja
  if ! MAX_JOBS=8 "$PY" -m pip install "flash-attn==2.5.5" --no-build-isolation; then
    echo "flash-attn 2.5.5 failed; trying latest"
    MAX_JOBS=8 "$PY" -m pip install flash-attn --no-build-isolation || echo "flash-attn install failed; continuing (sdpa fallback)"
  fi
fi
"$PY" -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
"$PY" -c "import flash_attn; print(flash_attn.__version__)" || echo "no flash_attn"

cd "$OPENVLA_OFT_ROOT"
export PYTHONPATH="$OPENVLA_OFT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
unset TRANSFORMERS_CACHE
export WANDB_MODE=offline
export WANDB_DIR="$EXP/wandb_basket_oracle"
mkdir -p "$WANDB_DIR" "$EXP/runs/basket_oracle" "$EXP/logs"
export TOKENIZERS_PARALLELISM=false

CKPT=/scratch/cs/sentientai-behavior/xyuan/hf_cache/hub/models--moojink--openvla-7b-oft-finetuned-libero-object/snapshots/4c89574e1c538b6c102f43f0526d60a9d3650148
RUN_DIR="$EXP/runs/basket_oracle"
echo "CKPT=$CKPT RUN_DIR=$RUN_DIR dataset=spurdiag_basket_no_noops"

"$TRUN" --standalone --nnodes 1 --nproc-per-node 8 vla-scripts/finetune.py \
  --vla_path "$CKPT" \
  --data_root_dir "$TFDS_DATA_DIR" \
  --dataset_name spurdiag_basket_no_noops \
  --run_root_dir "$RUN_DIR" \
  --use_l1_regression True \
  --use_diffusion False \
  --use_film False \
  --num_images_in_input 2 \
  --use_proprio True \
  --batch_size 8 \
  --learning_rate 5e-4 \
  --num_steps_before_decay 100000 \
  --max_steps 150005 \
  --save_freq 10000 \
  --save_latest_checkpoint_only False \
  --image_aug True \
  --lora_rank 32 \
  --wandb_entity yuanx4 \
  --wandb_project oft-basket-oracle \
  --run_id_note parallel_dec--8_acts_chunk--continuous_acts--L1_regression--3rd_person_img--wrist_img--proprio_state--basket_oracle
