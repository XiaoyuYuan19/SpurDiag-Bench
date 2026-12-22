#!/bin/bash
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --time=6:00:00
#SBATCH --output=${SPURDIAG_ROOT}/experiments/24_univla/logs/ft_%x_%j.log
set -x
REPO=${SPURDIAG_ROOT}/backbone/univla
CK=$REPO/checkpoints
E24=${SPURDIAG_ROOT}/experiments/24_univla
export HF_HOME=${HF_HOME}
export UNIVLA_ATTN=sdpa
export WANDB_MODE=offline
export TOKENIZERS_PARALLELISM=false
export TF_CPP_MIN_LOG_LEVEL=2
export TF_FORCE_GPU_ALLOW_GROWTH=true
FREEZE_AD=${FREEZE_AD:-True}     # True=frozen-action arm, False=LoRA arm
NOTE=${NOTE:-basketfroz}
MAX_STEPS=${MAX_STEPS:-6000}
SAVE_STEPS=${SAVE_STEPS:-2000}
VLA_PATH=${VLA_PATH:-$CK/univla-7b-224-sft-libero/univla-libero-object}
cd "$REPO"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

$REPO/.venv/bin/torchrun --standalone --nnodes 1 --nproc-per-node 1 vla-scripts/finetune_libero.py \
  --vla_path "$VLA_PATH" \
  --lam_path "$CK/univla-latent-action-model/lam-stage-2.ckpt" \
  --data_root_dir ${SPURDIAG_ROOT}/datasets/tfds \
  --dataset_name ${DSET:-spurdiag_basket_no_noops} \
  --run_root_dir "$E24/runs" \
  --adapter_tmp_dir "$E24/adapter_tmp" \
  --freeze_action_decoder "$FREEZE_AD" \
  --run_id_note "$NOTE" \
  --use_lora True --lora_rank 32 \
  --batch_size 8 --grad_accumulation_steps 1 \
  --max_steps $MAX_STEPS --save_steps $SAVE_STEPS --save_latest_checkpoint_only False \
  --shuffle_buffer_size 16000 --window_size 12
echo "EXIT=$?"
