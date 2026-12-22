#!/bin/bash
#SBATCH --account=project_2015603
#SBATCH --partition=gpularge
#SBATCH --nodes=2
#SBATCH --gres=gpu:gh200:4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --time=36:00:00
#SBATCH --output=/scratch/project_2019711/xyuan/SpurDiag-Bench/experiments/33_univla_official_basket/logs/%x_%j.log
set -x
REPO=/scratch/project_2019711/xyuan/SpurDiag-Bench/backbone/univla
CK=$REPO/checkpoints
E33=/scratch/project_2019711/xyuan/SpurDiag-Bench/experiments/33_univla_official_basket
export HF_HOME=/scratch/project_2019711/xyuan/hf_cache HF_HUB_OFFLINE=1
export UNIVLA_ATTN=sdpa WANDB_MODE=offline TOKENIZERS_PARALLELISM=false
export TF_CPP_MIN_LOG_LEVEL=2 TF_FORCE_GPU_ALLOW_GROWTH=true OMP_NUM_THREADS=8 NCCL_ASYNC_ERROR_HANDLING=1

# Same official recipe, retrained on the regenerated (MimicGen+DART) demos.
# DATA_ROOT defaults to datasets/tfds_v2 so it can never pick up the v1 build.
# Official recipe (eff batch 128 = 8GPU x b8 x ga2), 30k steps, on basket 4x decorrelated-holeout.
# FREEZE_AD=False -> oracle arm (trainable action head) ; True -> frozen-action arm (probe/mechanism).
FREEZE_AD=${FREEZE_AD:-False}
NOTE=${NOTE:-basket_oracle_v2}
DSET=${DSET:-spurdiag_basket_no_noops}
MAX_STEPS=${MAX_STEPS:-30000}
SAVE_STEPS=${SAVE_STEPS:-5000}
VLA_PATH=${VLA_PATH:-$CK/univla-7b-224-sft-libero/univla-libero-object}

cd "$REPO"
MASTER=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
export MASTER_ADDR=$MASTER MASTER_PORT=29541
echo "MASTER=$MASTER nodes=$SLURM_JOB_NODELIST NOTE=$NOTE FREEZE_AD=$FREEZE_AD DSET=$DSET"

srun "$REPO/.venv/bin/torchrun" \
  --nnodes 2 --nproc_per_node 4 \
  --rdzv_id "$SLURM_JOB_ID" --rdzv_backend c10d --rdzv_endpoint "$MASTER:$MASTER_PORT" \
  vla-scripts/finetune_libero.py \
  --vla_path "$VLA_PATH" \
  --lam_path "$CK/univla-latent-action-model/lam-stage-2.ckpt" \
  --data_root_dir "${DATA_ROOT:-/scratch/project_2019711/xyuan/SpurDiag-Bench/datasets/tfds_v2}" \
  --dataset_name "$DSET" \
  --run_root_dir "$E33/runs" \
  --adapter_tmp_dir "$E33/adapter_tmp" \
  --freeze_action_decoder "$FREEZE_AD" \
  --run_id_note "$NOTE" \
  --use_lora True --lora_rank 32 \
  --batch_size 8 --grad_accumulation_steps 2 \
  --learning_rate 3.5e-4 --image_aug True \
  --max_steps $MAX_STEPS --save_steps $SAVE_STEPS --save_latest_checkpoint_only False \
  --shuffle_buffer_size 16000 --window_size 12
echo "EXIT=$?"
