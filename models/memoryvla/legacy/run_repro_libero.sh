#!/bin/bash
#SBATCH --account=project_2015603
#SBATCH --partition=gpularge
#SBATCH --nodes=2
#SBATCH --gres=gpu:gh200:4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=400G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/project_2019711/xyuan/SpurDiag-Bench/experiments/34_memvla_official_basket/logs/repro_%j.log
set -x
MEMVLA=/scratch/project_2019711/xyuan/SpurDiag-Bench/backbone/memvla
E34=/scratch/project_2019711/xyuan/SpurDiag-Bench/experiments/34_memvla_official_basket
export HF_HOME=/scratch/project_2019711/xyuan/hf_cache HF_HUB_OFFLINE=1
export WANDB_MODE=offline TOKENIZERS_PARALLELISM=false TF_CPP_MIN_LOG_LEVEL=2 TF_FORCE_GPU_ALLOW_GROWTH=true
export OMP_NUM_THREADS=8 NCCL_ASYNC_ERROR_HANDLING=1
BASE=$MEMVLA/pretrained/openvla-7b-prismatic/checkpoints/step-295000-epoch-40-loss=0.2200.pt
TFDS=/scratch/project_2019711/xyuan/SpurDiag-Bench/datasets/tfds
cd "$MEMVLA"
MASTER=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
export MASTER_ADDR=$MASTER MASTER_PORT=29537
echo "MASTER=$MASTER nodes=$SLURM_JOB_NODELIST"
srun "$MEMVLA/.venv/bin/python" -m torch.distributed.run \
  --nnodes 2 --nproc_per_node 4 \
  --rdzv_id "$SLURM_JOB_ID" --rdzv_backend c10d --rdzv_endpoint "$MASTER:$MASTER_PORT" \
  train.py \
  --pretrained_checkpoint "$BASE" \
  --vla.type "prism-dinosiglip-224px+oxe+diffusion" \
  --vla.data_mix libero_object_no_noops \
  --vla.expected_world_size 8 \
  --vla.per_device_batch_size 32 \
  --vla.global_batch_size 256 \
  --vla.learning_rate 2e-5 \
  --vla.max_steps 20000 \
  --vla.shuffle_buffer_size 128000 \
  --data_root_dir "$TFDS" \
  --run_root_dir "$E34/repro_runs" \
  --run_id_note officialrepro_object \
  --image_aug True \
  --save_interval 1000 \
  --repeated_diffusion_steps 4 \
  --future_action_window_size 15 \
  --action_model_type DiT-L \
  --dataloader_type group \
  --is_resume False \
  --hf_token hf_placeholder
echo EXIT=$?
