#!/bin/bash
#SBATCH --account=project_2015603
#SBATCH --partition=gpumedium
#SBATCH --nodes=1
#SBATCH --gres=gpu:gh200:4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/project_2019711/xyuan/SpurDiag-Bench/backbone/openvla/logs/repro_ft_%j.log
set -x
BB=/scratch/project_2019711/xyuan/SpurDiag-Bench/backbone; OV=$BB/openvla
LIBERO=$BB/openpi/third_party/libero
PY=$BB/univla/.venv/bin/python
export PYTHONPATH="$OV:$OV/_deps:$LIBERO:$PYTHONPATH"
export HF_HOME=/scratch/project_2019711/xyuan/hf_cache HF_HUB_OFFLINE=1
export WANDB_MODE=offline TOKENIZERS_PARALLELISM=false TF_CPP_MIN_LOG_LEVEL=2 TF_FORCE_GPU_ALLOW_GROWTH=true
cd "$OV"
$PY -m torch.distributed.run --standalone --nnodes 1 --nproc-per-node 4 \
  vla-scripts/finetune.py \
  --vla_path openvla/openvla-7b \
  --data_root_dir /scratch/project_2019711/xyuan/SpurDiag-Bench/datasets/tfds \
  --dataset_name libero_object_no_noops \
  --run_root_dir "$OV/repro_runs" \
  --batch_size 16 \
  --grad_accumulation_steps 2 \
  --learning_rate 5e-4 \
  --lora_rank 32 \
  --image_aug True \
  --max_steps 50000 \
  --save_steps 5000 \
  --save_latest_checkpoint_only False \
  --wandb_project spurdiag_openvla_repro \
  --wandb_entity none
echo EXIT=$?
