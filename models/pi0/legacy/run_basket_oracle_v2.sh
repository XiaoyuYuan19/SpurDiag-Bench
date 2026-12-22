#!/bin/bash
#SBATCH --account=project_2015603
#SBATCH --partition=gpumedium
#SBATCH --nodes=1
#SBATCH --gres=gpu:gh200:4
#SBATCH --cpus-per-task=32
#SBATCH --time=12:00:00
#SBATCH --job-name=pi0_basket_oracle
#SBATCH --output=/scratch/project_2019711/xyuan/SpurDiag-Bench/experiments/37_pi0_official_basket/logs/%x_%j.log
set -euo pipefail
cd /scratch/project_2019711/xyuan/SpurDiag-Bench
source env.sh

# Keep official pi0_libero norm stats; only the data repo_id changes.
mkdir -p "$OPENPI_ROOT/assets/pi0_libero/physical-intelligence"
ln -sfn "$OPENPI_DATA_HOME/openpi-assets/checkpoints/pi0_libero/assets/physical-intelligence/libero" \
  "$OPENPI_ROOT/assets/pi0_libero/physical-intelligence/libero"

export XLA_FLAGS="--xla_gpu_enable_triton_gemm=false --xla_gpu_enable_command_buffer="
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
export WANDB_MODE=disabled

cd "$OPENPI_ROOT"
echo "devices=$(nvidia-smi -L | wc -l)"
echo "CKPT_START=$OPENPI_DATA_HOME/openpi-assets/checkpoints/pi0_libero/params"

XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
  "$OPENPI_ROOT/.venv/bin/python" scripts/train.py pi0_libero \
  --exp_name=basket_oracle_v2 \
  --data.repo-id=local/spurdiag_basket_v2_no_noops_1.0.0_lerobot \
  --data.assets.asset-id=physical-intelligence/libero \
  --weight-loader.params-path="$OPENPI_DATA_HOME/openpi-assets/checkpoints/pi0_libero/params" \
  --save-interval=5000 \
  --no-wandb-enabled --resume
