#!/bin/bash
#SBATCH --account=project_2015603
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --ntasks-per-node=1
#SBATCH --time=36:00:00
#SBATCH --output=/scratch/project_2019711/xyuan/SpurDiag-Bench/experiments/30_official_basket/logs/%x_%j.log
set -x
R=/scratch/project_2019711/xyuan/SpurDiag-Bench
VJ=$R/backbone/vla_jepa
source $R/env.sh
export PYTHONPATH="$VJ:$PYTHONPATH"
export HF_HOME=/scratch/project_2019711/xyuan/hf_cache
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
export WANDB_MODE=disabled
export LOSS_LOG=1
export WM_LOSS_W=0.1
export NCCL_ASYNC_ERROR_HANDLING=1
YAML=${YAML:?set YAML}
NPROC=${NPROC:-4}
NNODES=${SLURM_NNODES:-1}
if [ -n "$SMOKE_STEPS" ]; then
  TMP="$R/experiments/30_official_basket/config/_smoke_$(basename "$YAML")"
  sed -e "s/max_train_steps: [0-9]*/max_train_steps: $SMOKE_STEPS/" \
      -e "s/num_warmup_steps: [0-9]*/num_warmup_steps: 5/" \
      -e "s/^run_id: /run_id: smoke_/" "$YAML" > "$TMP"; YAML="$TMP"
  echo "### SMOKE config -> $YAML"
fi
cd "$VJ"
MASTER=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
export MASTER_ADDR=$MASTER MASTER_PORT=29513
echo "MASTER=$MASTER NNODES=$NNODES NPROC=$NPROC YAML=$YAML"
srun "$VJ/.venv/bin/torchrun" --nnodes "$NNODES" --nproc_per_node "$NPROC" \
  --rdzv_id "$SLURM_JOB_ID" --rdzv_backend c10d --rdzv_endpoint "$MASTER:$MASTER_PORT" \
  ./starVLA/training/train_starvla.py --config_yaml "$YAML"
echo "EXIT=$?"
