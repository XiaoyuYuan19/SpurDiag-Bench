#!/bin/bash
#SBATCH --account=project_2015603
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=6:00:00
#SBATCH --output=run_23_%x.log
# exp23: place-in-basket fine-tune on HELD-OUT data (hole excluded). Train to 6000 steps but
# checkpoints are saved+kept at 2000/4000/6000 (save_interval=keep_period=2000) so one job gives
# multiple eval points cheaply (early-2000 vs converged-6000).
#   CONFIG=pi05_libero_basket_frozenact -> FREEZE action expert + Gemma-2B base (train Gemma-LoRA + SigLIP + proj)
#   CONFIG=pi05_libero_basket_lora      -> TRAIN action expert (LoRA freeze filter)
# Q: does an action-frozen V-L repair place-in-basket generalize into the never-trained hole?
# Pre-flight freeze check FIRST (exp15/exp18 lesson: never trust "frozen" without asserting it).
set -e
cd "$SLURM_SUBMIT_DIR"
source ../../env.sh
export WANDB_MODE=offline
PY="$OPENPI_ROOT/.venv/bin/python"
CFG="${CONFIG:?set CONFIG=pi05_libero_basket_frozenact|pi05_libero_basket_lora}"
EXP="${EXPNAME:?set EXPNAME}"
echo "=== [$CFG] pre-flight freeze check @ $(date +%T) ==="
$PY "$SLURM_SUBMIT_DIR/../18_1_train/check_freeze.py" "$CFG"
echo "=== [$CFG] TRAIN (exp=$EXP) @ $(date +%T) node=$(hostname) ==="
cd "$OPENPI_ROOT"
$PY scripts/train.py "$CFG" --exp-name "$EXP" --overwrite
echo "=== EXP23 TRAIN DONE [$CFG] @ $(date +%T) ==="
