#!/bin/bash
# Example Slurm job: one model, one shard of layouts, one GPU. Adjust partition/account/time.
# Submit from the repository root after creating env.sh. Used for the 2026-12-22 UniVLA smoke test.
#SBATCH --job-name=spurdiag_eval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=4:00:00
#SBATCH --output=results/%x_%j.log
set -x
source env.sh
MODEL=${MODEL:-univla}
SCENES=${SCENES:-0-179} OUT=${OUT:-$SPURDIAG_RESULTS/$MODEL/base} bash models/$MODEL/eval.sh
python -m spurdiag.aggregate "${OUT:-$SPURDIAG_RESULTS/$MODEL/base}"
