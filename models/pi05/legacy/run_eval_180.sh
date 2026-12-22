#!/bin/bash
# pi0.5 180x6 grid SR + 7-DoF dump for D_var. NSC=2 -> array 0-89.
#SBATCH --account=project_2019711
#SBATCH --partition=gpularge
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1:00:00
#SBATCH --job-name=pi05_180
#SBATCH --output=/scratch/project_2019711/xyuan/SpurDiag-Bench/experiments/23_train/logs/%x_%A_%a.log
set -euo pipefail
cd /scratch/project_2019711/xyuan/SpurDiag-Bench
source env.sh
E23=experiments/23_train
E37=experiments/37_pi0_official_basket
TAG=${TAG:?}
CKPT=${CKPT:?}
CONFIG=${CONFIG:?}
NSC=${NSC:-2}
S=$(( ${SLURM_ARRAY_TASK_ID:-0} * NSC ))
SCENES=$(seq $S $((S+NSC-1)) | tr '\n' ' ')

ROOT=/scratch/project_2019711/xyuan/SpurDiag-Bench
OUT="$ROOT/experiments/23_train/eval/sr180_${TAG}"
ACT="$ROOT/experiments/23_train/eval/dvar_actions"
LIB="$OPENPI_ROOT/third_party/libero/libero/libero"
mkdir -p ~/.libero "$OUT" "$ACT" "$E23/logs"
printf 'benchmark_root: %s\nbddl_files: %s/bddl_files\ninit_states: %s/init_files\ndatasets: %s/../datasets\nassets: %s/assets\n' \
  "$LIB" "$LIB" "$LIB" "$LIB" "$LIB" > ~/.libero/config.yaml
export PYTHONPATH="${PYTHONPATH:-}:$OPENPI_ROOT/third_party/libero"
export MUJOCO_GL=egl
export XLA_FLAGS="--xla_gpu_enable_triton_gemm=false --xla_gpu_enable_command_buffer="
export XLA_PYTHON_CLIENT_PREALLOCATE=false
echo "TAG=$TAG CONFIG=$CONFIG SCENES=$SCENES account=${SLURM_JOB_ACCOUNT:-} part=${SLURM_JOB_PARTITION:-}"
test -d "$CKPT/params" || { echo "FATAL missing $CKPT/params"; exit 1; }

SRV="$OPENPI_ROOT/.venv/bin/python"
CLI="$OPENPI_ROOT/examples/libero/.venv/bin/python"
PORT=$((10000 + (${SLURM_JOB_ID:-$$} * 7 + ${SLURM_ARRAY_TASK_ID:-0}) % 40000))
SLOG="$E23/logs/serve180_${SLURM_JOB_ID:-$$}_${SLURM_ARRAY_TASK_ID:-x}.log"

"$SRV" "$E37/serve_pi0.py" --env LIBERO --port "$PORT" \
  policy:checkpoint --policy.config "$CONFIG" --policy.dir "$CKPT" \
  > "$SLOG" 2>&1 &
SPID=$!
trap 'kill $SPID 2>/dev/null || true' EXIT
for i in $(seq 1 120); do
  grep -q "listening" "$SLOG" 2>/dev/null && break
  kill -0 $SPID 2>/dev/null || { echo "server died"; tail -40 "$SLOG"; exit 1; }
  sleep 5
done
grep -qi "Loaded norm stats from" "$SLOG" || { echo "FATAL no norm stats"; grep -i "norm" "$SLOG" || true; exit 1; }
echo "server up :$PORT"
grep -i "norm stats" "$SLOG" || true

"$CLI" "$E23/basket_grid_pi05.py" --host 127.0.0.1 --port "$PORT" \
  --scenes "$SCENES" --n-init 1 --save-video 0 \
  --out "$OUT" --act-tag "$TAG" --actdir "$ACT"
echo DONE
