#!/bin/bash
# MASK-ROTATION diagnostic probe (chunk[:,3:6]=0). NOT a benchmark number.
# Full 180 bddl x 6 targets. One array task per scene (6 rollouts each) -> --array=0-179.
# maskrot script lives OUTSIDE the repo on purpose; do not git add it.
#SBATCH --account=project_2019711
#SBATCH --partition=gpularge
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0:30:00
#SBATCH --job-name=pi0_180mask
#SBATCH --output=/scratch/project_2019711/xyuan/SpurDiag-Bench/experiments/37_pi0_official_basket/logs/%x_%A_%a.log
set -euo pipefail
cd /scratch/project_2019711/xyuan/SpurDiag-Bench
source env.sh
E=experiments/37_pi0_official_basket
EABS=/scratch/project_2019711/xyuan/SpurDiag-Bench/$E
TAG=${TAG:?set TAG}
CKPT=${CKPT:?repo-root-relative or absolute checkpoint dir}
CONFIG=${CONFIG:?}

SCENES="${SLURM_ARRAY_TASK_ID:?this script is array-only, --array=0-179}"

OUT="$EABS/eval/s180_mask_${TAG}"
LIB="$OPENPI_ROOT/third_party/libero/libero/libero"
mkdir -p ~/.libero "$OUT" "$E/logs"
printf 'benchmark_root: %s\nbddl_files: %s/bddl_files\ninit_states: %s/init_files\ndatasets: %s/../datasets\nassets: %s/assets\n' \
  "$LIB" "$LIB" "$LIB" "$LIB" "$LIB" > ~/.libero/config.yaml
export PYTHONPATH="${PYTHONPATH:-}:$OPENPI_ROOT/third_party/libero"
export MUJOCO_GL=egl
export XLA_FLAGS="--xla_gpu_enable_triton_gemm=false --xla_gpu_enable_command_buffer="
export XLA_PYTHON_CLIENT_PREALLOCATE=false
echo "TAG=$TAG CKPT=$CKPT CONFIG=$CONFIG SCENE=$SCENES"
test -d "$CKPT/params" || { echo "FATAL: missing $CKPT/params"; exit 1; }

SRV="$OPENPI_ROOT/.venv/bin/python"
CLI="$OPENPI_ROOT/examples/libero/.venv/bin/python"
PORT=$((10000 + (${SLURM_JOB_ID:-$$} * 7 + ${SLURM_ARRAY_TASK_ID:-0}) % 40000))

"$SRV" "$E/serve_pi0.py" --env LIBERO --port "$PORT" \
  policy:checkpoint --policy.config "$CONFIG" --policy.dir "$CKPT" \
  > "$E/logs/serve_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-x}.log" 2>&1 &
SPID=$!
trap 'kill $SPID 2>/dev/null || true' EXIT
for i in $(seq 1 120); do
  grep -q "listening" "$E/logs/serve_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-x}.log" 2>/dev/null && break
  kill -0 $SPID 2>/dev/null || { echo "server died"; tail -40 "$E/logs/serve_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-x}.log"; exit 1; }
  sleep 5
done
grep -q "Loaded norm stats from" "$E/logs/serve_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-x}.log" \
  || { echo "FATAL: norm stats not loaded"; exit 1; }
echo "server up"

# absolute --out: the maskrot script resolves a relative --out against ITS OWN dir (outside the repo)
"$CLI" /scratch/project_2019711/xyuan/basket_grid_pi0_maskrot.py --host 127.0.0.1 --port "$PORT" \
  --scenes "$SCENES" --n-init 1 --save-video 0 --out "$OUT"
echo DONE
