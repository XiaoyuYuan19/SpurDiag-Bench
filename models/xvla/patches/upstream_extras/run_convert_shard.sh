#!/bin/bash
#SBATCH --account=project_2019711
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=2:00:00
#SBATCH --output=/scratch/project_2019711/xyuan/SpurDiag-Bench/backbone/xvla/logs/convert_%j.log
set -x
XV=/scratch/project_2019711/xyuan/SpurDiag-Bench/backbone/xvla
LIBERO=/scratch/project_2019711/xyuan/SpurDiag-Bench/backbone/openpi/third_party/libero
PY=$XV/.venv/bin/python
export PYTHONPATH="$XV:$LIBERO:$PYTHONPATH"
export MUJOCO_GL=egl TF_CPP_MIN_LOG_LEVEL=2 TOKENIZERS_PARALLELISM=false
LIB="$LIBERO/libero/libero"; mkdir -p ~/.libero
printf "benchmark_root: %s\nbddl_files: %s/bddl_files\ninit_states: %s/init_files\ndatasets: %s/../datasets\nassets: %s/assets\n" "$LIB" "$LIB" "$LIB" "$LIB" "$LIB" > ~/.libero/config.yaml
cd "$XV"
$PY /scratch/project_2019711/xyuan/SpurDiag-Bench/experiments/36_xvla_official_basket/convert_libero_to_xvla.py \
    --suite "${SUITE:-libero_object}" \
    --raw_dir "$RAW_DIR" --out_dir "$OUT_DIR" \
    --shard "$SHARD" --nshards "$NSHARDS"
