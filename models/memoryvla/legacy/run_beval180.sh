#!/bin/bash
#SBATCH --account=project_2015603
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --array=0-17%6
#SBATCH --output=/scratch/project_2019711/xyuan/SpurDiag-Bench/experiments/34_memvla_official_basket/logs/beval_%A_%a.log
set -x
MEMVLA=/scratch/project_2019711/xyuan/SpurDiag-Bench/backbone/memvla
E34=/scratch/project_2019711/xyuan/SpurDiag-Bench/experiments/34_memvla_official_basket
LIBERO=/scratch/project_2019711/xyuan/SpurDiag-Bench/backbone/openpi/third_party/libero
export PYTHONPATH="$MEMVLA:$LIBERO:$PYTHONPATH"
export HF_HOME=/scratch/project_2019711/xyuan/hf_cache HF_HUB_OFFLINE=1
export MUJOCO_GL=egl TF_CPP_MIN_LOG_LEVEL=2 TOKENIZERS_PARALLELISM=false MKL_INTERFACE_LAYER=GNU
LIB="$LIBERO/libero/libero"; mkdir -p ~/.libero
printf "benchmark_root: %s\nbddl_files: %s/bddl_files\ninit_states: %s/init_files\ndatasets: %s/../datasets\nassets: %s/assets\n" "$LIB" "$LIB" "$LIB" "$LIB" "$LIB" > ~/.libero/config.yaml
PY=$MEMVLA/.venv/bin/python
CKPT=${CKPT:?}; UNNORM=${UNNORM:-spurdiag_basket_no_noops}; OUT=${OUT:?}
PORT=$((29700 + ${SLURM_ARRAY_TASK_ID:-0}))
NSC=${NSC:-10}; S=$(( ${SLURM_ARRAY_TASK_ID:-0} * NSC )); SCENES=${SCENES_OVERRIDE:-$(seq $S $((S+NSC-1)) | tr "\n" " ")}
cd $MEMVLA
$PY deploy.py --saved_model_path $CKPT --unnorm_key $UNNORM --adaptive_ensemble_alpha 0.1     --cfg_scale 1.5 --port $PORT --action_chunking --action_chunking_window 8 &
DPID=$!
for i in $(seq 1 180); do
  code=$(curl -s -o /dev/null -w '%{http_code}' -X POST http://localhost:$PORT/process_frame 2>/dev/null)
  [ -n "$code" ] && [ "$code" != '000' ] && { echo "[ready] http $code after $((i*10))s"; break; }
  kill -0 $DPID 2>/dev/null || { echo '[ERR] deploy died'; exit 1; }
  sleep 10
done
echo "[beval] scenes=$SCENES -> $OUT"
$PY $E34/basket_grid_memvla.py --port $PORT --scenes "$SCENES" --out $OUT
echo "[done] kill $DPID"; kill $DPID 2>/dev/null; echo EXIT=$?
