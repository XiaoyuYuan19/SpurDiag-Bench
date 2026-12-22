#!/bin/bash
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=2:00:00
#SBATCH --output=${SPURDIAG_ROOT}/backbone/openvla/logs/basket_eval_%j.log
set -x
ROOT=${SPURDIAG_ROOT}
OV=$ROOT/backbone/openvla
LIBERO=$ROOT/backbone/openpi/third_party/libero
PY=$ROOT/backbone/univla/.venv/bin/python
export PYTHONPATH="$OV:$OV/_deps:$LIBERO:$PYTHONPATH"
export HF_HOME=${HF_HOME} HF_HUB_OFFLINE=1
export MUJOCO_GL=egl TF_CPP_MIN_LOG_LEVEL=2 TOKENIZERS_PARALLELISM=false MKL_INTERFACE_LAYER=GNU
LIB="$LIBERO/libero/libero"; mkdir -p ~/.libero
printf "benchmark_root: %s\nbddl_files: %s/bddl_files\ninit_states: %s/init_files\ndatasets: %s/../datasets\nassets: %s/assets\n" "$LIB" "$LIB" "$LIB" "$LIB" "$LIB" > ~/.libero/config.yaml
CKPT=${CKPT:?set CKPT}
SCENES=${SCENES:-0}
SAVE_VIDEO=${SAVE_VIDEO:-1}
OUT=${OUT:-results_grid}
VIDDIR=${VIDDIR:-videos_grid}
cd "$OV"
$PY $ROOT/experiments/35_openvla_official_basket/basket_grid_openvla.py \
  --ckpt "$CKPT" --scenes "$SCENES" --n_init 1 \
  --save_video $SAVE_VIDEO --out "$OUT" --viddir "$VIDDIR"
echo EXIT=$?
