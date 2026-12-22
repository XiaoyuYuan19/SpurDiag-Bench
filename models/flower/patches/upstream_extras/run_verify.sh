#!/bin/bash
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=1:30:00
#SBATCH --output=${SPURDIAG_ROOT}/backbone/flower/logs/verify_%j.log
set -x
FL=${SPURDIAG_ROOT}/backbone/flower
LIBERO=${SPURDIAG_ROOT}/backbone/openpi/third_party/libero
PY=$FL/.venv/bin/python
export PYTHONPATH="$FL:$LIBERO:$PYTHONPATH"
export HF_HOME=${HF_HOME} HF_HUB_OFFLINE=1
export MUJOCO_GL=egl TF_CPP_MIN_LOG_LEVEL=2 TOKENIZERS_PARALLELISM=false MKL_INTERFACE_LAYER=GNU
LIB="$LIBERO/libero/libero"; mkdir -p ~/.libero
printf "benchmark_root: %s\nbddl_files: %s/bddl_files\ninit_states: %s/init_files\ndatasets: %s/../datasets\nassets: %s/assets\n" "$LIB" "$LIB" "$LIB" "$LIB" "$LIB" > ~/.libero/config.yaml
cd "$FL"
$PY flower/evaluation/flower_eval_libero.py --config-name eval_verify
echo EVAL_EXIT=$?
