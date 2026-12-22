#!/bin/bash
#SBATCH --account=project_2015603
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=1:30:00
#SBATCH --output=/scratch/project_2019711/xyuan/SpurDiag-Bench/backbone/openvla/logs/evalckpt_%j.log
set -x
OV=/scratch/project_2019711/xyuan/SpurDiag-Bench/backbone/openvla
LIBERO=/scratch/project_2019711/xyuan/SpurDiag-Bench/backbone/openpi/third_party/libero
PY=/scratch/project_2019711/xyuan/SpurDiag-Bench/backbone/univla/.venv/bin/python
export PYTHONPATH="$OV:$OV/_deps:$LIBERO:$PYTHONPATH"
export HF_HOME=/scratch/project_2019711/xyuan/hf_cache HF_HUB_OFFLINE=1
export MUJOCO_GL=egl TF_CPP_MIN_LOG_LEVEL=2 TOKENIZERS_PARALLELISM=false MKL_INTERFACE_LAYER=GNU
LIB="$LIBERO/libero/libero"; mkdir -p ~/.libero
printf "benchmark_root: %s\nbddl_files: %s/bddl_files\ninit_states: %s/init_files\ndatasets: %s/../datasets\nassets: %s/assets\n" "$LIB" "$LIB" "$LIB" "$LIB" "$LIB" > ~/.libero/config.yaml
CKPT=${CKPT:?}
cd "$OV"
$PY experiments/robot/libero/run_libero_eval.py \
  --model_family openvla \
  --pretrained_checkpoint "$CKPT" \
  --task_suite_name libero_object \
  --center_crop True \
  --num_trials_per_task 1 \
  --local_log_dir "$OV/eval_ckpt_logs" \
  --seed 7
echo EXIT=$?
