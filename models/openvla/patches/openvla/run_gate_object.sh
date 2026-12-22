#!/bin/bash
#SBATCH --account=project_2015603
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=6:00:00
#SBATCH --output=/scratch/project_2019711/xyuan/SpurDiag-Bench/backbone/openvla/logs/gate_object_%j.log
set -x
OV=/scratch/project_2019711/xyuan/SpurDiag-Bench/backbone/openvla
UNIVLA=/scratch/project_2019711/xyuan/SpurDiag-Bench/backbone/univla
LIBERO=/scratch/project_2019711/xyuan/SpurDiag-Bench/backbone/openpi/third_party/libero
export PYTHONPATH="$OV:$OV/_deps:$LIBERO:$PYTHONPATH"
export HF_HOME=/scratch/project_2019711/xyuan/hf_cache HF_HUB_OFFLINE=1
export MUJOCO_GL=egl TF_CPP_MIN_LOG_LEVEL=2 TOKENIZERS_PARALLELISM=false MKL_INTERFACE_LAYER=GNU
LIB="$LIBERO/libero/libero"; mkdir -p ~/.libero
printf "benchmark_root: %s\nbddl_files: %s/bddl_files\ninit_states: %s/init_files\ndatasets: %s/../datasets\nassets: %s/assets\n" "$LIB" "$LIB" "$LIB" "$LIB" "$LIB" > ~/.libero/config.yaml
PY=$UNIVLA/.venv/bin/python
cd "$OV"
$PY experiments/robot/libero/run_libero_eval.py \
  --model_family openvla \
  --pretrained_checkpoint openvla/openvla-7b-finetuned-libero-object \
  --task_suite_name libero_object \
  --center_crop True \
  --num_trials_per_task 20 \
  --local_log_dir "$OV/logs" \
  --seed 7
echo EXIT=$?
