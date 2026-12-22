#!/bin/bash
#SBATCH --account=project_2015603
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=4:00:00
#SBATCH --output=/scratch/project_2019711/xyuan/SpurDiag-Bench/experiments/24_univla/logs/eval_%x_%j.log
set -x
REPO=/scratch/project_2019711/xyuan/SpurDiag-Bench/backbone/univla
E24=/scratch/project_2019711/xyuan/SpurDiag-Bench/experiments/24_univla
source /scratch/project_2019711/xyuan/SpurDiag-Bench/env.sh
export PYTHONPATH="$REPO:$OPENPI_ROOT/third_party/libero:$PYTHONPATH"
export MUJOCO_GL=egl
export UNIVLA_ATTN=sdpa
export HF_HOME=/scratch/project_2019711/xyuan/hf_cache
export TOKENIZERS_PARALLELISM=false
export TF_CPP_MIN_LOG_LEVEL=2

# ~/.libero/config.yaml points at the bddl/init/assets
LIB="$OPENPI_ROOT/third_party/libero/libero/libero"
mkdir -p ~/.libero
printf 'benchmark_root: %s\nbddl_files: %s/bddl_files\ninit_states: %s/init_files\ndatasets: %s/../datasets\nassets: %s/assets\n' \
    "$LIB" "$LIB" "$LIB" "$LIB" "$LIB" > ~/.libero/config.yaml

CKPT_DIR=${CKPT_DIR:?set CKPT_DIR}
AD_PATH=${AD_PATH:?set AD_PATH}
NOTE=${NOTE:-eval}
NTRIALS=${NTRIALS:-5}

cd "$E24"          # rollout videos land in $E24/rollouts
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

"$REPO/.venv/bin/python" "$REPO/experiments/robot/libero/run_libero_eval.py" \
  --pretrained_checkpoint "$CKPT_DIR" \
  --action_decoder_path "$AD_PATH" \
  --task_suite_name libero_object \
  --center_crop True \
  --num_trials_per_task "$NTRIALS" \
  --window_size 12 \
  --save_video True \
  --run_id_note "$NOTE" \
  --local_log_dir "$E24/eval_logs"
echo "EXIT=$?"
