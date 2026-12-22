#!/bin/bash
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=4:00:00
#SBATCH --array=0-17%8
#SBATCH --output=${SPURDIAG_ROOT}/experiments/33_univla_official_basket/logs/%x_%A_%a.log
set -x
REPO=${SPURDIAG_ROOT}/backbone/univla
E24=${SPURDIAG_ROOT}/experiments/24_univla
E33=${SPURDIAG_ROOT}/experiments/33_univla_official_basket
source ${SPURDIAG_ROOT}/env.sh
export PYTHONPATH="$REPO:$OPENPI_ROOT/third_party/libero:$PYTHONPATH"
export MUJOCO_GL=egl UNIVLA_ATTN=sdpa TOKENIZERS_PARALLELISM=false TF_CPP_MIN_LOG_LEVEL=2
export HF_HOME=${HF_HOME} HF_HUB_OFFLINE=1
LIB="$OPENPI_ROOT/third_party/libero/libero/libero"; mkdir -p ~/.libero
printf "benchmark_root: %s\nbddl_files: %s/bddl_files\ninit_states: %s/init_files\ndatasets: %s/../datasets\nassets: %s/assets\n" "$LIB" "$LIB" "$LIB" "$LIB" "$LIB" > ~/.libero/config.yaml
CKPT=${CKPT:?}; AD=${AD:?}; OUT=${OUT:?}; mkdir -p "$OUT"
S=$(( SLURM_ARRAY_TASK_ID * 10 )); SCENES=$(seq $S $((S+9)) | tr "\n" " ")
echo "shard=$SLURM_ARRAY_TASK_ID scenes=$SCENES -> $OUT"
cd "$E24"
"$REPO/.venv/bin/python" "$E24/basket_grid_univla.py" --ckpt "$CKPT" --ad_path "$AD" --scenes "$SCENES" --n_init 1 --out "$OUT" --viddir "$OUT/vid" --save_video 0
echo "EXIT=$?"
