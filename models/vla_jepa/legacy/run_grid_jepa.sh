#!/bin/bash
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=2:00:00
#SBATCH --output=${SPURDIAG_ROOT}/experiments/25_vlajepa/logs/gjepa_%x_%j.log
set -x
VJ=${SPURDIAG_ROOT}/backbone/vla_jepa
UREPO=${SPURDIAG_ROOT}/backbone/univla
E25=${SPURDIAG_ROOT}/experiments/25_vlajepa
CKPT=${CKPT:?}; PORT=${PORT:-15100}; SCENES=${SCENES:-0 1 2 3 4 5}; NINIT=${NINIT:-1}
OUT=${OUT:-results_grid}; VID=${VID:-videos_grid}
export HF_HOME=${HF_HOME}
export UNIVLA_ATTN=sdpa TOKENIZERS_PARALLELISM=false TF_CPP_MIN_LOG_LEVEL=2
# ---- start JEPA model server (JEPA venv) ----
export PYTHONPATH="$VJ:$PYTHONPATH"
cd "$VJ"
"$VJ/.venv/bin/python" deployment/model_server/server_policy.py --ckpt_path "$CKPT" --port "$PORT" --cuda 0 &
SRV=$!
echo "server pid=$SRV port=$PORT"
# ---- client env: UniVLA venv + libero ----
source ${SPURDIAG_ROOT}/env.sh
export PYTHONPATH="$UREPO:$OPENPI_ROOT/third_party/libero:$PYTHONPATH"
export MUJOCO_GL=egl
LIB="$OPENPI_ROOT/third_party/libero/libero/libero"
mkdir -p ~/.libero
printf "benchmark_root: %s\nbddl_files: %s/bddl_files\ninit_states: %s/init_files\ndatasets: %s/../datasets\nassets: %s/assets\n" "$LIB" "$LIB" "$LIB" "$LIB" "$LIB" > ~/.libero/config.yaml
cd "$E25"
nvidia-smi --query-gpu=name --format=csv,noheader
"$UREPO/.venv/bin/python" "$E25/grid_eval_jepa.py" --ckpt "$CKPT" --port "$PORT" --scenes "$SCENES" --n_init "$NINIT" --out "$OUT" --viddir "$VID" --save_video ${SV:-1}
EC=$?
kill $SRV 2>/dev/null
echo "EXIT=$EC"
