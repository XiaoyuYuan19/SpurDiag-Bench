#!/bin/bash
#SBATCH --account=project_2015603
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=1:30:00
#SBATCH --output=/scratch/project_2019711/xyuan/SpurDiag-Bench/backbone/xvla/logs/verify_%j.log
set -x
XV=/scratch/project_2019711/xyuan/SpurDiag-Bench/backbone/xvla
LIBERO=/scratch/project_2019711/xyuan/SpurDiag-Bench/backbone/openpi/third_party/libero
PY=$XV/.venv/bin/python
export PYTHONPATH="$XV:$LIBERO:$PYTHONPATH"
export HF_HOME=/scratch/project_2019711/xyuan/hf_cache HF_HUB_OFFLINE=1
export MUJOCO_GL=egl TF_CPP_MIN_LOG_LEVEL=2 TOKENIZERS_PARALLELISM=false MKL_INTERFACE_LAYER=GNU
LIB="$LIBERO/libero/libero"; mkdir -p ~/.libero
printf "benchmark_root: %s\nbddl_files: %s/bddl_files\ninit_states: %s/init_files\ndatasets: %s/../datasets\nassets: %s/assets\n" "$LIB" "$LIB" "$LIB" "$LIB" "$LIB" > ~/.libero/config.yaml
cd "$XV"
PORT=8010; INFO=$XV/verify_out
rm -f $INFO/info.json
# start server
$PY -m deploy --model_path 2toINF/X-VLA-Libero --port $PORT --host 0.0.0.0 --disable_slurm --output_dir $INFO &
SRV=$!
# wait until /act responds (405 for GET = server up)
for i in $(seq 1 60); do
  code=$(curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:$PORT/act 2>/dev/null)
  echo "readiness poll $i: http=$code"
  [ "$code" != "000" ] && break
  sleep 10
done
# run client: libero_object, 1 episode/task = 10x1
$PY evaluation/libero/libero_client.py --server_ip 127.0.0.1 --server_port $PORT \
   --task_suites libero_object --eval_time 1 --act_type abs --output_dir $XV/verify_out
echo CLIENT_EXIT=$?
kill $SRV 2>/dev/null
