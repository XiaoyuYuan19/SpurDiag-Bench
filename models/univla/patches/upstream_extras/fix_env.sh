#!/bin/bash
cd ${SPURDIAG_ROOT}/backbone/univla
export UV_CACHE_DIR=${SPURDIAG_SCRATCH}/uv_cache TMPDIR=${SPURDIAG_SCRATCH}/uv_tmp
UV=${HOME}/.local/share/bin/uv
source .venv/bin/activate
set -x
$UV pip install -e . 2>&1 | tail -50
$UV pip install "tensorflow-metadata==1.14.0" 2>&1 | tail -5
python -c "import torch,transformers,timm,peft,tensorflow as tf,tensorflow_datasets as tfds,draccus; print(\"ENV_OK torch\",torch.__version__,\"tfm\",transformers.__version__,\"tf\",tf.__version__)"
echo "[ENV_FIX_DONE]"
