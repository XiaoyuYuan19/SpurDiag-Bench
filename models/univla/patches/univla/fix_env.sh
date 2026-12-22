#!/bin/bash
cd /scratch/project_2019711/xyuan/SpurDiag-Bench/backbone/univla
export UV_CACHE_DIR=/scratch/project_2019711/xyuan/uv_cache TMPDIR=/scratch/project_2019711/xyuan/uv_tmp
UV=/users/xyuan/.local/share/bin/uv
source .venv/bin/activate
set -x
$UV pip install -e . 2>&1 | tail -50
$UV pip install "tensorflow-metadata==1.14.0" 2>&1 | tail -5
python -c "import torch,transformers,timm,peft,tensorflow as tf,tensorflow_datasets as tfds,draccus; print(\"ENV_OK torch\",torch.__version__,\"tfm\",transformers.__version__,\"tf\",tf.__version__)"
echo "[ENV_FIX_DONE]"
