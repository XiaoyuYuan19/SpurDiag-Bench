#!/bin/bash
cd /scratch/project_2019711/xyuan/SpurDiag-Bench/backbone/univla
export UV_CACHE_DIR=/scratch/project_2019711/xyuan/uv_cache TMPDIR=/scratch/project_2019711/xyuan/uv_tmp
UV=/users/xyuan/.local/share/bin/uv
set -x
$UV venv .venv-rlds --python 3.10 || exit 1
source .venv-rlds/bin/activate
$UV pip install "tensorflow==2.15.0" "tensorflow_datasets==4.9.3" "numpy==1.26.4" pillow tqdm 2>&1 | tail -20
python -c "import tensorflow as tf, tensorflow_datasets as tfds; print(\"RLDS_ENV_OK tf\",tf.__version__,\"tfds\",tfds.__version__)"
echo "[RLDS_DONE]"
