#!/bin/bash
cd ${SPURDIAG_ROOT}/backbone/univla
export UV_CACHE_DIR=${SPURDIAG_SCRATCH}/uv_cache TMPDIR=${SPURDIAG_SCRATCH}/uv_tmp
UV=${HOME}/.local/share/bin/uv
set -x
$UV venv .venv --python 3.10 || exit 1
source .venv/bin/activate
$UV pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cu130 || exit 2
$UV pip install torchvision --index-url https://download.pytorch.org/whl/cu130 || echo WARN_torchvision
$UV pip install -e . 2>&1 | tail -30 || exit 3
$UV pip install "flash-attn==2.5.5" --no-build-isolation 2>&1 | tail -12 || echo FLASH_ATTN_FAILED
python -c "import torch,transformers,tensorflow as tf; print(\"OK torch\",torch.__version__,\"tf\",tf.__version__,\"tfm\",transformers.__version__)"
echo "[SETUP_DONE]"
