#!/bin/bash
cd ${SPURDIAG_ROOT}/backbone/univla
export UV_CACHE_DIR=${SPURDIAG_SCRATCH}/uv_cache TMPDIR=${SPURDIAG_SCRATCH}/uv_tmp
UV=${HOME}/.local/share/bin/uv
set -x
$UV pip install --python .venv/bin/python "imageio[ffmpeg]" bddl easydict cloudpickle 2>&1 | tail -8
$UV pip install --python .venv/bin/python -e ${SPURDIAG_ROOT}/backbone/openpi/third_party/libero 2>&1 | tail -12
.venv/bin/python -c "import libero, robosuite, bddl; from libero.libero import benchmark; print('LIBERO_ENV_OK libero', libero.__file__)" 2>&1 | tail -4
echo "[LIBERO_DONE]"
