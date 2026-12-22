#!/bin/bash
# Layered ARM venv for RynnVLA-002. Does NOT touch univla/flower/oft venvs.
# Must run on aarch64 (Roihu GPU login or GPU compute). roihu-cpu is x86 = refuse.
#
# Rule: any uv pip extra MUST be --no-deps. Fairscale without --no-deps pulled
# torch 2.13 + numpy 2.x into this venv and broke the univla stack via the pth.
set -euo pipefail
ROOT=/scratch/project_2019711/xyuan/SpurDiag-Bench
RV=$ROOT/backbone/rynnvla
UV=/users/xyuan/.local/share/bin/uv
UNIVLA_PY=$ROOT/backbone/univla/.venv/bin/python
LIBERO=$ROOT/backbone/openpi/third_party/libero

arch=$(uname -m)
if [ "$arch" != "aarch64" ]; then
  echo "REFUSE: arch=$arch (need aarch64). Use ssh roihu or sbatch gpumedium, not roihu-cpu."
  exit 2
fi
if [ ! -x "$UNIVLA_PY" ]; then
  echo "REFUSE: univla python missing: $UNIVLA_PY"
  exit 2
fi
if [ ! -d "$RV/rynnvla-002" ]; then
  echo "REFUSE: clone missing $RV/rynnvla-002"
  exit 2
fi

export UV_CACHE_DIR=/scratch/project_2019711/xyuan/uv_cache
export UV_PYTHON_INSTALL_DIR=/scratch/project_2019711/xyuan/uv_python
export TMPDIR=/scratch/project_2019711/xyuan/uv_tmp
mkdir -p "$UV_CACHE_DIR" "$TMPDIR"

if [ ! -x "$RV/.venv/bin/python" ]; then
  echo "[1] create layered venv from univla python"
  "$UNIVLA_PY" -m venv --system-site-packages "$RV/.venv"
fi
PY=$RV/.venv/bin/python
SP=$RV/.venv/lib/python3.10/site-packages
mkdir -p "$SP"
echo "$ROOT/backbone/univla/.venv/lib/python3.10/site-packages" > "$SP/_univla_link.pth"
echo "[1] venv $PY"

echo "[2] editable xllmx + extras (--no-deps) into rynnvla venv only"
"$UV" pip install --python "$PY" -e "$RV"
"$UV" pip install --python "$PY" --no-deps fairscale "transformers==4.43.0" sentencepiece

echo "[3] import smoke (no flash-attn, no GPU required)"
export PYTHONPATH="$RV:$RV/rynnvla-002:$LIBERO"
"$PY" - <<'PY'
import torch, transformers, numpy
print("torch", torch.__version__, torch.__file__)
print("numpy", numpy.__version__, numpy.__file__)
print("transformers", transformers.__version__, transformers.__file__)
assert "univla" in torch.__file__, torch.__file__
assert numpy.__version__.startswith("1."), numpy.__version__
assert transformers.__version__.startswith("4.43"), transformers.__version__
from xllmx.solvers.pretrain import PretrainSolverBase_ck_action_head
from model import ChameleonXLLMXForConditionalGeneration_ck_action_head
from libero.libero import benchmark
print("action_head", ChameleonXLLMXForConditionalGeneration_ck_action_head)
print("libero", list(benchmark.get_benchmark_dict().keys())[:6])
print("RYNNVLA ENV OK")
PY

echo "[4] univla must stay 2.12 / 4.40"
"$UNIVLA_PY" -c "import torch,transformers,numpy; print(torch.__version__, transformers.__version__, numpy.__version__)"
echo SETUP_DONE
