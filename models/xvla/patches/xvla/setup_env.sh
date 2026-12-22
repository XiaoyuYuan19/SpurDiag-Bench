#!/bin/bash
set -x
BB=/scratch/project_2019711/xyuan/SpurDiag-Bench/backbone; XV=$BB/xvla; UV=/users/xyuan/.local/share/bin/uv
PY=$XV/.venv/bin/python
$UV pip install --python $PY timm==1.0.12 peft==0.17.1 accelerate==1.2.1 mmengine==0.10.5 safetensors==0.4.5 "fastapi" uvicorn==0.34.3 json_numpy==2.1.0 mediapy==1.2.4 av==15.0.0 2>&1 | tail -8
LIBERO=$BB/openpi/third_party/libero
PYTHONPATH=$XV:$LIBERO $PY -c "
import sys; [sys.path.insert(0,p) for p in [\"$LIBERO\",\"$XV\"]]
import timm, peft, accelerate, mmengine, fastapi, torch
print(\"timm\",timm.__version__,\"peft\",peft.__version__,\"accel\",accelerate.__version__,\"torch\",torch.__version__)
from libero.libero import benchmark
print(\"X-VLA ENV OK\")
" 2>&1 | tail -10
echo "XVLA_SETUP_DONE_EXIT=$?"
