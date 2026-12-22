#!/bin/bash
set -x
BB=/scratch/project_2019711/xyuan/SpurDiag-Bench/backbone; FL=$BB/flower; UV=/users/xyuan/.local/share/bin/uv
PY=$FL/.venv/bin/python
# 1) wait for venv copy
for i in $(seq 1 60); do [ -f $FL/venv_copy.log ] && grep -q COPY_DONE $FL/venv_copy.log && break; sleep 10; done
echo "copy ready"
# 2) filtered requirements (drop torch stack + find-links; keep ARM torch 2.12)
grep -vE "^(--find-links|torch==|torchvision|torchaudio|torch$)" $FL/requirements.txt > $FL/req_noTorch.txt
$UV pip install --python $PY -r $FL/req_noTorch.txt 2>&1 | tail -8
# 3) build vendored pyhash
cd $FL/pyhash-0.9.3 && $PY setup.py install 2>&1 | tail -4
# 4) import smoke test
LIBERO=$BB/openpi/third_party/libero
PYTHONPATH=$FL:$LIBERO $PY -c "
import sys; [sys.path.insert(0,p) for p in [\"$LIBERO\",\"$FL\"]]
import pytorch_lightning, hydra, torchsde, torchdiffeq, pyhash
print(\"PL\", pytorch_lightning.__version__, \"| torch kept:\", __import__(\"torch\").__version__)
from libero.libero import benchmark
from libero.lifelong.datasets import GroupedTaskDataset
import flower
print(\"FLOWER ENV OK\")
" 2>&1 | tail -12
echo "SETUP_DONE_EXIT=$?"
