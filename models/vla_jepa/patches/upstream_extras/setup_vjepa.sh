#!/bin/bash
cd /scratch/project_2019711/xyuan/SpurDiag-Bench/backbone/vla_jepa
export UV_CACHE_DIR=/scratch/project_2019711/xyuan/uv_cache TMPDIR=/scratch/project_2019711/xyuan/uv_tmp
UV=/users/xyuan/.local/share/bin/uv
set -x
$UV venv .venv --python 3.10 || exit 1
source .venv/bin/activate
echo "[1] torch 2.6 cu124"; $UV pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124 || { echo TORCH_CU124_FAIL; $UV pip install torch==2.6.0 torchvision==0.21.0 || exit 2; }
echo "[2] core"; $UV pip install "transformers==4.57.0" "accelerate==1.5.2" einops omegaconf qwen-vl-utils timm diffusers "pydantic==2.10.6" "numpy==1.26.4" "pyarrow==14.0.1" rich tiktoken transformers_stream_generator scipy pillow safetensors "numpydantic==1.6.9" 2>&1 | tail -15
echo "[3] risky (non-fatal each)"
$UV pip install "deepspeed==0.16.9" 2>&1 | tail -4 || echo DEEPSPEED_FAIL
$UV pip install "av==12.3.0" "eva-decord==0.6.1" 2>&1 | tail -4 || echo DECORD_FAIL
$UV pip install "albumentations==1.4.18" "fastparquet==2024.11.0" wandb tensorboard 2>&1 | tail -4 || echo AUX_FAIL
echo "[VERIFY]"; python -c "import torch,transformers,accelerate,diffusers; print('core OK torch',torch.__version__,'tfm',transformers.__version__)"
echo "[VJEPA_ENV_DONE]"
