#!/bin/bash
# Download Gate-A weights into xyuan/hf_cache, then symlink under
# backbone/rynnvla/rynnvla-002/ckpts/ (gitignored). ARM login or GPU node.
set -euo pipefail
ROOT=/scratch/project_2019711/xyuan/SpurDiag-Bench
source "$ROOT/env.sh"
RV=$ROOT/backbone/rynnvla
PY=$RV/.venv/bin/python
E=$ROOT/experiments/39_rynnvla_official_basket
mkdir -p "$E/logs" "$RV/rynnvla-002/ckpts"

arch=$(uname -m)
if [ "$arch" != "aarch64" ]; then
  echo "REFUSE: arch=$arch need aarch64"
  exit 2
fi
export HF_HOME="${HF_HOME:-/scratch/project_2019711/xyuan/hf_cache}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="$HF_HOME"
export HF_HUB_ENABLE_HF_TRANSFER=0
echo "HF_HOME=$HF_HOME"

export RV
"$PY" - <<'PY'
import os, json
from pathlib import Path
from huggingface_hub import snapshot_download

hf_home = os.environ["HF_HOME"]
rv = Path(os.environ["RV"])
ckpts = rv / "rynnvla-002" / "ckpts"
ckpts.mkdir(parents=True, exist_ok=True)
print("download into", hf_home)

print("[1] Object VLA ~14.1G  VLA_model_256/libero_object")
obj = Path(snapshot_download(
    repo_id="Alibaba-DAMO-Academy/RynnVLA-002",
    allow_patterns=["VLA_model_256/libero_object/**"],
    cache_dir=hf_home,
))
print("OBJ", obj)

print("[2] WorldVLA chameleon tokenizer + vqgan.ckpt ~0.28G")
tok = Path(snapshot_download(
    repo_id="Alibaba-DAMO-Academy/WorldVLA",
    allow_patterns=["chameleon/tokenizer/**"],
    cache_dir=hf_home,
))
print("TOK", tok)

print("[3] Lumina tokenizer json only (NOT the 14G safetensors)")
try:
    lum = Path(snapshot_download(
        repo_id="Alpha-VLLM/Lumina-mGPT-7B-768",
        allow_patterns=["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"],
        cache_dir=hf_home,
        revision="9624463a82ea5ce814af9b561dcd08a31082c3af",
    ))
except Exception as e:
    print("revision pin failed, using default ref:", e)
    lum = Path(snapshot_download(
        repo_id="Alpha-VLLM/Lumina-mGPT-7B-768",
        allow_patterns=["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"],
        cache_dir=hf_home,
    ))
print("LUM", lum)

def relink(link: Path, target: Path):
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(target.resolve())
    print("LINK", link, "->", target)

obj_dir = obj / "VLA_model_256" / "libero_object"
if not obj_dir.exists():
    # snapshot_download of a repo with allow_patterns still returns repo root
    cand = list(obj.rglob("model.safetensors.index.json"))
    assert cand, obj
    obj_dir = cand[0].parent
relink(ckpts / "libero_object", obj_dir)

tok_dir = tok / "chameleon" / "tokenizer"
if not (tok_dir / "vqgan.ckpt").exists():
    cand = list(tok.rglob("vqgan.ckpt"))
    assert cand, tok
    tok_dir = cand[0].parent
relink(ckpts / "chameleon" / "tokenizer", tok_dir)

lum_link = ckpts / "models--Alpha-VLLM--Lumina-mGPT-7B-768" / "snapshots" / "9624463a82ea5ce814af9b561dcd08a31082c3af"
relink(lum_link, lum)

need = [
    obj_dir / "model.safetensors.index.json",
    obj_dir / "config.json",
    tok_dir / "vqgan.ckpt",
    tok_dir / "vqgan.yaml",
    lum / "tokenizer.json",
]
for p in need:
    assert p.exists(), p
    print("OK", p, "bytes", p.stat().st_size)
print("SYMLINK_DONE")
PY
