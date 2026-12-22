#!/usr/bin/env python3
"""exp47 #17 — DreamVLA 在 SpurDiag-Bench 180x6 上的 base eval。

复用 `23_dreamvla` 的模型侧组件（`DreamVLAPolicy` / `libero_obs_to_dreamvla`），
但**判据走 exp47 的 `common/basket180.py`**，和另外四个模型同一把尺子。

⚠️ 与 `23_dreamvla/rollout_grid.py` 的区别（故意的，不是 bug）：
  - 它一旦某步 contained 就 break 并记 success，等价于我们的 `ever_in`；
    我们报的是 **`final_in`**（末态在筐内），所以这里跑满 MAX_STEPS 不提前退出。
  - 它 max_steps 默认 600，我们协议是 400。
  - 它的 seed 是 `base + (scene*6+target)*n_init + init`，我们是固定 SEED=7（与
    basket_grid_oft.py 一致）。
指令串两边相同（`config.PROMPTS` == `basket180.instruction_for`），已核对。

env: SCENE_IDXS / JSON_DIR / DREAMVLA_ROOT / DREAMVLA_ASSETS / SPURDIAG_ROOT
"""
import os
import sys

import torch

# torch>=2.6 的 weights_only 默认值打不开 DreamVLA 的 .pth（见 dreamvla/official_object_shard.py）
_torch_load = torch.load
torch.load = lambda *a, **k: _torch_load(*a, **{**k, "weights_only": False})

ROOT = os.environ["SPURDIAG_ROOT"]
sys.path.insert(0, ROOT + "/experiments/23_dreamvla")
sys.path.insert(0, ROOT + "/experiments/47_fig1a_repro/common")

import basket180  # noqa: E402
from config import PROMPTS  # noqa: E402
from model_adapter import DreamVLAPolicy  # noqa: E402
from observation import libero_obs_to_dreamvla  # noqa: E402


class Adapter:
    def __init__(self, policy, ensembling_temp):
        self.p = policy
        self.temp = ensembling_temp

    def reset(self):
        self.p.reset()

    def act(self, obs, instruction):
        primary, wrist, state = libero_obs_to_dreamvla(obs)
        return self.p.predict_action(
            image=primary, wrist_image=wrist, state=state,
            prompt=instruction, ensembling_temp=self.temp,
        )


def main():
    json_dir = os.environ["JSON_DIR"]
    scene_idxs = basket180.parse_scene_idxs()
    dv_root = os.environ["DREAMVLA_ROOT"]
    assets = os.environ["DREAMVLA_ASSETS"]
    ckpt = os.environ.get("CKPT", f"{assets}/libero_obj_94.pth")
    temp = float(os.environ.get("ENSEMBLING_TEMP", 0.01))

    # 两边指令串必须一致，否则不是同一个实验
    for tgt in basket180.PB6:
        assert PROMPTS[tgt] == basket180.instruction_for(tgt), (tgt, PROMPTS[tgt])

    print(f"scenes={scene_idxs} ckpt={ckpt} temp={temp} json_dir={json_dir}", flush=True)
    with DreamVLAPolicy(
        root=dv_root,
        checkpoint=ckpt,
        vit_checkpoint=f"{assets}/vit_mae/mae_pretrain_vit_base.pth",
        device="cuda",
        bf16_vision_encoder=os.environ.get("BF16_VISION", "0") == "1",
    ) as policy:
        basket180.run_grid(Adapter(policy, temp), json_dir, scene_idxs)


if __name__ == "__main__":
    main()
