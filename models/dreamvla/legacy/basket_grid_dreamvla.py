#!/usr/bin/env python3
"""exp47 — DreamVLA base eval on SpurDiag-Bench 180x6.

Reuses the model-side components of `23_dreamvla` (`DreamVLAPolicy` / `libero_obs_to_dreamvla`),
but **the success criterion comes from exp47 `common/basket180.py`**, the same yardstick as the other four models.

Differences from `23_dreamvla/rollout_grid.py` (intentional, not bugs):
  - It breaks and records success as soon as a step is `contained`, i.e. our `ever_in`;
    we report **`final_in`** (in the basket at the final state), so here we run the full MAX_STEPS without early exit.
  - Its max_steps defaults to 600; our protocol is 400.
  - Its seed is `base + (scene*6+target)*n_init + init`; ours is fixed SEED=7 (same as
    basket_grid_oft.py).
The instruction strings are identical on both sides (`config.PROMPTS` == `basket180.instruction_for`), verified.

env: SCENE_IDXS / JSON_DIR / DREAMVLA_ROOT / DREAMVLA_ASSETS / SPURDIAG_ROOT
"""
import os
import sys

import torch

# the torch>=2.6 weights_only default cannot open DreamVLA .pth files (see dreamvla/official_object_shard.py)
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

    # instruction strings must match on both sides, otherwise it is not the same experiment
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
