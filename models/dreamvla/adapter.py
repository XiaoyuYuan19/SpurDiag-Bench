"""DreamVLA adapter: the paper's model-side wrapper (`official_adapter/`: official DreamVLA
imports, CLIP text encoding, MAE ViT, overlapping-chunk action ensemble with
ENSEMBLING_TEMP, observation translation) around the official DreamVLA code.

Environment: DREAMVLA_ROOT (clone of DreamVLA), DREAMVLA_ASSETS (directory with
`libero_obj_94.pth` and `vit_mae/mae_pretrain_vit_base.pth`), CKPT (default
`$DREAMVLA_ASSETS/libero_obj_94.pth`), ENSEMBLING_TEMP (default 0.01, official value).
"""
import os
import pathlib
import sys

import torch

from spurdiag import layouts as L
from spurdiag.policy import Policy

# torch >= 2.6 defaults to weights_only=True, which cannot load DreamVLA's .pth
_torch_load = torch.load
torch.load = lambda *a, **k: _torch_load(*a, **{**k, "weights_only": False})

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "official_adapter"))
from config import PROMPTS  # noqa: E402
from model_adapter import DreamVLAPolicy  # noqa: E402
from observation import libero_obs_to_dreamvla  # noqa: E402


class DreamVLAAdapter(Policy):
    def __init__(self, policy, ensembling_temp):
        self.p, self.temp = policy, ensembling_temp

    def reset(self):
        self.p.reset()

    def act(self, obs, instruction):
        primary, wrist, state = libero_obs_to_dreamvla(obs)
        return self.p.predict_action(image=primary, wrist_image=wrist, state=state,
                                     prompt=instruction, ensembling_temp=self.temp)


def make_policy(ckpt=None, ensembling_temp=None, **_):
    root, assets = os.environ["DREAMVLA_ROOT"], os.environ["DREAMVLA_ASSETS"]
    ckpt = ckpt or os.environ.get("CKPT", f"{assets}/libero_obj_94.pth")
    temp = float(ensembling_temp or os.environ.get("ENSEMBLING_TEMP", 0.01))
    for t in L.OBJECTS:
        assert PROMPTS[t] == L.instruction_for(t), (t, PROMPTS[t])
    policy = DreamVLAPolicy(root=root, checkpoint=ckpt,
                            vit_checkpoint=f"{assets}/vit_mae/mae_pretrain_vit_base.pth",
                            device="cuda", bf16_vision_encoder=os.environ.get("BF16_VISION", "0") == "1")
    return DreamVLAAdapter(policy, temp)
