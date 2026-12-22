#!/usr/bin/env python3
"""exp47 — FLOWER base eval on SpurDiag-Bench 180x6.

Scenes / success criterion / MAX_STEPS come from common/basket180.py (same yardstick as the seven models in Table 2);
observation preprocessing, CLIP task embedding and action output all go through FLOWER's own official `EvaluateLibero`
methods, nothing home-made -- including "no image flip", which is the convention of the official FLOWER eval.

env: SCENE_IDXS / JSON_DIR / CKPT_DIR / FLOWER_ROOT / SPURDIAG_ROOT
"""
import os
import sys
from pathlib import Path

FL = Path(os.environ["FLOWER_ROOT"])
sys.path.insert(0, str(FL))
sys.path.insert(0, os.environ["SPURDIAG_ROOT"] + "/experiments/47_fig1a_repro/common")

import hydra  # noqa: E402
import numpy as np  # noqa: E402
from pytorch_lightning import seed_everything  # noqa: E402

import basket180  # noqa: E402
from flower.evaluation.flower_eval_libero import EvaluateLibero  # noqa: E402
from flower.evaluation.utils import get_default_mode_and_env  # noqa: E402
from libero.lifelong.utils import get_task_embs  # noqa: E402


class FlowerPolicy:
    """Wrap FLOWER model.step into the reset()/act() interface expected by basket180."""

    def __init__(self, model, ev, embs):
        self.model, self.ev, self.embs = model, ev, embs

    def reset(self):
        self.model.reset()

    def act(self, obs, instruction):
        data, goal = self.ev.process_env_obs(obs, self.embs[instruction], instruction)
        return self.model.step(data, goal).cpu().numpy()


def main():
    ckpt_dir = Path(os.environ["CKPT_DIR"])
    json_dir = os.environ["JSON_DIR"]
    device = int(os.environ.get("DEVICE", 0))
    scene_idxs = basket180.parse_scene_idxs()

    overwrite = {
        "datamodule": {"datasets": {"lang_dataset": {"lang_folder": "lang_annotations"}}},
        "model": {"num_sampling_steps": int(os.environ.get("SAMPLING_STEPS", 4))},
    }

    seed_everything(0, workers=True)
    model, _, dm, _ = get_default_mode_and_env(
        str(ckpt_dir), str(ckpt_dir), str(ckpt_dir / "model.safetensors"),
        env=42, lang_embeddings=None, eval_cfg_overwrite=overwrite,
        device_id=device, prep_dm_and_deps=False,
    )
    model = model.to(device).eval()

    ev = EvaluateLibero(
        model=model,
        transforms=hydra.utils.instantiate(dm.transforms),
        log_dir=Path(json_dir) / "_flower_logs",
        benchmark_name="libero_object",
        num_sequences=50, num_videos=0,
        max_steps=basket180.MAX_STEPS, n_eval=1,
        task_embedding_format="clip", device=device,
    )
    ev.setup()

    # our 6 instructions must be embedded with the same CLIP encoder FLOWER uses
    instrs = [basket180.instruction_for(t) for t in basket180.PB6]
    embs = get_task_embs(ev.cfg, instrs)
    emb_by_text = {s: embs[i] for i, s in enumerate(instrs)}
    print(f"scenes={scene_idxs} json_dir={json_dir}", flush=True)

    basket180.run_grid(FlowerPolicy(model, ev, emb_by_text), json_dir, scene_idxs)


if __name__ == "__main__":
    main()
