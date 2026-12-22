"""FLOWER adapter: wraps the official `EvaluateLibero` observation processing and `model.step`.

Environment: FLOWER_ROOT (clone of flower_vla_calvin), CKPT_DIR (snapshot of
mbreuss/flower_libero_object). FLOWER's official LIBERO evaluation does not rotate the
image; that convention is kept.
"""
import os
import sys
from pathlib import Path

from spurdiag import layouts as L
from spurdiag.policy import Policy


class FlowerPolicy(Policy):
    def __init__(self, model, ev, embs):
        self.model, self.ev, self.embs = model, ev, embs

    def reset(self):
        self.model.reset()

    def act(self, obs, instruction):
        data, goal = self.ev.process_env_obs(obs, self.embs[instruction], instruction)
        return self.model.step(data, goal).cpu().numpy()


def make_policy(ckpt_dir=None, device="0", sampling_steps="4", **_):
    fl = Path(os.environ["FLOWER_ROOT"])
    sys.path.insert(0, str(fl))
    import hydra
    from pytorch_lightning import seed_everything
    from flower.evaluation.flower_eval_libero import EvaluateLibero
    from flower.evaluation.utils import get_default_mode_and_env
    from libero.lifelong.utils import get_task_embs

    ckpt_dir = Path(ckpt_dir or os.environ["CKPT_DIR"])
    device = int(device)
    overwrite = {"datamodule": {"datasets": {"lang_dataset": {"lang_folder": "lang_annotations"}}},
                 "model": {"num_sampling_steps": int(sampling_steps)}}
    seed_everything(0, workers=True)
    model, _, dm, _ = get_default_mode_and_env(
        str(ckpt_dir), str(ckpt_dir), str(ckpt_dir / "model.safetensors"),
        env=42, lang_embeddings=None, eval_cfg_overwrite=overwrite,
        device_id=device, prep_dm_and_deps=False)
    model = model.to(device).eval()
    ev = EvaluateLibero(model=model, transforms=hydra.utils.instantiate(dm.transforms),
                        log_dir=Path(os.environ.get("SPURDIAG_RESULTS", "results")) / "_flower_logs",
                        benchmark_name="libero_object", num_sequences=50, num_videos=0,
                        max_steps=L.MAX_STEPS, n_eval=1, task_embedding_format="clip", device=device)
    ev.setup()
    instrs = [L.instruction_for(t) for t in L.OBJECTS]
    embs = get_task_embs(ev.cfg, instrs)
    return FlowerPolicy(model, ev, {s: embs[i] for i, s in enumerate(instrs)})
