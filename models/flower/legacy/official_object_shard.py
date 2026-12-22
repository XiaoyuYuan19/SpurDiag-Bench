#!/usr/bin/env python3
"""exp47 — FLOWER official LIBERO-Object, one task per shard.

backbone/flower untouched: use its `get_default_mode_and_env` + `EvaluateLibero` directly,
only narrow `all_tasks` to a single task and bypass the unconditional wandb.log in the official `start()`
(it is still called with log_wandb=False and crashes). Criterion is the success_rate returned by the official `evaluate_task`.

env: TASK_ID / OUT_JSON_DIR / N_EVAL(=50) / CKPT_DIR / FLOWER_ROOT
     LOAD_PRETRAINED  ("1"/"0"), default 1 = do not override the config shipped with the checkpoint
"""
import json
import os
import sys
from pathlib import Path

FL = Path(os.environ["FLOWER_ROOT"])
sys.path.insert(0, str(FL))

import hydra  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from pytorch_lightning import seed_everything  # noqa: E402

from flower.evaluation.flower_eval_libero import EvaluateLibero  # noqa: E402
from flower.evaluation.utils import get_default_mode_and_env  # noqa: E402


def main():
    task_id = int(os.environ["TASK_ID"])
    n_eval = int(os.environ.get("N_EVAL", 50))
    out_dir = Path(os.environ["OUT_JSON_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(os.environ["CKPT_DIR"])
    device = int(os.environ.get("DEVICE", 0))

    overwrite = {
        "datamodule": {"datasets": {"lang_dataset": {"lang_folder": "lang_annotations"}}},
        "model": {"num_sampling_steps": int(os.environ.get("SAMPLING_STEPS", 4))},
    }
    if os.environ.get("LOAD_PRETRAINED", "1") == "0":
        overwrite["model"]["load_pretrained"] = False

    seed_everything(0, workers=True)
    model, _, dm, _ = get_default_mode_and_env(
        str(ckpt_dir),
        os.environ.get("DATASET_PATH", str(ckpt_dir)),
        str(ckpt_dir / "model.safetensors"),
        env=42,
        lang_embeddings=None,
        eval_cfg_overwrite=overwrite,
        device_id=device,
        prep_dm_and_deps=False,
    )
    model = model.to(device)
    model.eval()

    log_dir = out_dir / f"run_task{task_id}"
    log_dir.mkdir(parents=True, exist_ok=True)
    transforms = hydra.utils.instantiate(dm.transforms)

    ev = EvaluateLibero(
        model=model,
        transforms=transforms,
        log_dir=log_dir,
        benchmark_name="libero_object",
        num_sequences=int(os.environ.get("NUM_SEQUENCES", 50)),
        num_videos=0,
        max_steps=int(os.environ.get("MAX_STEPS", 520)),
        n_eval=n_eval,
        task_embedding_format="clip",
        device=device,
    )
    ev.setup()
    ev.all_tasks = [task_id]          # run only this shard
    print(f"task_id={task_id} name={ev.task_names[task_id]} n_eval={n_eval} "
          f"overwrite={OmegaConf.to_yaml(OmegaConf.create(overwrite))}", flush=True)

    (sr,) = ev.evaluate_policy(model, store_video=0)

    out = {
        "task_id": task_id,
        "task_name": ev.task_names[task_id],
        "n_episodes": n_eval,
        "n_success": int(round(sr * n_eval)),
        "SR": sr,
        "ckpt": str(ckpt_dir),
        "num_sampling_steps": overwrite["model"]["num_sampling_steps"],
        "load_pretrained": os.environ.get("LOAD_PRETRAINED", "1") == "1",
        "max_steps": int(os.environ.get("MAX_STEPS", 520)),
    }
    path = out_dir / f"task_{task_id}.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"WROTE {path}  SR={sr:.4f}", flush=True)


if __name__ == "__main__":
    main()
