"""exp47 — official LIBERO-Object fidelity gate, one task per shard.

The criterion is entirely the official `run_task`; we only pick task_id and write the result as json.
Protocol: see experiments/47_fig1a_repro/PROTOCOL.md.

env:
  CKPT        released checkpoint directory
  TASK_ID     0-9
  OUT_DIR     directory where task_<id>.json is written
  N_TRIALS    default 50 (official default)
  UNNORM_KEY  if empty, the unique key is taken from dataset_statistics.json
  USE_PROPRIO / USE_L1 / USE_DIFFUSION / NUM_IMAGES / LORA_RANK / CENTER_CROP
"""
import json
import os
import sys

sys.path.append(os.environ.get("OFT_ROOT", "."))

from libero.libero import benchmark  # noqa: E402

from experiments.robot.libero.run_libero_eval import (  # noqa: E402
    GenerateConfig,
    initialize_model,
    run_task,
)
from experiments.robot.robot_utils import (  # noqa: E402
    get_image_resize_size,
    set_seed_everywhere,
)


def _bool(name, default):
    return os.environ.get(name, str(default)).lower() in ("1", "true", "yes")


def _unnorm_key(ckpt):
    key = os.environ.get("UNNORM_KEY", "")
    if key:
        return key
    with open(os.path.join(ckpt, "dataset_statistics.json")) as f:
        stats = json.load(f)
    keys = list(stats)
    if len(keys) != 1:
        raise SystemExit(f"dataset_statistics.json has {len(keys)} keys {keys}; set UNNORM_KEY")
    return keys[0]


def main():
    ckpt = os.environ["CKPT"]
    task_id = int(os.environ["TASK_ID"])
    out_dir = os.environ["OUT_DIR"]
    os.makedirs(out_dir, exist_ok=True)

    cfg = GenerateConfig(
        model_family="openvla",
        pretrained_checkpoint=ckpt,
        use_l1_regression=_bool("USE_L1", True),
        use_diffusion=_bool("USE_DIFFUSION", False),
        use_film=False,
        num_images_in_input=int(os.environ.get("NUM_IMAGES", 2)),
        use_proprio=_bool("USE_PROPRIO", True),
        center_crop=_bool("CENTER_CROP", True),
        num_open_loop_steps=int(os.environ.get("OPEN_LOOP", 8)),
        lora_rank=int(os.environ.get("LORA_RANK", 32)),
        unnorm_key=_unnorm_key(ckpt),
        task_suite_name="libero_object",
        num_trials_per_task=int(os.environ.get("N_TRIALS", 50)),
        local_log_dir=os.path.join(out_dir, "logs"),
        use_wandb=False,
        seed=int(os.environ.get("SEED", 7)),
    )
    print(f"ckpt={ckpt} task_id={task_id} unnorm={cfg.unnorm_key} "
          f"proprio={cfg.use_proprio} n={cfg.num_trials_per_task}", flush=True)

    set_seed_everywhere(cfg.seed)
    model, action_head, proprio_projector, noisy_action_projector, processor = initialize_model(cfg)
    resize_size = get_image_resize_size(cfg)

    task_suite = benchmark.get_benchmark_dict()[cfg.task_suite_name]()
    task = task_suite.get_task(task_id)

    n_ep, n_ok = run_task(
        cfg, task_suite, task_id, model, resize_size, processor,
        action_head, proprio_projector, noisy_action_projector,
        total_episodes=0, total_successes=0, log_file=sys.stdout,
    )

    out = {
        "task_id": task_id,
        "task_name": task.name,
        "language": task.language,
        "n_episodes": n_ep,
        "n_success": n_ok,
        "SR": n_ok / n_ep if n_ep else 0.0,
        "ckpt": ckpt,
        "unnorm_key": cfg.unnorm_key,
        "use_proprio": cfg.use_proprio,
        "num_trials_per_task": cfg.num_trials_per_task,
        "seed": cfg.seed,
    }
    path = os.path.join(out_dir, f"task_{task_id}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"WROTE {path}  {n_ok}/{n_ep} = {100 * out['SR']:.1f}%", flush=True)


if __name__ == "__main__":
    main()
