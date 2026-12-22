import os, yaml as _yaml

VJ = "/scratch/project_2019711/xyuan/SpurDiag-Bench/backbone/vla_jepa"
E25 = "/scratch/project_2019711/xyuan/SpurDiag-Bench/experiments/25_vlajepa"
os.makedirs(E25 + "/runs", exist_ok=True)
os.makedirs(E25 + "/logs", exist_ok=True)

# ---- 1. base yaml common edits ----
base = open(VJ + "/scripts/config/vlajepa_robot_ft.yaml").read()
reps = {
    "base_vlm: /home/dataset-local/models/Qwen3-VL-2B-Instruct": f"base_vlm: {VJ}/checkpoints/Qwen3-VL-2B",
    "base_encoder: /home/dataset-local/models/vjepa2-vitl-fpc64-256": f"base_encoder: {VJ}/checkpoints/vjepa2-vitl",
    "data_root_dir: /home/dataset-local/datasets/LeRobot/LEROBOT_LIBERO_DATA": "data_root_dir: /scratch/project_2019711/xyuan/SpurDiag-Bench/datasets/lerobot/local",
    "data_mix: libero_all": "data_mix: spurdiag_oracle",
    "per_device_batch_size: 32": "per_device_batch_size: 4",
    "max_train_steps: 30000": "max_train_steps: 6000",
    "num_warmup_steps: 5000": "num_warmup_steps: 500",
    "save_interval: 10000": "save_interval: 2000",
    "run_root_dir: checkpoints": f"run_root_dir: {E25}/runs",
    "  #pretrained_checkpoint: the oath of pretrained checkpoint.":
        f"  pretrained_checkpoint: {VJ}/checkpoints/VLA-JEPA/LIBERO/checkpoints/VLA-JEPA-LIBERO.pt",
}
for o, n in reps.items():
    assert o in base, f"MISSING anchor: {o}"
    base = base.replace(o, n)

# ---- 2. two arms (freeze_modules + run_id) ----
arms = {
    "frozenact": ("freeze_modules: 'action_model'", "robot_ft_frozenact"),
    "full": ("freeze_modules: ''", "robot_ft_full"),
}
for arm, (fm_line, rid) in arms.items():
    s = base.replace("freeze_modules: ''", fm_line)
    s = s.replace("run_id: robot_ft", f"run_id: {rid}")
    _yaml.safe_load(s)  # validate
    outp = VJ + f"/scripts/config/vlajepa_ft_{arm}.yaml"
    open(outp, "w").write(s)
    print("wrote", outp, "| freeze=", fm_line)

# ---- 3. mixtures.py register spurdiag_oracle ----
mix = VJ + "/starVLA/dataloader/gr00t_lerobot/mixtures.py"
ms = open(mix).read()
if "spurdiag_oracle" not in ms:
    ms = ms.replace(
        "DATASET_NAMED_MIXTURES = {",
        'DATASET_NAMED_MIXTURES = {\n'
        '    "spurdiag_oracle": [\n'
        '        ("spurdiag_oracle_no_noops_1.0.0_lerobot", 1.0, "libero_franka"),\n'
        '    ],',
        1,
    )
    open(mix, "w").write(ms)
    print("mixtures.py: registered spurdiag_oracle")
else:
    print("mixtures.py: spurdiag_oracle already present")

# ---- 4. video_backend -> opencv (torchvision_av lacks VideoReader on this torchvision) ----
ld = VJ + "/starVLA/dataloader/lerobot_datasets.py"
ls = open(ld).read()
if 'video_backend="torchvision_av"' in ls:
    ls = ls.replace('video_backend="torchvision_av"', 'video_backend="opencv"')
    open(ld, "w").write(ls)
    print("lerobot_datasets.py: video_backend -> opencv")
else:
    print("lerobot_datasets.py: no torchvision_av found (already opencv?)")
print("DONE")
