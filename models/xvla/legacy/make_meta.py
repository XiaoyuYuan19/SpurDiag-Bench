#!/usr/bin/env python
"""Collect converted per-demo .h5 files into an X-VLA General-Style meta.json."""
import os, json, glob, argparse

ap = argparse.ArgumentParser()
ap.add_argument("--h5_dir", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--dataset_name", default="libero_object_xvla")
a = ap.parse_args()

paths = sorted(glob.glob(os.path.join(a.h5_dir, "*.h5")))
meta = {
    "dataset_name": a.dataset_name,
    "robot_type": "libero",              # -> LiberoHandler
    "observation_key": ["agentview", "wrist"],
    "language_instruction_key": "instruction",
    "datalist": paths,
}
json.dump(meta, open(a.out, "w"), indent=1)
print(f"wrote {a.out} : {len(paths)} trajs, dataset_name={a.dataset_name}")
