"""Aggregate one run of spurdiag.runner.

    python -m spurdiag.aggregate results/flower/base [--absolute-actions]

Always: success rate over all episodes, per instructed object, and split by whether the
target sits in its LIBERO-Object home slot. If the run recorded positions
(`--record-positions`, <run>/pos/*.npz): the failure decomposition and SR_sel. If it
recorded actions (`--record-actions`, <run>/actions/*.npy): D_var (pass
--absolute-actions for an absolute-pose model such as X-VLA).
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

from . import layouts as L


def load(run_dir):
    rows = []
    for f in sorted(glob.glob(os.path.join(run_dir, "*.json"))):
        d = json.load(open(f))
        if isinstance(d, list):
            rows.extend(d)
    return rows


def summarize(rows):
    n = len(rows)
    sr = float(np.mean([r["final_in"] for r in rows])) if n else float("nan")
    per_obj = {L.NAME[o]: float(np.mean([r["final_in"] for r in rows if r["target"] == o]))
               for o in L.OBJECTS if any(r["target"] == o for r in rows)}
    home = [r["final_in"] for r in rows if r.get("target_in_prior_slot")]
    away = [r["final_in"] for r in rows if not r.get("target_in_prior_slot")]
    return {"episodes": n, "layouts": len({r["scene"] for r in rows}), "SR": sr,
            "SR_per_object": per_obj,
            "SR_target_in_home_slot": float(np.mean(home)) if home else None,
            "SR_target_elsewhere": float(np.mean(away)) if away else None,
            "mean_steps": float(np.mean([r["steps"] for r in rows])) if n else None}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir")
    p.add_argument("--absolute-actions", action="store_true", help="actions are absolute poses (X-VLA)")
    p.add_argument("--max-steps", type=int, default=L.MAX_STEPS)
    a = p.parse_args(argv)
    s = summarize(load(a.run_dir))
    pos_dir, act_dir = os.path.join(a.run_dir, "pos"), os.path.join(a.run_dir, "actions")
    if glob.glob(os.path.join(pos_dir, "*.npz")):
        from .metrics import failure
        s["failure"] = failure.summarize(failure.classify(failure.load_episodes(pos_dir, a.max_steps)))
    if glob.glob(os.path.join(act_dir, "*.npy")):
        from .metrics import dvar
        d = dvar.summarize(act_dir, is_delta=not a.absolute_actions)
        d.pop("per_layout")
        s["dvar"] = d
    print(json.dumps(s, indent=1))
    if s["episodes"] and s["episodes"] != 1080:
        print(f"note: {s['episodes']} episodes; the full protocol has 1080", file=sys.stderr)


if __name__ == "__main__":
    main()
