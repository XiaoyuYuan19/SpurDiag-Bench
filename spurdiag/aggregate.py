"""Aggregate the per-layout JSON files of one run.

    python -m spurdiag.aggregate results/flower/base

Prints the success rate over all episodes, per instructed object, and split by whether the
target sits in its LIBERO-Object home slot. The failure decomposition (wrong target /
not grasped / not placed) needs the per-step object positions recorded by the paper's
pos-log hook; it is in spurdiag/legacy/arms.py and will be merged into spurdiag.metrics.
"""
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
    run_dir = (argv or sys.argv[1:])[0]
    s = summarize(load(run_dir))
    print(json.dumps(s, indent=1))
    if s["episodes"] and s["episodes"] != 1080:
        print(f"note: {s['episodes']} episodes; the full protocol has 1080", file=sys.stderr)


if __name__ == "__main__":
    main()
