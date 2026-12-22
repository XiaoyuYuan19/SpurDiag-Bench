#!/usr/bin/env python
"""Replay LIBERO raw demos -> X-VLA abs_action_6d HDF5 (one .h5 per successful demo).

Thin front-end over the SHARED core (xvla_h5_core.replay_one/write_h5) so this and the basket
collector produce byte-compatible h5 (same frame alignment / goal_pos / image convention).
Source here = official libero raw hdf5 (full sim states + recorded relative actions).

Sharding: --shard i --nshards n processes demos where global_index % n == i.
"""
import os, argparse
import numpy as np, h5py
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from xvla_h5_core import replay_one, write_h5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="libero_object")
    ap.add_argument("--raw_dir", required=True, help="dir with {task}_demo.hdf5")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--settle", type=int, default=10)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    bench = benchmark.get_benchmark_dict()[a.suite]()
    ntask = len(bench.tasks)

    jobs = []
    for tid in range(ntask):
        task = bench.get_task(tid)
        h5p = os.path.join(a.raw_dir, f"{task.name}_demo.hdf5")
        with h5py.File(h5p, "r") as f:
            ndemo = len([k for k in f["data"].keys() if k.startswith("demo_")])
        jobs += [(tid, did) for did in range(ndemo)]
    jobs = [j for i, j in enumerate(jobs) if i % a.nshards == a.shard]
    print(f"[shard {a.shard}/{a.nshards}] {len(jobs)} demos", flush=True)

    n_ok = n_fail = 0
    for (tid, did) in jobs:
        task = bench.get_task(tid)
        lang = task.language
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        h5p = os.path.join(a.raw_dir, f"{task.name}_demo.hdf5")
        with h5py.File(h5p, "r") as f:
            orig_states = f[f"data/demo_{did}/states"][()]
            orig_actions = f[f"data/demo_{did}/actions"][()]

        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
        env.seed(0)
        env.reset()
        abs6d, agent_imgs, wrist_imgs, done = replay_one(env, orig_states[0], orig_actions, settle=a.settle)
        env.close()

        if not done:
            n_fail += 1
            print(f"  skip-fail t{tid} d{did}", flush=True)
            continue

        outp = os.path.join(a.out_dir, f"{task.name}__demo{did}.h5")
        write_h5(outp, abs6d, agent_imgs, wrist_imgs, lang)
        n_ok += 1
        if n_ok <= 3 or n_ok % 25 == 0:
            print(f"  ok t{tid} d{did} T={abs6d.shape[0]} -> {os.path.basename(outp)}", flush=True)

    print(f"[shard {a.shard}] DONE ok={n_ok} fail={n_fail}", flush=True)


if __name__ == "__main__":
    main()
