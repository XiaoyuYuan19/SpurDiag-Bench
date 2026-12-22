"""Episode runner: 180 layouts x 6 instructions, one JSON per layout.

    python -m spurdiag.runner --model flower --scenes 0-179 --out results/flower/base

The adapter is models/<model>/adapter.py (see docs/ADDING_A_MODEL.md). Result rows keep
the schema of the paper runs: scene, target, init, final_in, ever_in, steps,
target_in_prior_slot. Layouts whose JSON already has six rows are skipped, so a run can
be resumed or sharded over several jobs.
"""
import argparse
import json
import os
import pathlib
import sys

import numpy as np

from . import layouts as L
from .policy import as_action, make_policy_from_module


def run_episode(policy, bddl, target, init_index=0, record_actions=False, record_frames=None, poslog=None):
    from libero.libero.envs import OffScreenRenderEnv

    max_steps = policy.max_steps or L.MAX_STEPS
    init = L.init_states(bddl)[init_index]
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
    env.seed(L.SEED if policy.env_seed is None else policy.env_seed)
    env.reset()
    obs = env.set_init_state(init)
    for _ in range(L.NUM_STEPS_WAIT):
        obs, _, _, _ = env.step(L.DUMMY_ACTION)
    sim = env.env.sim if hasattr(env, "env") else env.sim

    instruction = L.instruction_for(target)
    policy.reset()
    policy.on_episode_start(env)
    ever_in, steps, actions = False, 0, []
    for t in range(max_steps):
        if record_frames is not None:
            record_frames.append(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]))
        a = as_action(policy.act(obs, instruction, env=env) if policy.wants_env else policy.act(obs, instruction))
        if record_actions:
            actions.append(a)
        if poslog is not None:
            poslog.pre(obs)
        obs, _, done, _ = env.step(a.tolist())
        steps = t + 1
        lb, ub = L.basket_box(sim)
        if L.in_box(obs[f"{target}_pos"][:3], lb, ub):
            ever_in = True
            if policy.stop_at_first_success:
                break
        if done:
            break
    lb, ub = L.basket_box(sim)
    final_in = L.in_box(np.asarray(obs[f"{target}_pos"][:3], np.float32), lb, ub)
    if poslog is not None:
        poslog.end(obs, sim, target, final_in)
    try:
        env.close()
    except Exception:
        pass
    row = {"scene": L.layout_name(bddl), "target": target, "init": int(init_index),
           "final_in": bool(final_in), "ever_in": bool(ever_in), "steps": int(steps),
           "target_in_prior_slot": L.target_in_home_slot(bddl, target)}
    return row, (np.stack(actions) if actions else np.zeros((0, 7), np.float32))


def run_grid(policy, out_dir, scene_idxs, record_actions=False, record_positions=False, verbose=True):
    from .metrics.poslog import PosLog
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    poslog = PosLog(out_dir / "pos") if record_positions else None
    files = L.layouts()
    all_rows = []
    for si in scene_idxs:
        bddl = files[si]
        name = L.layout_name(bddl)
        jp = out_dir / f"{name}.json"
        if jp.exists():
            prev = json.load(open(jp))
            if isinstance(prev, list) and len(prev) == len(L.OBJECTS):
                if verbose:
                    print(f"skip {name}: already complete", flush=True)
                all_rows.extend(prev)
                continue
        rows, eps = [], []
        for target in L.OBJECTS:
            row, ep = run_episode(policy, bddl, target, record_actions=record_actions, poslog=poslog)
            rows.append(row)
            eps.append(ep)
            if verbose:
                print(f"  {name[:18]:18s} ask={L.NAME[target]:18s} -> final_in={int(row['final_in'])} "
                      f"ever={int(row['ever_in'])} steps={row['steps']}", flush=True)
        json.dump(rows, open(jp, "w"), indent=1)
        if poslog is not None:
            poslog.save(name)
        if record_actions:
            ad = out_dir / "actions"
            ad.mkdir(exist_ok=True)
            arr = np.empty(len(eps), dtype=object)
            for i, ep in enumerate(eps):
                arr[i] = ep
            np.save(ad / f"{name}.npy", arr, allow_pickle=True)
        all_rows.extend(rows)
    n = len(all_rows)
    k = sum(r["final_in"] for r in all_rows)
    print(f"\nSR = {k}/{n} = {k / max(n, 1):.3f}", flush=True)
    return all_rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="models/<model>/adapter.py")
    p.add_argument("--scenes", default="0-179", help="layout indices, e.g. 0-17 or 3,5,9")
    p.add_argument("--out", required=True, help="output directory for the per-layout JSON files")
    p.add_argument("--record-actions", action="store_true", help="save executed actions to <out>/actions (for D_var)")
    p.add_argument("--record-positions", action="store_true",
                   help="save per-step object and end-effector positions to <out>/pos (for the failure decomposition)")
    p.add_argument("--opt", action="append", default=[], metavar="KEY=VALUE",
                   help="options passed to the adapter's make_policy()")
    a = p.parse_args(argv)
    sys.path.insert(0, str(L.ROOT))
    opts = dict(kv.split("=", 1) for kv in a.opt)
    policy = make_policy_from_module(a.model, **opts)
    run_grid(policy, a.out, L.parse_scene_spec(a.scenes), record_actions=a.record_actions,
             record_positions=a.record_positions)


if __name__ == "__main__":
    main()
