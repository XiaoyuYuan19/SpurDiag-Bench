"""exp47 — SpurDiag-Bench 180x6 的模型无关部分。口径见 PROTOCOL.md。

判据 / 场景 / 指令 / MAX_STEPS 全部从 38_openvla_oft_official_basket/basket_grid_oft.py
原样搬过来，保证和表 2 里七个模型用的是同一把尺子。模型相关的只剩一个 policy 适配器：

    class Policy:
        def reset(self): ...                 # 每条 rollout 开始时清历史
        def act(self, obs, instruction): ... # 返回 (7,) 的 float 动作

图像翻转（LIBERO 的观测是上下颠倒的）由各模型自己官方的 observation 预处理负责，
**不要在这里再翻一次**。
"""
import glob
import json
import os
import pathlib
from collections import deque

import numpy as np
import torch

SB = os.environ.get("SB", "/scratch/project_2019711/xyuan/SpurDiag-Bench")
SUITE = "libero_position_binding_v6"
BDDL_DIR = f"{SB}/data/bddl/{SUITE}"
INIT_DIR = f"{SB}/data/init_files/{SUITE}"

MAX_STEPS = 400
NUM_STEPS_WAIT = 10
SEED = 7

PB6 = ["milk_1", "bbq_sauce_1", "chocolate_pudding_1",
       "orange_juice_1", "butter_1", "tomato_sauce_1"]
LANG = {"milk_1": "milk", "bbq_sauce_1": "bbq sauce",
        "chocolate_pudding_1": "chocolate pudding", "orange_juice_1": "orange juice",
        "butter_1": "butter", "tomato_sauce_1": "tomato sauce"}
SHORT = {"milk_1": "mil", "bbq_sauce_1": "bbq", "chocolate_pudding_1": "cho",
         "tomato_sauce_1": "tom", "orange_juice_1": "ora", "butter_1": "but"}
DUMMY = [0.0] * 6 + [-1.0]


def instruction_for(tgt):
    return f"Pick the {LANG[tgt]} and place it in the basket"


def basket_box(sim):
    sname = next(s for s in sim.model.site_names if "basket" in s and "contain" in s)
    sid = sim.model.site_name2id(sname)
    pos = np.array(sim.data.site_xpos[sid], np.float32)
    mat = np.array(sim.data.site_xmat[sid], np.float32).reshape(3, 3)
    size = np.array(sim.model.site_size[sid], np.float32)
    total = np.abs(mat @ size)
    lb = pos - total
    lb[2] -= 0.01
    return lb, pos + total


def in_box(p, lb, ub):
    return bool(np.all(np.asarray(p) > lb) and np.all(np.asarray(p) < ub))


def scenes(scene_idxs):
    bddls = sorted(glob.glob(BDDL_DIR + "/*.bddl"))
    assert len(bddls) == 180, f"expected 180 bddl, got {len(bddls)}"
    return [(i, bddls[i]) for i in scene_idxs]


def parse_scene_idxs(env_var="SCENE_IDXS"):
    s = os.environ.get(env_var, "")
    if not s:
        raise SystemExit(f"{env_var} required (comma-separated indices into the 180 bddls)")
    return [int(x) for x in s.split(",") if x != ""]


def run_rollout(policy, bddl, tgt):
    from libero.libero.envs import OffScreenRenderEnv

    name = pathlib.Path(bddl).stem
    init = np.asarray(torch.load(f"{INIT_DIR}/{name}.pruned_init", weights_only=False))
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
    env.seed(SEED)
    env.reset()
    obs = env.set_init_state(init[0])
    for _ in range(NUM_STEPS_WAIT):
        obs, _, _, _ = env.step(DUMMY)

    sim = env.env.sim if hasattr(env, "env") else env.sim
    instr = instruction_for(tgt)
    policy.reset()

    ever, nsteps = False, 0
    for t in range(MAX_STEPS):
        a = np.asarray(policy.act(obs, instr), np.float32).reshape(-1)[:7]
        obs, _, done, _ = env.step(a.tolist())
        nsteps = t + 1
        lb, ub = basket_box(sim)
        if in_box(obs[f"{tgt}_pos"][:3], lb, ub):
            ever = True
        if done:
            break

    lb, ub = basket_box(sim)
    final_in = in_box(np.asarray(obs[f"{tgt}_pos"][:3], np.float32), lb, ub)
    try:
        env.close()
    except Exception:
        pass
    return name, final_in, ever, nsteps


def run_grid(policy, json_dir, scene_idxs, verbose=True):
    """跑若干场景 x 6 目标，每个场景写一个 json。已写满 6 条的场景跳过（可续跑）。"""
    pathlib.Path(json_dir).mkdir(parents=True, exist_ok=True)
    all_rows = []
    for _si, bddl in scenes(scene_idxs):
        name = pathlib.Path(bddl).stem
        jp = pathlib.Path(json_dir) / f"{name}.json"
        if jp.exists():
            prev = json.load(open(jp))
            if isinstance(prev, list) and len(prev) == 6:
                if verbose:
                    print(f"skip {name} already 6", flush=True)
                all_rows.extend(prev)
                continue
        rows = []
        for tgt in PB6:
            name, final_in, ever, nsteps = run_rollout(policy, bddl, tgt)
            rows.append({"scene": name, "target": tgt, "init": 0,
                         "final_in": bool(final_in), "ever_in": bool(ever),
                         "steps": int(nsteps),
                         "target_in_prior_slot": SHORT[tgt] == name.split("_")[1]})
            if verbose:
                print(f"  {name[:18]:18s} tgt={LANG[tgt]:18s} -> "
                      f"final_in={int(final_in)} ever={int(ever)} steps={nsteps}", flush=True)
        json.dump(rows, open(jp, "w"), indent=1)
        all_rows.extend(rows)

    n = len(all_rows)
    fin = sum(r["final_in"] for r in all_rows)
    ev = sum(r["ever_in"] for r in all_rows)
    print(f"\n===== shard SR rollouts={n} =====")
    print(f"final_in SR = {fin}/{n} = {fin / max(n, 1):.3f}   "
          f"(ever_in = {ev}/{n} = {ev / max(n, 1):.3f})", flush=True)
    return all_rows
