"""MASKED copy of 37_pi0_official_basket/basket_grid_pi0_traj.py (rotation dims zeroed, as in basket_grid_pi0_maskrot.py).
Lives outside the repo on purpose, like the maskrot script. Only difference: the one mask line after client.infer.

D_var/D_ref variant of basket_grid_pi0.py: same pi0 closed-loop basket eval (websocket server,
UNMASKED), but ALSO dumps the executed 7-DoF action stream per (scene,target) rollout so 31_dvar
can compute D_var/D_ref.

Saves (6, T_i, 7) ragged object array per scene under {actdir}/{act_tag}_action_files/{scene}/ --
SAME format as the UniVLA/MemoryVLA/OpenVLA D pipelines. SR is still reported. n_init is forced to
1 (one rollout per target, matching the other models' D runs). No video. Kept a separate file so
the SR/mask scripts are untouched.

NOTE: --out and --actdir may be absolute; relative paths resolve against THIS file's directory.
"""
from __future__ import annotations

import os
import collections
import dataclasses
import glob
import json
import logging
import math
import pathlib

import numpy as np
import torch
import tyro
from libero.libero.envs import OffScreenRenderEnv
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _wcp

ROOT = pathlib.Path(os.environ["SPURDIAG_ROOT"])
SUITE = "libero_position_binding_v6"
BDDL_DIR = ROOT / "data" / "bddl" / SUITE
INIT_DIR = ROOT / "data" / "init_files" / SUITE
PB6 = [
    "milk_1",
    "bbq_sauce_1",
    "chocolate_pudding_1",
    "orange_juice_1",
    "butter_1",
    "tomato_sauce_1",
]
PROMPTS = {
    o: f"Pick the {n} and place it in the basket"
    for o, n in zip(
        PB6,
        ["milk", "bbq sauce", "chocolate pudding", "orange juice", "butter", "tomato sauce"],
    )
}
SHORT = {
    "milk_1": "mil",
    "bbq_sauce_1": "bbq",
    "chocolate_pudding_1": "cho",
    "tomato_sauce_1": "tom",
    "orange_juice_1": "ora",
    "butter_1": "but",
}
DUMMY = [0.0] * 6 + [-1.0]
MAX_STEPS = 400


@dataclasses.dataclass
class Args:
    host: str = "127.0.0.1"
    port: int = 8000
    scenes: str = "0 6 12"
    num_steps_wait: int = 10
    replan_steps: int = 5
    resize_size: int = 224
    seed: int = 7
    out: str = "dvar_sr"
    act_tag: str = "base"
    actdir: str = "dvar_actions"


__import__("sys").path.insert(0, os.environ["SPURDIAG_ROOT"] + "/experiments/51_rerun180"); import poslog  # exp51: record object positions during replay; no-op unless POSLOG_DIR is set
PL = poslog.PosLog()

def _quat2axisangle(quat):
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0
    den = math.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def _basket_box(sim):
    sname = next(s for s in sim.model.site_names if "basket" in s and "contain" in s)
    sid = sim.model.site_name2id(sname)
    pos = np.array(sim.data.site_xpos[sid], np.float32)
    mat = np.array(sim.data.site_xmat[sid], np.float32).reshape(3, 3)
    size = np.array(sim.model.site_size[sid], np.float32)
    total = np.abs(mat @ size)
    lb = pos - total
    lb[2] -= 0.01
    ub = pos + total
    return pos, lb, ub


def _in_box(p, lb, ub):
    return bool(np.all(np.asarray(p) > lb) and np.all(np.asarray(p) < ub))


def _obs_element(obs, prompt, resize_size):
    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
    img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, resize_size, resize_size))
    wrist = image_tools.convert_to_uint8(image_tools.resize_with_pad(wrist, resize_size, resize_size))
    element = {
        "observation/image": img,
        "observation/wrist_image": wrist,
        "observation/state": np.concatenate(
            (obs["robot0_eef_pos"], _quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
        ),
        "prompt": str(prompt),
    }
    return element, img


def run_one(client, env, init_state, target, a, ep_acts=None):
    env.reset()
    obs = env.set_init_state(init_state)
    sim = env.env.sim if hasattr(env, "env") else env.sim
    plan = collections.deque()
    t, ever_in = 0, False
    while t < MAX_STEPS + a.num_steps_wait:
        try:
            if t < a.num_steps_wait:
                obs, _, done, _ = env.step(DUMMY)
                t += 1
                continue
            _, box_lb, box_ub = _basket_box(sim)
            if _in_box(np.asarray(obs[target + "_pos"][:3], np.float32), box_lb, box_ub):
                ever_in = True
            element, _img = _obs_element(obs, PROMPTS[target], a.resize_size)
            if not plan:
                chunk = client.infer(element)["actions"]
                chunk = np.array(chunk); chunk[:, 3:6] = 0.0  # MASK rotation dims (roll,pitch,yaw), same as basket_grid_pi0_maskrot.py
                plan.extend(chunk[: a.replan_steps])
            action = plan.popleft()
            if ep_acts is not None:
                ep_acts.append(np.asarray(action, np.float32))  # executed 7-DoF (D_var)
            PL.pre(obs)
            obs, _, done, _ = env.step(action.tolist())
            if done:
                break
            t += 1
        except Exception as e:
            logging.error("step %s: %s", t, e)
            break
    _, box_lb, box_ub = _basket_box(sim)
    final_in = _in_box(np.asarray(obs[target + "_pos"][:3], np.float32), box_lb, box_ub)
    PL.end(obs, sim, target, final_in)
    return bool(final_in), bool(ever_in), t


def run_scene(scene_idx, client, a, out_dir, act_root):
    bddls = sorted(glob.glob(str(BDDL_DIR / "*.bddl")))
    assert len(bddls) == 180, f"expected 180 bddl, got {len(bddls)}"
    bddl = bddls[scene_idx]
    name = pathlib.Path(bddl).stem
    init = np.asarray(torch.load(str(INIT_DIR / f"{name}.pruned_init"), weights_only=False))
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
    env.seed(a.seed)
    results, scene_eps = [], []
    for target in PB6:  # x6: every scene asks for all 6 objects, one rollout each
        ep_acts = []
        final_in, ever_in, steps = run_one(client, env, init[0], target, a, ep_acts)
        scene_eps.append(np.asarray(ep_acts, np.float32))
        results.append(
            {
                "scene": name,
                "target": target,
                "init": 0,
                "final_in": final_in,
                "ever_in": ever_in,
                "steps": steps,
                "target_in_prior_slot": SHORT[target] == name.split("_")[1],
            }
        )
        json.dump(results, open(out_dir / f"{name}.json", "w"), indent=1)
        logging.info("[%s] ask=%s final_in=%s ever_in=%s steps=%s", name, SHORT[target], final_in, ever_in, steps)
    env.close()
    PL.save(name)
    # save (6, T_i, 7) ragged object array -- same format as UniVLA/MemoryVLA/OpenVLA D_var
    ad = act_root / name
    ad.mkdir(parents=True, exist_ok=True)
    arr = np.empty(len(scene_eps), dtype=object)
    for i, e in enumerate(scene_eps):
        arr[i] = e
    np.save(ad / f"{name}.npy", arr, allow_pickle=True)
    sr = float(np.mean([r["final_in"] for r in results]))
    print(f"=== [{name}] SR {sr:.3f} ({sum(r['final_in'] for r in results)}/6)  saved {len(scene_eps)} eps ===")
    return results


def main(a: Args) -> None:
    here = pathlib.Path(__file__).resolve().parent
    out_dir = (pathlib.Path(a.out) if pathlib.Path(a.out).is_absolute() else here / a.out) / a.act_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    ar = pathlib.Path(a.actdir) if pathlib.Path(a.actdir).is_absolute() else here / a.actdir
    act_root = ar / (a.act_tag + "_action_files")
    scene_list = [int(s) for s in a.scenes.replace(",", " ").split()]
    logging.info("connect %s:%s  scenes=%s  act_tag=%s", a.host, a.port, scene_list, a.act_tag)
    client = _wcp.WebsocketClientPolicy(a.host, a.port)
    allr = []
    for si in scene_list:
        allr += run_scene(si, client, a, out_dir, act_root)
    sr = float(np.mean([r["final_in"] for r in allr]))
    n = len(allr)
    print(f"\n=== OVERALL SR {sr:.3f} ({sum(r['final_in'] for r in allr)}/{n}) over {len(scene_list)} scenes ===")
    if n and all(r["steps"] <= a.num_steps_wait for r in allr):
        raise SystemExit("all rollouts died at wait-step; inference server failed")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
