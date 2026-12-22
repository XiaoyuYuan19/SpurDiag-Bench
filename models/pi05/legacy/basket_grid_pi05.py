"""pi0.5 180-grid basket eval via official websocket. Optional 7-DoF dump for D_var."""
from __future__ import annotations

import collections
import dataclasses
import glob
import json
import logging
import math
import pathlib

import imageio
import numpy as np
import torch
import tyro
from libero.libero.envs import OffScreenRenderEnv
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _wcp

ROOT = pathlib.Path("/scratch/project_2019711/xyuan/SpurDiag-Bench")
SUITE = "libero_position_binding_v6"
BDDL_DIR = ROOT / "data" / "bddl" / SUITE
INIT_DIR = ROOT / "data" / "init_files" / SUITE
PB6 = [
    "milk_1", "bbq_sauce_1", "chocolate_pudding_1",
    "orange_juice_1", "butter_1", "tomato_sauce_1",
]
PROMPTS = {
    o: f"Pick the {n} and place it in the basket"
    for o, n in zip(PB6, ["milk", "bbq sauce", "chocolate pudding", "orange juice", "butter", "tomato sauce"])
}
SHORT = {
    "milk_1": "mil", "bbq_sauce_1": "bbq", "chocolate_pudding_1": "cho",
    "tomato_sauce_1": "tom", "orange_juice_1": "ora", "butter_1": "but",
}
DUMMY = [0.0] * 6 + [-1.0]
MAX_STEPS = 400


@dataclasses.dataclass
class Args:
    host: str = "127.0.0.1"
    port: int = 8000
    scenes: str = "0"
    n_init: int = 1
    save_video: int = 0
    num_steps_wait: int = 10
    replan_steps: int = 5
    resize_size: int = 224
    seed: int = 7
    fps: int = 10
    out: str = "eval/sr180"
    viddir: str = "videos_grid"
    act_tag: str = ""
    actdir: str = "eval/dvar_actions"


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
    return {
        "observation/image": img,
        "observation/wrist_image": wrist,
        "observation/state": np.concatenate(
            (obs["robot0_eef_pos"], _quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
        ),
        "prompt": str(prompt),
    }, img


def _as_dir(p, here):
    d = pathlib.Path(p)
    return d if d.is_absolute() else (here / d)


def run_one(client, env, init_state, target, a, frames):
    env.reset()
    obs = env.set_init_state(init_state)
    sim = env.env.sim if hasattr(env, "env") else env.sim
    plan = collections.deque()
    t, ever_in = 0, False
    acts = []
    while t < MAX_STEPS + a.num_steps_wait:
        frames.append(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]))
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
                plan.extend(chunk[: a.replan_steps])
            action = plan.popleft()
            acts.append(np.asarray(action, np.float32))
            obs, _, done, _ = env.step(action.tolist())
            if done:
                break
            t += 1
        except Exception as e:
            logging.error("step %s: %s", t, e)
            break
    _, box_lb, box_ub = _basket_box(sim)
    final_in = _in_box(np.asarray(obs[target + "_pos"][:3], np.float32), box_lb, box_ub)
    ep = np.stack(acts, 0) if acts else np.zeros((0, 7), np.float32)
    return bool(final_in), bool(ever_in), t, ep


def run_scene(scene_idx, client, a, here, out_dir):
    bddls = sorted(glob.glob(str(BDDL_DIR / "*.bddl")))
    assert len(bddls) == 180, f"expected 180 bddl, got {len(bddls)}"
    bddl = bddls[scene_idx]
    name = pathlib.Path(bddl).stem
    init = np.asarray(torch.load(str(INIT_DIR / f"{name}.pruned_init"), weights_only=False))
    n_init = min(a.n_init, init.shape[0])
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
    env.seed(a.seed)
    results, scene_eps = [], []
    for target in PB6:
        for k in range(n_init):
            frames = []
            final_in, ever_in, steps, ep = run_one(client, env, init[k], target, a, frames)
            results.append({
                "scene": name, "target": target, "init": k,
                "final_in": final_in, "ever_in": ever_in, "steps": steps,
                "target_in_prior_slot": SHORT[target] == name.split("_")[1],
            })
            if k == 0:
                scene_eps.append(ep)
            if a.save_video and frames:
                vd = _as_dir(a.viddir, here) / name
                vd.mkdir(parents=True, exist_ok=True)
                imageio.mimwrite(vd / f"ask-{SHORT[target]}_init{k}_{'IN' if final_in else 'OUT'}.mp4",
                                 frames, fps=a.fps, quality=8)
            json.dump(results, open(out_dir / f"{name}.json", "w"), indent=1)
            logging.info("[%s] ask=%s init%s final_in=%s steps=%s T=%s",
                         name, SHORT[target], k, final_in, steps, ep.shape[0])
    env.close()
    if a.act_tag and scene_eps:
        ad = _as_dir(a.actdir, here) / f"{a.act_tag}_action_files" / name
        ad.mkdir(parents=True, exist_ok=True)
        arr = np.empty(len(scene_eps), dtype=object)
        for i, ep in enumerate(scene_eps):
            arr[i] = np.asarray(ep, np.float32)
        np.save(ad / f"{name}.npy", arr, allow_pickle=True)
        logging.info("[saved actions] %s (%s eps)", ad, len(scene_eps))
    sr = float(np.mean([r["final_in"] for r in results]))
    print(f"=== [{name}] placement SR {sr:.3f} ({sum(r['final_in'] for r in results)}/{len(results)}) ===")
    return results


def main(a: Args) -> None:
    here = pathlib.Path(__file__).resolve().parent
    out_dir = _as_dir(a.out, here)
    out_dir.mkdir(parents=True, exist_ok=True)
    scene_list = [int(s) for s in a.scenes.replace(",", " ").split()]
    logging.info("connect %s:%s  scenes=%s  act_tag=%s", a.host, a.port, scene_list, a.act_tag)
    client = _wcp.WebsocketClientPolicy(a.host, a.port)
    allr = []
    for si in scene_list:
        allr += run_scene(si, client, a, here, out_dir)
    sr = float(np.mean([r["final_in"] for r in allr]))
    n = len(allr)
    print(f"\n=== OVERALL placement SR {sr:.3f} ({sum(r['final_in'] for r in allr)}/{n}) ===")
    if n and all(r["steps"] <= a.num_steps_wait for r in allr):
        raise SystemExit("all rollouts died at wait-step; inference server failed")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
