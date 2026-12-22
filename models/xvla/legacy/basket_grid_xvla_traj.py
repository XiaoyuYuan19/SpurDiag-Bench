"""D_var variant of basket_grid_xvla.py: SAME X-VLA client-server ABS eval, but ALSO dumps the
executed action stream ([pos3, aa3, grip1] passed to env.step) per (scene, target) rollout, n_init=1.
Saves a (6, T_i, 7) ragged object array per scene under {actdir}/{act_tag}_action_files/{scene}.npy --
the SAME format 31_dvar/analysis.cli entropy expects (== UniVLA/JEPA/OpenVLA D pipelines). SR is
still printed. Separate file so the running SR jobs (basket_grid_xvla.py) stay untouched.

Run (with a deploy server up on server_port):
  python basket_grid_xvla_traj.py --server_port <p> --scenes "0 6 12" --act_tag <tag> --actdir dvar_actions
"""
import dataclasses, glob, logging, os, pathlib, sys
import numpy as np, torch, tyro

XV = "/scratch/project_2019711/xyuan/SpurDiag-Bench/backbone/xvla"
LIBERO = "/scratch/project_2019711/xyuan/SpurDiag-Bench/backbone/openpi/third_party/libero"
sys.path.insert(0, XV); sys.path.insert(0, LIBERO)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from evaluation.libero.libero_client import ClientModel, LiberoAbsActionProcessor  # noqa: E402
from basket_grid_xvla import (PB6, PROMPTS, SHORT, DUMMY, BDDL_DIR, INIT_DIR,       # noqa: E402
                              _basket_box, _in_box, OffScreenRenderEnv)


@dataclasses.dataclass
class Args:
    server_ip: str = "127.0.0.1"
    server_port: int = 8010
    scenes: str = "0 6 12"
    num_steps_wait: int = 10
    max_steps: int = 800            # == basket_grid_xvla horizon
    init_seed: int = 42
    actdir: str = "dvar_actions"
    act_tag: str = "base"


__import__("sys").path.insert(0, "/scratch/project_2019711/xyuan/SpurDiag-Bench/experiments/51_rerun180"); import poslog  # exp51: 录制时记位置,POSLOG_DIR 不设则为空操作
PL = poslog.PosLog()

def run_one(policy, proc, env, init_state, target, a, ep_acts):
    """verbatim basket_grid_xvla.run_one, but append each executed action to ep_acts (no video)."""
    env.seed(a.init_seed + 100)
    env.reset()
    obs = env.set_init_state(init_state)
    for _ in range(a.num_steps_wait):
        obs, _, _, _ = env.step(DUMMY)
    for robot in env.env.robots:          # X-VLA predicts ABSOLUTE poses
        robot.controller.use_delta = False
    policy.reset()
    sim = env.env.sim
    prompt = PROMPTS[target]
    success = False
    steps = 0
    for t in range(a.max_steps):
        obs["robo_ori"] = proc.Mat_to_Rotate6D(env.env.robots[0].controller.ee_ori_mat)
        obs["robo_pos"] = env.env.robots[0].controller.ee_pos
        action = policy.step(obs, prompt)
        ep_acts.append(np.asarray(action, np.float32))       # executed control (D_var)
        PL.pre(obs)
        obs, _, _, _ = env.step(action)
        steps = t + 1
        _, lb, ub = _basket_box(sim)
        if _in_box(np.asarray(obs[target + "_pos"][:3], np.float32), lb, ub):
            success = True
            break
    PL.end(obs, sim, target, success)
    return bool(success), steps


def run_scene(scene_idx, policy, proc, a, act_root):
    bddls = sorted(glob.glob(str(BDDL_DIR / "*.bddl")))
    assert len(bddls) == 180, f"expected 180 bddl, got {len(bddls)}"
    bddl = bddls[scene_idx]
    name = pathlib.Path(bddl).stem
    init = np.asarray(torch.load(str(INIT_DIR / f"{name}.pruned_init"), weights_only=False))
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
    scene_eps, results = [], []
    for target in PB6:                       # the x6: every scene asks all 6 objects, n_init=1
        ep = []
        final_in, steps = run_one(policy, proc, env, init[0], target, a, ep)
        scene_eps.append(np.asarray(ep, np.float32))         # (T_i, 7)
        results.append({"scene": name, "target": target, "final_in": final_in, "steps": steps})
        logging.info(f"[{name}] ask={SHORT[target]} final_in={final_in} steps={steps} T={len(ep)}")
    env.close()
    PL.save(name)
    ad = act_root / name            # per-scene subdir, == exp35 layout that analysis.io.load_rollouts walks
    ad.mkdir(parents=True, exist_ok=True)
    arr = np.empty(len(scene_eps), object)
    for i, e in enumerate(scene_eps):
        arr[i] = e
    np.save(ad / f"{name}.npy", arr, allow_pickle=True)       # (6,) ragged, each (T_i,7)
    sr = float(np.mean([r["final_in"] for r in results]))
    print(f"=== [{name}] SR {sr:.3f} ({sum(r['final_in'] for r in results)}/6) saved {len(scene_eps)} eps ===", flush=True)
    return results


def main(a: Args):
    logging.basicConfig(level=logging.INFO, force=True)
    policy = ClientModel(a.server_ip, a.server_port)
    proc = LiberoAbsActionProcessor()
    act_root = pathlib.Path(a.actdir) / (a.act_tag + "_action_files")
    scene_ids = [int(x) for x in a.scenes.split()]
    logging.info(f"[scenes] {scene_ids}  act_tag={a.act_tag}  -> {act_root}")
    allr = []
    for sid in scene_ids:
        allr += run_scene(sid, policy, proc, a, act_root)
    sr = float(np.mean([r["final_in"] for r in allr]))
    print(f"\n=== [{a.act_tag}] D_var eval OVERALL SR {sr:.3f} (n={len(allr)}) ===", flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
