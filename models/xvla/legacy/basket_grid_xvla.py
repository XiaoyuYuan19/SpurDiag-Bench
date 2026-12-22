"""S4.1 grid eval for X-VLA (official-recipe basket oracle) — client-server variant.
Same eval set/protocol as the UniVLA/JEPA/OpenVLA basket grids: iterate the 180
libero_position_binding_v6 bddl (each = one position order placing the 6 objects at the FIXED
2x3 grid slots), use each bddl's pruned_init states (NO teleport), and for EACH scene ask for
ALL 6 objects (x6) x n_init. Success = the PROMPTED target ends up INSIDE the LIVE basket box
(_in_box, final frame). Report SR only (home/cond = SR sliced by whether the target sits in its
home slot, for the binding-repair readout).
Policy = X-VLA deploy.py FastAPI server (abs action), queried via ClientModel (identical path to
libero_client.py). --scenes selects a subset for a small-batch run.
"""
import dataclasses, glob, json, logging, os, pathlib, sys
import numpy as np, torch, tyro, imageio

XV = "/scratch/project_2019711/xyuan/SpurDiag-Bench/backbone/xvla"
LIBERO = "/scratch/project_2019711/xyuan/SpurDiag-Bench/backbone/openpi/third_party/libero"
sys.path.insert(0, XV); sys.path.insert(0, LIBERO)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from libero.libero.envs import OffScreenRenderEnv                                    # noqa: E402
from evaluation.libero.libero_client import ClientModel, LiberoAbsActionProcessor, _flip_agentview  # noqa: E402

ROOT = pathlib.Path("/scratch/project_2019711/xyuan/SpurDiag-Bench")
SUITE = "libero_position_binding_v6"
BDDL_DIR = ROOT / "data" / "bddl" / SUITE
INIT_DIR = ROOT / "data" / "init_files" / SUITE
PB6 = ["milk_1", "bbq_sauce_1", "chocolate_pudding_1", "orange_juice_1", "butter_1", "tomato_sauce_1"]
PROMPTS = {o: f"pick up the {n} and place it in the basket" for o, n in zip(   # official wording, == training
    PB6, ["milk", "bbq sauce", "chocolate pudding", "orange juice", "butter", "tomato sauce"])}
SHORT = {"milk_1": "mil", "bbq_sauce_1": "bbq", "chocolate_pudding_1": "cho",
         "tomato_sauce_1": "tom", "orange_juice_1": "ora", "butter_1": "but"}
DUMMY = [0.0] * 6 + [-1.0]


@dataclasses.dataclass
class Args:
    server_ip: str = "127.0.0.1"
    server_port: int = 8010
    scenes: str = "0 15 30 45 60 75 90 105 120 135 150 165"   # small-batch: 12 uniform scenes
    n_init: int = 1
    num_steps_wait: int = 10
    max_steps: int = 800          # == libero_object horizon in libero_client (was 350: too short)
    init_seed: int = 42           # == libero_client init_seed; env seeded init_seed+100 per rollout
    out: str = "results_basket_grid"
    tag: str = "model"
    save_video: int = 0           # 1 = save an mp4 per (scene,target) into viddir/<scene>/
    viddir: str = "videos_grid"
    fps: int = 20


def _basket_box(sim):
    sname = next(s for s in sim.model.site_names if "basket" in s and "contain" in s)
    sid = sim.model.site_name2id(sname)
    pos = np.array(sim.data.site_xpos[sid], np.float32)
    mat = np.array(sim.data.site_xmat[sid], np.float32).reshape(3, 3)
    size = np.array(sim.model.site_size[sid], np.float32)
    total = np.abs(mat @ size)
    lb = pos - total; lb[2] -= 0.01
    ub = pos + total
    return pos, lb, ub


def _in_box(p, lb, ub):
    return bool(np.all(np.asarray(p) > lb) and np.all(np.asarray(p) < ub))


def run_one(policy, proc, env, init_state, target, a):
    env.seed(a.init_seed + 100)         # match libero_client per-rollout env seeding (eval_time=1 -> +100)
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
    frames = []
    for t in range(a.max_steps):
        obs["robo_ori"] = proc.Mat_to_Rotate6D(env.env.robots[0].controller.ee_ori_mat)
        obs["robo_pos"] = env.env.robots[0].controller.ee_pos
        action = policy.step(obs, prompt)
        if a.save_video:
            frames.append(_flip_agentview(obs["agentview_image"]))   # upright, same view the policy sees
        obs, _, _, _ = env.step(action)
        steps = t + 1
        _, lb, ub = _basket_box(sim)
        if _in_box(np.asarray(obs[target + "_pos"][:3], np.float32), lb, ub):
            success = True
            break                       # mirror libero_client's `if done: break` (stop on success)
    return bool(success), bool(success), steps, frames


def run_scene(scene_idx, policy, proc, a, out_dir):
    bddls = sorted(glob.glob(str(BDDL_DIR / "*.bddl")))
    assert len(bddls) == 180, f"expected 180 bddl, got {len(bddls)}"
    bddl = bddls[scene_idx]
    name = pathlib.Path(bddl).stem
    init = np.asarray(torch.load(str(INIT_DIR / f"{name}.pruned_init"), weights_only=False))
    n_init = min(a.n_init, init.shape[0])
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
    results = []
    for target in PB6:                         # the x6: every scene asks for all 6 objects
        for k in range(n_init):
            final_in, ever_in, steps, frames = run_one(policy, proc, env, init[k], target, a)
            results.append({"scene": name, "target": target, "init": k,
                            "final_in": final_in, "ever_in": ever_in, "steps": steps,
                            "target_in_prior_slot": SHORT[target] == name.split("_")[1]})
            json.dump(results, open(out_dir / f"{name}.json", "w"), indent=1)
            if a.save_video and frames:
                vd = pathlib.Path(a.viddir) / name
                vd.mkdir(parents=True, exist_ok=True)
                tag = "IN" if final_in else "OUT"
                imageio.mimwrite(str(vd / f"ask-{SHORT[target]}_{tag}.mp4"), frames, fps=a.fps, quality=8)
            logging.info(f"[{name}] ask={SHORT[target]} init{k} final_in={final_in} ever_in={ever_in} steps={steps}")
    env.close()
    sr = float(np.mean([r["final_in"] for r in results]))
    print(f"=== [{name}] SR {sr:.3f} ({sum(r['final_in'] for r in results)}/{len(results)}) ===", flush=True)
    return results


def main(a: Args):
    logging.basicConfig(level=logging.INFO, force=True)
    out_dir = pathlib.Path(a.out) / a.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    policy = ClientModel(a.server_ip, a.server_port)
    proc = LiberoAbsActionProcessor()
    scene_ids = [int(x) for x in a.scenes.split()]
    allr = []
    for sid in scene_ids:
        allr += run_scene(sid, policy, proc, a, out_dir)
    sr = float(np.mean([r["final_in"] for r in allr]))
    home = [r for r in allr if r["target_in_prior_slot"]]
    cond = [r for r in allr if not r["target_in_prior_slot"]]
    home_sr = float(np.mean([r["final_in"] for r in home])) if home else float("nan")
    cond_sr = float(np.mean([r["final_in"] for r in cond])) if cond else float("nan")
    summ = {"tag": a.tag, "n": len(allr), "SR": sr,
            "home_SR": home_sr, "home_n": len(home),
            "cond_SR": cond_sr, "cond_n": len(cond),
            "scenes": scene_ids}
    json.dump(summ, open(out_dir / "_summary.json", "w"), indent=1)
    print(f"\n=== [{a.tag}] OVERALL SR {sr:.3f} (n={len(allr)}) | "
          f"home {home_sr:.3f} (n={len(home)}) | cond {cond_sr:.3f} (n={len(cond)}) ===", flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
