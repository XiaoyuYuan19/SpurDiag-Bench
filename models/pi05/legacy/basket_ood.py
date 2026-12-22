"""exp23: place-in-basket 180x6 held-out-OOD eval. FAITHFUL copy of the standard exp20.5/exp19.3
hole_ood.py (same SLOTS, same teleport, same train/hole/far regimes, same 180-scene protocol) —
the ONLY change is SUCCESS: the prompted object ends up INSIDE the LIVE basket contain-region box
(placement), instead of the grasp heuristic. Placement is longer than grasp so MAX_STEPS=400.
  train  target inside the training bbox, OUTSIDE the hole   -> in-distribution control
  hole   target INSIDE the hole (surrounded by trained positions) -> INTERPOLATION OOD
  far    target OUTSIDE the training bbox                     -> EXTRAPOLATION OOD
The 5 non-target objects are always placed in the trained region (bbox, outside hole). Serve the
checkpoint with serve_ood.py first; run one --scene_idx per call, shard scenes for concurrency."""
import collections, dataclasses, glob, json, logging, math, pathlib
import numpy as np, torch, tyro, imageio
from libero.libero.envs import OffScreenRenderEnv
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _wcp

ROOT = pathlib.Path(__file__).resolve().parents[2]
SUITE = "libero_position_binding_v6"
BDDL_DIR = ROOT / "data" / "bddl" / SUITE
INIT_DIR = ROOT / "data" / "init_files" / SUITE
PB6 = ["milk_1", "bbq_sauce_1", "chocolate_pudding_1", "orange_juice_1", "butter_1", "tomato_sauce_1"]
PROMPTS = {o: f"Pick the {n} and place it in the basket" for o, n in zip(
    PB6, ["milk", "bbq sauce", "chocolate pudding", "orange juice", "butter", "tomato sauce"])}
SHORT = {"milk_1": "mil", "bbq_sauce_1": "bbq", "chocolate_pudding_1": "cho",
         "tomato_sauce_1": "tom", "orange_juice_1": "ora", "butter_1": "but"}
SLOTS = np.array([[-0.119, -0.239], [0.050, -0.100], [-0.149, 0.058],
                  [0.102, -0.198], [0.148, 0.030], [-0.199, -0.080]])
TRAIN_LO, TRAIN_HI = SLOTS.min(0), SLOTS.max(0)
HOLE_C = np.array([-0.03, -0.09]); HOLE_R = 0.05
DUMMY = [0.0] * 6 + [-1.0]
MAX_STEPS = 400          # placement is longer than grasp (oracle ~150-160; give the policy headroom)


@dataclasses.dataclass
class Args:
    scene_idx: int = 0
    save_videos: int = 2         # save mp4 only for scene_idx < this; -1=all, 0=none, 2=scene 0&1
    n_per: int = 1               # layouts per (regime, target)  -- standard 180x6 uses 1
    regimes: str = "train,hole,far"
    min_dist: float = 0.08
    far_min: float = 0.05
    expand_x: float = 0.31
    clamp_y_lo: float = -0.36
    clamp_y_hi: float = 0.20
    targets: str = ""
    host: str = "0.0.0.0"
    port: int = 8402
    resize_size: int = 224
    replan_steps: int = 5
    num_steps_wait: int = 10
    seed: int = 100
    fps: int = 20
    out: str = "results_basket"
    viddir: str = "videos_basket"


def _dist_to_box(p):
    return float(np.linalg.norm(np.maximum(np.maximum(TRAIN_LO - p, p - TRAIN_HI), 0.0)))


def _reach(p, a):
    return -a.expand_x <= p[0] <= a.expand_x and a.clamp_y_lo <= p[1] <= a.clamp_y_hi


def _quat2axisangle(q):
    q = np.array(q); q[3] = max(-1.0, min(1.0, q[3]))
    den = np.sqrt(1.0 - q[3] * q[3])
    return np.zeros(3) if math.isclose(den, 0.0) else (q[:3] * 2.0 * math.acos(q[3])) / den


def _prep(im, sz):
    im = np.ascontiguousarray(im[::-1, ::-1])
    return image_tools.convert_to_uint8(image_tools.resize_with_pad(im, sz, sz))


def _basket_box(sim):
    """LIVE (center, lb, ub) of the basket contain-region box, matching libero in_box()."""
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


def _sample_target(rng, regime, a):
    for _ in range(40000):
        if regime == "hole":
            ang = rng.uniform(0, 2 * np.pi); r = HOLE_R * np.sqrt(rng.uniform(0, 1))
            p = HOLE_C + r * np.array([np.cos(ang), np.sin(ang)])
        elif regime == "train":
            p = rng.uniform(TRAIN_LO, TRAIN_HI)
            if np.linalg.norm(p - HOLE_C) < HOLE_R:
                continue
        else:  # far
            p = rng.uniform([-a.expand_x, a.clamp_y_lo], [a.expand_x, a.clamp_y_hi])
            if _dist_to_box(p) < a.far_min:
                continue
        if _reach(p, a):
            return p
    raise RuntimeError(f"target sampling failed for regime={regime}")


def _sample_others(rng, target_obj, tp, a):
    others = {}
    for o in PB6:
        if o == target_obj:
            continue
        for _ in range(40000):
            p = rng.uniform(TRAIN_LO, TRAIN_HI)
            if np.linalg.norm(p - HOLE_C) < HOLE_R:
                continue
            if np.linalg.norm(p - tp) < a.min_dist:
                continue
            if any(np.linalg.norm(p - q) < a.min_dist for q in others.values()):
                continue
            others[o] = p; break
        else:
            raise RuntimeError("other-object sampling failed")
    return np.array([tp if o == target_obj else others[o] for o in PB6])


def _teleport(env, xy):
    sim = env.env.sim if hasattr(env, "env") else env.sim
    for o, p in zip(PB6, xy):
        jn = [j for j in sim.model.joint_names if j.startswith(o)][0]
        q = sim.data.get_joint_qpos(jn).copy(); q[0], q[1] = p[0], p[1]
        sim.data.set_joint_qpos(jn, q)
    sim.forward()


def _setup(env, init, xy, a):
    env.reset(); env.set_init_state(init[0])
    for _ in range(a.num_steps_wait):
        env.step(DUMMY)
    _teleport(env, xy)
    for _ in range(a.num_steps_wait):
        obs, _, _, _ = env.step(DUMMY)
    return obs


def run_one(client, env, obs, target, a, frames):
    """SUCCESS = prompted target ends up inside the LIVE basket box (placement)."""
    sim = env.env.sim if hasattr(env, "env") else env.sim
    plan = collections.deque()
    t, ever_in = 0, False
    while t < MAX_STEPS + a.num_steps_wait:
        frames.append(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]))
        try:
            if t < a.num_steps_wait:
                obs, _, done, _ = env.step(DUMMY); t += 1; continue
            _, box_lb, box_ub = _basket_box(sim)
            if _in_box(np.asarray(obs[target + "_pos"][:3], np.float32), box_lb, box_ub):
                ever_in = True
            if not plan:
                el = {"observation/image": _prep(obs["agentview_image"], a.resize_size),
                      "observation/wrist_image": _prep(obs["robot0_eye_in_hand_image"], a.resize_size),
                      "observation/state": np.concatenate((
                          obs["robot0_eef_pos"], _quat2axisangle(obs["robot0_eef_quat"]),
                          obs["robot0_gripper_qpos"])).astype(np.float32),
                      "prompt": PROMPTS[target]}
                plan.extend(np.asarray(client.infer(el)["actions"])[: a.replan_steps])
            obs, _, done, _ = env.step(plan.popleft().tolist())
            if done:            # env `done` fires only for the bddl goal object; safe early-exit
                break
            t += 1
        except Exception as e:
            logging.error(f"step {t}: {e}"); break
    _, box_lb, box_ub = _basket_box(sim)
    final_in = _in_box(np.asarray(obs[target + "_pos"][:3], np.float32), box_lb, box_ub)
    return bool(final_in), bool(ever_in), t


def main(a: Args) -> None:
    bddl = sorted(glob.glob(str(BDDL_DIR / "*.bddl")))[a.scene_idx]
    name = pathlib.Path(bddl).stem
    init = np.asarray(torch.load(str(INIT_DIR / f"{name}.pruned_init"), weights_only=False))
    targets = [t for t in a.targets.split(",") if t] or PB6
    here = pathlib.Path(__file__).resolve().parent
    out_dir = here / a.out; out_dir.mkdir(parents=True, exist_ok=True)
    client = _wcp.WebsocketClientPolicy(a.host, a.port)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
    env.seed(a.seed)
    rng = np.random.default_rng(a.seed + a.scene_idx)
    logging.info(f"[{name}] hole C={HOLE_C.tolist()} R={HOLE_R}  bbox x[{TRAIN_LO[0]:.3f},{TRAIN_HI[0]:.3f}] "
                 f"y[{TRAIN_LO[1]:.3f},{TRAIN_HI[1]:.3f}]")
    results = []
    for regime in [r for r in a.regimes.split(",") if r]:
        for target in targets:
            for L in range(a.n_per):
                tp = _sample_target(rng, regime, a)
                xy = _sample_others(rng, target, tp, a)
                obs = _setup(env, init, xy, a)
                actual = np.asarray(obs[target + "_pos"][:2], np.float32)
                r_hole = round(float(np.linalg.norm(actual - HOLE_C)) * 100, 1)
                d_box = round(_dist_to_box(actual) * 100, 1)
                frames = []
                final_in, ever_in, steps = run_one(client, env, obs, target, a, frames)
                if L == 0 and frames and (a.save_videos < 0 or a.scene_idx < a.save_videos):
                    vd = here / a.viddir / name; vd.mkdir(parents=True, exist_ok=True)
                    imageio.mimwrite(vd / f"{regime}_ask-{SHORT[target]}_{'IN' if final_in else 'OUT'}.mp4",
                                     frames, fps=a.fps, quality=8)
                results.append({"scene": name, "regime": regime, "target": target, "layout": L,
                                "final_in": final_in, "ever_in": ever_in, "steps": steps,
                                "r_from_hole_cm": r_hole, "d_outside_box_cm": d_box})
                json.dump(results, open(out_dir / f"{name}.json", "w"), indent=1)
                logging.info(f"[{name}] {regime:5} ask={SHORT[target]} r_hole={r_hole}cm "
                             f"d_box={d_box}cm final_in={final_in} ever_in={ever_in} steps={steps}")
    env.close()
    print(f"\n=== [{name}] placement SR by regime ===")
    for regime in [r for r in a.regimes.split(",") if r]:
        rr = [x for x in results if x["regime"] == regime]
        if rr:
            sr = np.mean([x["final_in"] for x in rr])
            print(f"  {regime:5}: final_in SR {sr:.3f} ({sum(x['final_in'] for x in rr)}/{len(rr)})")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
