"""exp13B: PLACE-IN-BASKET oracle demos (v2.1, geometry-grounded, anti-ram).

WHY v2 FAILED (done_t=None despite "success")
----------------------------------------------
Success = env `done` = In(object, basket_1_contain_region). The contain region is a SITE;
for a site `check_contact()` ALWAYS returns True, so `In` reduces to pure GEOMETRIC
CONTAINMENT: the object BODY CENTER must lie inside the live box (robot frame):
    x in (-0.062, 0.060),  y in (0.202, 0.324),  z in (-0.012, 0.137)
Two coupled bugs in v2:
  (1) CARRY drove the object laterally at z=0.12, but the basket WALL-TOP is z~0.145. So it
      plowed the object/gripper THROUGH the walls -> rammed the pushable basket
      (free joint, mass 0.136 kg) and never centered.
  (2) The box was read ONCE at episode start. After the basket was shoved, `final_in` passed
      on STALE coords while the real `done` (live box) never fired -> saved hover demos.

THE FIX (all numbers from measured geometry + verified by the libero_object bddl)
---------------------------------------------------------------------------------
Crux: the success-box TOP (0.137) is BELOW the wall-top (0.145). You cannot be "in the box"
and "above the walls" at the same time, so the only collision-free placement is:
  raise the OBJECT above the walls -> move laterally to the basket centre -> descend PURE
  VERTICAL into the box -> release.
Invariants (every step): (i) all lateral motion happens with the object ABOVE the wall-top;
(ii) the descent into the basket is pure-vertical, xy locked on the LIVE basket centre;
(iii) the basket box is re-read LIVE every step -- both the waypoints and the success check.
Success = the real env `done` fired (done_any). The stale geometric surrogate is NOT accepted.

Gripper is position-controlled and self-stops at contact: full-open (7.9 cm) clears every
object (widest dia 7.4 cm), full-close holds every object without crushing -> NO per-object
width. HEIGHT is per-object: grasp descends to the live object centre; LIFT raises the object
CENTRE to WALL_CLEAR + h so the object BOTTOM sits at WALL_CLEAR (0.163) regardless of object.

Phases (closed-loop on live sim state):
  APPROACH : eef above object, gripper open
  DESCEND  : lower to the live object centre, open
  GRASP    : close, hold
  LIFT     : raise the OBJECT centre to WALL_CLEAR + h (bottom clears wall-top 0.145 by ~1.8cm);
             GRASP GATE -- object must rise with the eef or the episode is aborted
  ALIGN    : at that high altitude, move the OBJECT xy onto the LIVE basket centre (above walls)
  LOWER    : lock xy on the LIVE basket centre, pure-vertical descent to place_obj_z
  RELEASE  : open, hold in place so the object drops straight down and rests inside
  RETREAT  : lift the eef clear, settle; success = env `done` fired

Output: data/demos_oracle_basket/ep_*.npz (same schema as oracle_collect.py).
Client venv, MUJOCO_GL=egl.
"""
import collections, dataclasses, glob, json, math, pathlib, re
import numpy as np
import torch
import tyro
import logging
import imageio
from libero.libero.envs import OffScreenRenderEnv

ROOT = pathlib.Path(__file__).resolve().parents[2]
SUITE = "libero_position_binding_v6"
BDDL_DIR = ROOT / "data" / "bddl" / SUITE
INIT_DIR = ROOT / "data" / "init_files" / SUITE
OUT_DIR = ROOT / "data" / "demos_basket_v1"              # exp22.1 (fixed grasp+release)
DUMMY = [0.0] * 6 + [-1.0]
PB6 = ["milk_1", "bbq_sauce_1", "chocolate_pudding_1", "orange_juice_1", "butter_1", "tomato_sauce_1"]
PROMPTS = {
    "milk_1": "Pick the milk and place it in the basket",
    "bbq_sauce_1": "Pick the bbq sauce and place it in the basket",
    "chocolate_pudding_1": "Pick the chocolate pudding and place it in the basket",
    "orange_juice_1": "Pick the orange juice and place it in the basket",
    "butter_1": "Pick the butter and place it in the basket",
    "tomato_sauce_1": "Pick the tomato sauce and place it in the basket",
}
# measured object half-heights h = height/2 (probe_geom.py); decides how high to lift.
HALF_H = {
    "milk_1": 0.085, "orange_juice_1": 0.087, "bbq_sauce_1": 0.066,
    "tomato_sauce_1": 0.042, "chocolate_pudding_1": 0.042, "butter_1": 0.039,
}
WALL_CLEAR = 0.163       # target height of the OBJECT BOTTOM during lateral moves (wall-top 0.145 + 1.8cm)
APPROACH_Z = 0.24        # exp22.1: move ABOVE all objects before descending (no lateral sweep through neighbours)
PLACE_EEF_Z = 0.155      # exp22.1 v3: LOWER stops the EEF here so fingertips (eef-0.011=0.144)
                         # stay above the basket rim (wall-top 0.145); the object dangles into the
                         # opening and is DROPPED in. Gripper never enters the basket -> no ram.
HOLE_C = np.array([-0.03, -0.09], np.float32)   # exp19/20 held-out circle (interpolation OOD)
HOLE_R = 0.05                                    # collect FREELY; the split is a convert-time filter on target start-xy
MIN_DIST, MARGIN = 0.07, 0.01
KP = 14.0


@dataclasses.dataclass
class Args:
    episodes: int = 2
    shard: int = 0
    resize_size: int = 224
    num_steps_wait: int = 10
    seed: int = 3000
    z_above: float = 0.10       # approach height above the object centre
    z_grasp: float = 0.005      # grasp height offset above the object centre
    place_obj_z: float = 0.05   # object-centre target while lowering into the basket (box z in (-0.012, 0.137))
    grasp_gate: float = 0.05    # object must rise at least this much during LIFT or the grasp failed
    max_steps: int = 400
    settle: int = 30            # RETREAT steps: lift the eef clear and let the object settle
    verbose: bool = True
    save_video: bool = False    # save an mp4 of EVERY episode (debug), upright frames
    only_targets: str = ""      # smoke: comma list (e.g. "but,cho" or "butter_1,chocolate_pudding_1")


def _quat2axisangle(quat):
    quat = np.array(quat); quat[3] = max(-1.0, min(1.0, quat[3]))
    den = np.sqrt(1.0 - quat[3] * quat[3])
    return np.zeros(3) if math.isclose(den, 0.0) else (quat[:3] * 2.0 * math.acos(quat[3])) / den


def _raw(im):
    return np.ascontiguousarray(im[::-1, ::-1])


def _sample_layout(rng, lo, hi, k=6, min_dist=MIN_DIST, tries=2000):
    pts = []
    for _ in range(tries):
        p = rng.uniform(lo, hi)
        if all(np.linalg.norm(p - q) >= min_dist for q in pts):
            pts.append(p)
            if len(pts) == k:
                return np.array(pts)
    raise RuntimeError("layout sampling failed")


def _act(eef, wp, grip):
    """P-controller toward a world eef waypoint, gripper fixed pointing down."""
    d = np.asarray(wp) - np.asarray(eef)
    dpos = np.clip(KP * d, -1.0, 1.0)
    return np.asarray([dpos[0], dpos[1], dpos[2], 0.0, 0.0, 0.0, float(grip)], np.float32)


def _wp_for_object(eef, obj, tx, ty, tz):
    """eef waypoint that drives the OBJECT (rigidly grasped) toward world (tx,ty,tz)."""
    return [eef[0] + (tx - obj[0]), eef[1] + (ty - obj[1]), eef[2] + (tz - obj[2])]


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


def _goal_object(bddl_path):
    """The object the env `done` predicate actually checks: (In X_1 basket_1_contain_region).
    MUST manipulate THIS object, else done never fires no matter how clean the placement."""
    txt = pathlib.Path(bddl_path).read_text()
    m = re.search(r"\(In\s+(\w+?_1)\s+basket", txt)
    if m is None:
        raise RuntimeError(f"no (In X basket) goal in {bddl_path}")
    return m.group(1)


def main(a: Args) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bddls = sorted(glob.glob(str(BDDL_DIR / "*.bddl")))
    if a.only_targets:
        want = set(a.only_targets.split(","))
        bddls = [b for b in bddls if _goal_object(b) in want or _goal_object(b)[:3] in want]
        assert bddls, f"no bddl with goal in {want}"
    rng = np.random.default_rng(a.seed + a.shard * 100003)
    n_succ = 0
    metas = []

    for ep in range(a.episodes):
        bddl = bddls[int(rng.integers(len(bddls)))]
        name = pathlib.Path(bddl).stem
        target = _goal_object(bddl)   # the object the env actually scores, not ep%6
        h = HALF_H[target]
        grasp_up = 0.15 * h            # grasp just above centre; higher (0.5h) WEDGES tall objects -> carried out on release
        place_z = h + 0.01            # rest height of THIS object; lower to here, don't jam the floor
        init = np.asarray(torch.load(str(INIT_DIR / f"{name}.pruned_init"), weights_only=False))
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
        env.seed(a.seed + a.shard * 100003 + ep)
        env.reset()
        obs = env.set_init_state(init[0])
        for _ in range(a.num_steps_wait):
            obs, _, _, _ = env.step(DUMMY)

        # teleport to a continuous decorrelated layout (instruction->slot correlation removed)
        slot_xy = np.array([obs[f"{o}_pos"][:2] for o in PB6], np.float32)
        lo, hi = slot_xy.min(0) + MARGIN, slot_xy.max(0) - MARGIN
        new_xy = _sample_layout(rng, lo, hi)
        sim = env.env.sim if hasattr(env, "env") else env.sim
        for o, xy in zip(PB6, new_xy):
            jn = [j for j in sim.model.joint_names if j.startswith(o)]
            q = sim.data.get_joint_qpos(jn[0]).copy()
            q[0], q[1] = xy
            sim.data.set_joint_qpos(jn[0], q)
        sim.forward()
        for _ in range(a.num_steps_wait):
            obs, _, _, _ = env.step(DUMMY)

        z0 = float(obs[f"{target}_pos"][2])
        gz = z0 + grasp_up            # constant grasp height for APPROACH/DESCEND/GRASP
        layout = {o: np.asarray(obs[f"{o}_pos"][:2], np.float32) for o in PB6}
        imgs, wrists, states, acts = [], [], [], []

        phase, hold = "APPROACH", 0
        done, done_any, done_t = False, False, None
        aborted = False
        hold_xy = None
        ez_hist = collections.deque(maxlen=6)
        box_lb = box_ub = None

        for t in range(a.max_steps):
            eef = np.asarray(obs["robot0_eef_pos"], np.float32)
            tgt = np.asarray(obs[f"{target}_pos"][:3], np.float32)
            box_c, box_lb, box_ub = _basket_box(sim)          # LIVE basket every step
            xy_dist = float(np.linalg.norm(eef[:2] - tgt[:2]))
            obj_xy_err = float(np.linalg.norm(tgt[:2] - box_c[:2]))
            ez_hist.append(float(eef[2]))
            eef_stalled = len(ez_hist) == 6 and (max(ez_hist) - min(ez_hist)) < 0.003

            if phase == "APPROACH":
                wp = [tgt[0], tgt[1], APPROACH_Z]; grip = -1.0
                if xy_dist < 0.02 and abs(eef[2] - APPROACH_Z) < 0.03:
                    phase = "DESCEND"; ez_hist.clear()
            elif phase == "DESCEND":
                wp = [tgt[0], tgt[1], gz]; grip = -1.0
                if eef[2] < gz + 0.02 or (xy_dist < 0.03 and eef_stalled):
                    phase, hold = "GRASP", 0
            elif phase == "GRASP":
                wp = [tgt[0], tgt[1], gz]; grip = 1.0
                hold += 1
                if hold >= 14:
                    phase = "LIFT"; hold_xy = tgt[:2].copy()
            elif phase == "LIFT":
                # raise STRAIGHT UP with eef-xy locked at the grasp point (proven-stable pick);
                # watch the OBJECT rise for the gate/exit. No lateral correction to shear a marginal grip.
                wp = [hold_xy[0], hold_xy[1], z0 + 0.22]; grip = 1.0
                # grasp gate: eef climbing but the object not following -> failed grasp
                if eef[2] > z0 + 0.18 and (float(tgt[2]) - z0) < a.grasp_gate:
                    aborted = True; break
                if float(tgt[2]) > WALL_CLEAR + h - 0.015:
                    phase = "ALIGN"
            elif phase == "ALIGN":
                # high above the walls: slide the OBJECT xy onto the LIVE basket centre
                wp = _wp_for_object(eef, tgt, box_c[0], box_c[1], WALL_CLEAR + h); grip = 1.0
                if obj_xy_err < 0.008:
                    phase = "LOWER"; ez_hist.clear()
            elif phase == "LOWER":
                # drive object xy onto the LIVE basket centre, but lower the EEF only to PLACE_EEF_Z
                # (fingertips clear the rim). Aiming at PLACE_EEF_Z makes the controller settle here
                # instead of blowing past a guard toward the floor. Object dangles into the opening.
                wp = [eef[0] + (box_c[0] - tgt[0]), eef[1] + (box_c[1] - tgt[1]), PLACE_EEF_Z]; grip = 1.0
                if eef[2] < PLACE_EEF_Z + 0.012 or done:
                    phase, hold = "RELEASE", 0
            elif phase == "RELEASE":
                wp = [eef[0], eef[1], eef[2]]; grip = -1.0
                hold += 1
                if hold >= 25:
                    phase, hold = "RETREAT", 0
            else:  # RETREAT
                wp = [eef[0], eef[1], eef[2] + 0.02]; grip = -1.0
                hold += 1

            act = _act(eef, wp, grip)
            imgs.append(_raw(obs["agentview_image"]))
            wrists.append(_raw(obs["robot0_eye_in_hand_image"]))
            states.append(np.concatenate((
                obs["robot0_eef_pos"], _quat2axisangle(obs["robot0_eef_quat"]),
                obs["robot0_gripper_qpos"])).astype(np.float32))
            acts.append(act)
            obs, _, done, _ = env.step(act.tolist())

            if done:
                done_any = True
                if done_t is None:
                    done_t = t
            if phase == "RETREAT" and hold >= a.settle:
                break
            if a.verbose and t % 5 == 0:
                logging.info(f"  ep{ep} t{t} phase={phase} objxy_err={obj_xy_err:.3f} "
                             f"objz={float(tgt[2]):.3f} eefz={eef[2]:.3f} done={done}")

        # success = the REAL env predicate fired; final_in uses the LIVE box as a cross-check only
        final_in = _in_box(np.asarray(obs[f"{target}_pos"][:3], np.float32), box_lb, box_ub)
        succ = (not aborted) and done_any and final_in

        if a.save_video:
            vdir = ROOT / "experiments" / "22_1_basket_fix" / "videos"
            vdir.mkdir(parents=True, exist_ok=True)
            tag = "OK" if succ else ("ABORT" if aborted else "FAIL")
            imageio.mimwrite(vdir / f"s{a.shard:02d}_ep{ep:02d}_{target[:3]}_{tag}.mp4",
                             imgs, fps=20, quality=8)  # imgs already upright

        if succ:
            fn = OUT_DIR / f"ep_s{a.shard:02d}_{ep:05d}.npz"
            np.savez_compressed(fn, images=np.stack(imgs), wrists=np.stack(wrists),
                                states=np.stack(states), actions=np.stack(acts),
                                prompt=PROMPTS[target], target=target, scene=name,
                                layout=np.stack([layout[o] for o in PB6]), done_t=done_t or -1)
            n_succ += 1
        in_hole = bool(float(np.linalg.norm(np.asarray(layout[target], np.float32) - HOLE_C)) < HOLE_R)
        metas.append({"ep": ep, "target": target, "scene": name, "success": bool(succ),
                      "aborted": bool(aborted), "steps": len(acts),
                      "done_t": done_t if done_t is not None else -1, "final_in": bool(final_in),
                      "in_hole": in_hole})
        json.dump(metas, open(OUT_DIR / f"meta_s{a.shard:02d}.json", "w"), indent=1)
        logging.info(f"[basket shard{a.shard} ep{ep}] target={target[:3]} success={succ} "
                     f"aborted={aborted} done_t={done_t} final_in={final_in} steps={len(acts)}")
        env.close()

    logging.info(f"basket shard {a.shard}: {n_succ}/{a.episodes} successes "
                 f"({100 * n_succ / max(a.episodes, 1):.0f}%)")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
