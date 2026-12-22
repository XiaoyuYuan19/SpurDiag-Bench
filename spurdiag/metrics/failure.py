"""Failure decomposition and SR_sel from the per-step position log (Appendix G of the paper).

Each episode is one of four classes, decided in this order:

  success       the instructed object is in the basket at the final step
  wrong_target  g_hat != target: the policy did not go to the instructed object
  not_grasped   g_hat == target, but the target was never lifted more than LIFT above its start
  not_placed    the target was lifted, but is not in the basket at the end

g_hat is the object closest to the end effector at time t*, the lowest end-effector
position before any object is lifted (positions above the basket are excluded).
SR_sel = P(g_hat == target) = 1 - P(wrong_target), up to the few episodes that succeed
while g_hat is another object; those are counted separately.
"""
import glob
import os

import numpy as np

from .. import layouts as L

LIFT = 0.03            # metres above the start height that counts as lifted
BASKET_MARGIN = 0.02   # metres around the basket bounds excluded from the t* search


def _approach_end(rr):
    dz = rr["objs"][:, :, 2] - rr["objs"][0, :, 2]
    hit = np.where((dz > LIFT).any(axis=1))[0]
    return int(hit[0]) + 1 if len(hit) else len(rr["eef"])


def _tstar(rr):
    te = _approach_end(rr)
    eef, lb, ub = rr["eef"][:te], rr["lb"], rr["ub"]
    inb = ((eef[:, 0] > lb[0] - BASKET_MARGIN) & (eef[:, 0] < ub[0] + BASKET_MARGIN) &
           (eef[:, 1] > lb[1] - BASKET_MARGIN) & (eef[:, 1] < ub[1] + BASKET_MARGIN))
    zc = np.where(inb, np.inf, eef[:, 2])
    if not np.isfinite(zc).any():
        zc = eef[:, 2]
    t = int(np.argmin(zc))
    return t, float(eef[t, 2])


def load_episodes(pos_dir, max_steps=L.MAX_STEPS):
    """Read every <layout>.npz written by spurdiag.metrics.poslog.PosLog."""
    out = []
    for f in sorted(glob.glob(os.path.join(pos_dir, "*.npz"))):
        name = os.path.basename(f)[:-4]
        z = np.load(f, allow_pickle=True)
        for i, tgt in enumerate(str(t) for t in z["targets"]):
            eef = z[f"eef{i}"]
            rr = dict(scene=name, target=tgt, eef=eef, grip=z[f"grip{i}"],
                      objs=z[f"objs{i}"].reshape(len(eef), 6, 3), lb=z[f"lb{i}"], ub=z[f"ub{i}"],
                      final_in=bool(z["final_in"][i]), nact=int(z["nact"][i]), maxsteps=max_steps)
            rr["t"], rr["z"] = _tstar(rr)
            out.append(rr)
    return out


def classify(episodes):
    for rr in episodes:
        t = rr["t"]
        j = int(np.argmin(np.linalg.norm(rr["objs"][t] - rr["eef"][t], axis=1)))
        rr["ghat"] = L.OBJECTS[j]
        k = L.OBJECTS.index(rr["target"])
        rr["lifted"] = bool((rr["objs"][:, k, 2] - rr["objs"][0, k, 2] > LIFT).any())
        rr["sel"] = rr["ghat"] == rr["target"]
        if rr["final_in"]:
            rr["cls"] = "success"
        elif not rr["sel"]:
            rr["cls"] = "wrong_target"
        elif not rr["lifted"]:
            rr["cls"] = "not_grasped"
        else:
            rr["cls"] = "not_placed"
        rr["timeout"] = rr["nact"] >= rr["maxsteps"]
    return episodes


def summarize(episodes):
    n = len(episodes)
    cls = {k: sum(rr["cls"] == k for rr in episodes) for k in ("success", "wrong_target", "not_grasped", "not_placed")}
    assert sum(cls.values()) == n
    sel = sum(rr["sel"] for rr in episodes)
    wrong = [rr for rr in episodes if rr["cls"] == "wrong_target"]
    home = sum(L.SHORT[rr["ghat"]] == rr["scene"].split("_")[1] for rr in wrong)
    return {"episodes": n, "SR": cls["success"] / max(n, 1),
            "failure_decomposition": {k: v / max(n, 1) for k, v in cls.items() if k != "success"},
            "failure_counts": cls, "SR_sel": sel / max(n, 1),
            "success_with_other_ghat": sum(rr["final_in"] and not rr["sel"] for rr in episodes),
            "wrong_target_grasped_home_slot_object": home,
            "timeouts": sum(rr["timeout"] for rr in episodes)}


def bootstrap_ci(episodes, key, nrep=2000, seed=0):
    rng = np.random.default_rng(seed)
    v = np.array([rr["cls"] == key for rr in episodes], float)
    bs = [rng.choice(v, len(v)).mean() for _ in range(nrep)]
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
