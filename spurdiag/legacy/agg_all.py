"""SR_sel for 20 arms + five-class mutually exclusive failure tree + scene-clustered bootstrap intervals.

t* is chosen as in exp49 (approach_end truncated before the first time any object is lifted; steps whose end-effector xy falls inside the basket projection are excluded).
The decision tree is now three-stage, matching the three physical phases of the task: did not go to the correct object / went to it but did not grasp / grasped but did not place.
**tau_z is no longer used**: it was only used to decide no_attempt, but the z(t*) distributions of real grasps and hovering overlap almost completely,
and any threshold that rejects hovering would misclassify a third of the real successes. The whole tree keeps a single threshold, LIFT=0.03.

final_in always comes from the authoritative source (per-scene eval json; X-VLA uses the "break on success" length criterion),
the replay only provides g_hat and the lift decision -- so SR_place is strictly equal to the SR already in the paper.
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arms import rows, tag

E = os.environ["SPURDIAG_ROOT"] + "/experiments"
D50 = f"{E}/50_sel_all_models"
PB6 = ["milk_1", "bbq_sauce_1", "chocolate_pudding_1",
       "orange_juice_1", "butter_1", "tomato_sauce_1"]
SHORT = {"milk_1": "mil", "bbq_sauce_1": "bbq", "chocolate_pudding_1": "cho",
         "tomato_sauce_1": "tom", "orange_juice_1": "ora", "butter_1": "but"}
LIFT = 0.03
BASKET_MARGIN = 0.02

# the 180-scene replay of the three pi0.5 arms was already done in exp49 and is element-wise bit-exact with this
# version of replay_any.py (regress_pi05_base regression gate); reused directly, not rerun.
REPLAY = {("pi0.5", "base"):   f"{E}/49_selection_rate/replay_base",
          ("pi0.5", "frzact"): f"{E}/49_selection_rate/replay_frzact5999",
          ("pi0.5", "lora"):   f"{E}/49_selection_rate/replay_lora5999"}


def replay_dir(r):
    return REPLAY.get((r["model"], r["arm"]), f"{D50}/replay_{tag(r)}")


def ref_map(r, name, nact):
    if r["refdir"]:
        jp = f"{r['refdir']}/{name}.json"
        if os.path.exists(jp):
            return {x["target"]: bool(x["final_in"])
                    for x in json.load(open(jp)) if x.get("init", 0) == 0}
        return None
    if r["succ_from_len"]:
        return {t: bool(nact[i] < r["maxsteps"]) for i, t in enumerate(PB6)}
    return None


def approach_end(rr):
    dz = rr["objs"][:, :, 2] - rr["objs"][0, :, 2]
    hit = np.where((dz > LIFT).any(axis=1))[0]
    return int(hit[0]) + 1 if len(hit) else len(rr["eef"])


def tstar(rr):
    te = approach_end(rr)
    eef, lb, ub = rr["eef"][:te], rr["lb"], rr["ub"]
    inb = ((eef[:, 0] > lb[0] - BASKET_MARGIN) & (eef[:, 0] < ub[0] + BASKET_MARGIN) &
           (eef[:, 1] > lb[1] - BASKET_MARGIN) & (eef[:, 1] < ub[1] + BASKET_MARGIN))
    zc = np.where(inb, np.inf, eef[:, 2])
    if not np.isfinite(zc).any():
        zc = eef[:, 2]
    t = int(np.argmin(zc))
    return t, float(eef[t, 2])


def load_arm(r, scenes=None):
    d = replay_dir(r)
    out, gate = [], [0, 0]
    for f in sorted(glob.glob(f"{d}/*.npz")):
        name = os.path.basename(f)[:-4]
        if scenes is not None and name not in scenes:
            continue
        z = np.load(f, allow_pickle=True)
        nact = z["nact"]
        ref = ref_map(r, name, nact)
        tg = [str(t) for t in z["targets"]]
        for i, tgt in enumerate(tg):
            eef = z[f"eef{i}"]
            fi = bool(ref[tgt]) if (ref and tgt in ref) else bool(z["final_in"][i])
            if ref and tgt in ref:
                gate[1] += 1
                gate[0] += int(ref[tgt] == bool(z["final_in"][i]))
            rr = dict(scene=name, target=tgt, eef=eef, grip=z[f"grip{i}"],
                      objs=z[f"objs{i}"].reshape(len(eef), 6, 3),
                      lb=z[f"lb{i}"], ub=z[f"ub{i}"],
                      final_in=fi, nact=int(nact[i]), maxsteps=r["maxsteps"])
            rr["t"], rr["z"] = tstar(rr)
            out.append(rr)
    return out, gate


def classify(rs, tau_z=None):
    """Three-stage decision tree matching the three physical phases of the task, nested one inside the other:

      success      : final_in -- the named object ends up in the basket
      wrong_target : g_hat != target -- did not go to the correct object
      not_grasped  : g_hat == target, but the target was never lifted above LIFT -- went to it but did not grasp
      not_placed   : the target was lifted, but is not in the basket at the end -- grasped but did not place

    Mutually exclusive and exhaustive, first match wins in this order, sum asserted at the end. tau_z no longer takes part:
    it was only used to decide no_attempt, but the z(t*) distributions of real grasps and hovering overlap almost completely
    (successes: median .0667 / p90 .0976; not-grasped: median .0616), so any threshold that rejects hovering
    would misclassify a third of the real successes as "never descended". Hence the whole tree keeps only the LIFT threshold.
    "went to it but did not grasp" is deliberately not split into "insufficient precision" and "gripper did not close": closing on nothing
    and never closing are continuous in finger distance, and splitting them would only introduce another ill-defined threshold.

    g_hat = the object closest to the end effector at time t* (current-frame position). SR_sel = P(g_hat == target) = 1 - wrong_target,
    differing only by a few boundary cases "in the basket but g_hat judged as another object", which are reported separately, not hidden.
    """
    for rr in rs:
        t = rr["t"]
        j = int(np.argmin(np.linalg.norm(rr["objs"][t] - rr["eef"][t], axis=1)))
        rr["ghat"] = PB6[j]
        k = PB6.index(rr["target"])
        rr["lifted"] = bool((rr["objs"][:, k, 2] - rr["objs"][0, k, 2] > LIFT).any())
        rr["sel"] = rr["ghat"] == rr["target"]
        if rr["final_in"]:
            c = "success"
        elif not rr["sel"]:
            c = "wrong_target"
        elif not rr["lifted"]:
            c = "not_grasped"
        else:
            c = "not_placed"
        rr["cls"] = c
        rr["timeout"] = rr["nact"] >= rr["maxsteps"]
        plen = float(np.linalg.norm(np.diff(rr["eef"], axis=0), axis=1).sum())
        net = float(np.linalg.norm(rr["eef"][-1] - rr["eef"][0]))
        rr["jitter"] = plen > 0.5 and net / max(plen, 1e-9) < 0.1


def boot_ci(rs, key, nrep=2000, seed=0):
    """Scene-clustered bootstrap: the 6 rollouts of one scene are pseudo-replicates and must be resampled as a group."""
    by = {}
    for rr in rs:
        by.setdefault(rr["scene"], []).append(bool(rr[key]))
    sc = list(by)
    if len(sc) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(nrep):
        pick = rng.integers(0, len(sc), len(sc))
        hits = [x for i in pick for x in by[sc[i]]]
        v.append(np.mean(hits))
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def summarize(r, rs, tau_z, gate, label):
    classify(rs, tau_z)
    n = len(rs)
    cls = {k: 0 for k in ("success", "wrong_target", "not_grasped", "not_placed")}
    for rr in rs:
        cls[rr["cls"]] += 1
    assert sum(cls.values()) == n, (cls, n)
    nsel = sum(rr["sel"] for rr in rs)
    ngr = sum(rr["lifted"] for rr in rs)
    npl = sum(rr["final_in"] for rr in rs)
    lo, hi = boot_ci(rs, "sel")
    wrong = [rr for rr in rs if rr["cls"] == "wrong_target"]
    home = sum(1 for rr in wrong if SHORT[rr["ghat"]] == rr["scene"].split("_")[1])
    viol = sum(1 for rr in rs if rr["final_in"] and not rr["sel"])
    return dict(model=r["model"], arm=r["arm"], label=label, n=n,
                scenes=len({rr["scene"] for rr in rs}), tau_z=tau_z,
                SR_sel=nsel / n, sel_lo=lo, sel_hi=hi,
                SR_grasp=ngr / n, SR_place=npl / n,
                cls={k: v / n for k, v in cls.items()}, cls_n=cls,
                timeout=sum(rr["timeout"] for rr in rs) / n,
                jitter=sum(rr["jitter"] for rr in rs) / n,
                home_bias=(home / len(wrong)) if wrong else None, n_wrong=len(wrong),
                gate_ok=gate[0], gate_n=gate[1], mono_viol=viol)


def main():
    R = rows()
    # ---- pass 1: load all arms, pool z(t*) of successful rollouts to set a global tau_z ----
    data, gates, zok = {}, {}, []
    for i, r in enumerate(R):
        rs, g = load_arm(r)
        if not rs:
            print(f"[missing data] {r['model']}/{r['arm']} -> {replay_dir(r)}")
            continue
        data[i] = rs
        gates[i] = g
        zok += [rr["z"] for rr in rs if rr["final_in"]]
    zok = np.asarray(zok)
    TAU = None          # the decision tree no longer uses a threshold; only print the z(t*) distribution for reference
    print(f"z(t*) of {len(zok)} successful rollouts: median {np.median(zok):.4f} "
          f"p90 {np.percentile(zok,90):.4f} p99 {np.percentile(zok,99):.4f} "
          f"max {zok.max():.4f}   (decision tree no longer uses tau_z)\n")

    out = []
    for i, r in enumerate(R):
        if i not in data:
            continue
        out.append(summarize(r, data[i], TAU, gates[i], f"{r['model']}/{r['arm']}"))
        # pi0.5 is additionally re-reported on the same 30-scene subset, same yardstick as the other models
        if r["model"] == "pi0.5":
            sub = sorted(os.listdir(R[3]["actdir"]))
            rs2, g2 = load_arm(r, scenes=set(sub))
            if rs2:
                out.append(summarize(r, rs2, TAU, g2, f"{r['model']}/{r['arm']} [30 scenes]"))

    dv = {(x["model"], x["arm"]): x["expH_3col"]
          for x in json.load(open(f"{E}/40_faktual_baseline/norot_dvar.json"))}
    print("%-26s %5s %5s %7s %17s %8s %8s %7s %9s" % (
        "arm", "n", "scn", "SR_sel", "95%CI(cluster)", "SR_grsp", "SR_plce",
        "D_var", "fidelity"))
    print("-" * 104)
    for o in out:
        k = (o["model"], "frzact" if o["arm"] == "frzact" else o["arm"])
        d = dv.get((o["model"], o["arm"]))
        print("%-26s %5d %5d %7.3f  [%.3f, %.3f] %8.3f %8.3f %7s %9s%s" % (
            o["label"], o["n"], o["scenes"], o["SR_sel"], o["sel_lo"], o["sel_hi"],
            o["SR_grasp"], o["SR_place"],
            ("%.2f" % d) if d else "-",
            ("%d/%d" % (o["gate_ok"], o["gate_n"])) if o["gate_n"] else "no-ref",
            ("  MONO-VIOL %d" % o["mono_viol"]) if o["mono_viol"] else ""))
    print("\nFailure decision tree (mutually exclusive and exhaustive; fraction of all rollouts of the arm)")
    print("%-26s %8s %12s %11s %11s | %7s %7s | %s" % (
        "arm", "success", "wrong_target", "not_grasped", "not_placed",
        "timeout", "jitter", "home_bias"))
    print("-" * 112)
    for o in out:
        c = o["cls"]
        hb = "%.3f (n=%d)" % (o["home_bias"], o["n_wrong"]) if o["home_bias"] is not None else "-"
        print("%-26s %8.3f %12.3f %11.3f %11.3f | %7.3f %7.3f | %s" % (
            o["label"], c["success"], c["wrong_target"],
            c["not_grasped"], c["not_placed"], o["timeout"], o["jitter"], hb))
    json.dump(dict(tau_z=TAU, arms=out), open(f"{D50}/sel_all.json", "w"),
              indent=1, ensure_ascii=False)
    print(f"\nwrote {D50}/sel_all.json")


if __name__ == "__main__":
    main()
