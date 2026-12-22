"""issue #34/#36: 20 个臂的 SR_sel + 五类互斥失败树 + 按场景聚类 bootstrap 区间。

t* 的取法沿用 exp49(approach_end 截断在第一次有物体被抬起之前、排除末端 xy 落在筐投影内的步)。
判定树改成三段式,对应任务的三个物理阶段:没朝正确物体去 / 朝对了没抓到 / 抓到了没放好。
**不再用 τ_z**:它原来只用来判 no_attempt,而真抓取与悬停的 z(t*) 分布几乎完全重叠,
任何能卡掉悬停的阈值都会把三分之一的真成功误判掉。整棵树只剩 LIFT=0.03 一个阈值。

final_in 一律取权威来源(逐场景 eval json;X-VLA 用「成功即 break」的长度判据),
重放只提供 ĝ 和抬起判定 —— 这样 SR_place 严格等于论文里已有的 SR。
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arms import rows, tag

E = "/scratch/project_2019711/xyuan/SpurDiag-Bench/experiments"
D50 = f"{E}/50_sel_all_models"
PB6 = ["milk_1", "bbq_sauce_1", "chocolate_pudding_1",
       "orange_juice_1", "butter_1", "tomato_sauce_1"]
SHORT = {"milk_1": "mil", "bbq_sauce_1": "bbq", "chocolate_pudding_1": "cho",
         "tomato_sauce_1": "tom", "orange_juice_1": "ora", "butter_1": "but"}
LIFT = 0.03
BASKET_MARGIN = 0.02

# π0.5 三臂的 180 场景重放 exp49 已经做过,且与本版 replay_any.py 逐元素 bit-exact
# (regress_pi05_base 回归门),直接复用,不重跑。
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
    """三段式判定树,对应任务的三个物理阶段,一层套一层:

      success      : final_in —— 点名的物体最终在筐里
      wrong_target : ĝ != 目标 —— 没朝正确物体去
      not_grasped  : ĝ == 目标,但目标全程没抬起超过 LIFT —— 朝对了没抓到
      not_placed   : 目标抬起过,但终局不在筐 —— 抓到了没放好

    互斥穷尽,按顺序先到先得,末尾 assert 求和。tau_z 不再参与分类:
    它原来只用来判 no_attempt,而真抓取与悬停的 z(t*) 分布几乎完全重叠
    (成功那批中位 .0667/p90 .0976,没抓到那批中位 .0616),任何能卡掉悬停的阈值
    都会把三分之一的真成功误判成「从没下压」。所以整棵树只剩 LIFT 一个阈值。
    「朝对了没抓到」有意不再细分「精度不够」和「夹爪没合上」——夹爪合了夹空
    和根本没合,在指间距上是连续的,拆开只会再引入一个说不清的阈值。

    ĝ = t* 时刻离末端最近的物体(当前帧位置)。SR_sel = P(ĝ == 目标) = 1 - wrong_target,
    差的只有少数「进筐了但 ĝ 判成别的物体」的边界条,单独报,不藏。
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
    """按场景聚类的 bootstrap:同场景 6 条是伪重复,必须整组抽。"""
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
    # ---- 第一遍:载入所有臂,汇总成功 rollout 的 z(t*) 定全局 τ_z ----
    data, gates, zok = {}, {}, []
    for i, r in enumerate(R):
        rs, g = load_arm(r)
        if not rs:
            print(f"[缺数据] {r['model']}/{r['arm']} -> {replay_dir(r)}")
            continue
        data[i] = rs
        gates[i] = g
        zok += [rr["z"] for rr in rs if rr["final_in"]]
    zok = np.asarray(zok)
    TAU = None          # 判定树已不用阈值,这里只把 z(t*) 分布打出来备查
    print(f"成功 rollout {len(zok)} 条的 z(t*): 中位 {np.median(zok):.4f} "
          f"p90 {np.percentile(zok,90):.4f} p99 {np.percentile(zok,99):.4f} "
          f"max {zok.max():.4f}   (判定树不再用 τ_z)\n")

    out = []
    for i, r in enumerate(R):
        if i not in data:
            continue
        out.append(summarize(r, data[i], TAU, gates[i], f"{r['model']}/{r['arm']}"))
        # π0.5 额外在同一 30 场景子集上重报一次,和其余模型同尺
        if r["model"] == "pi0.5":
            sub = sorted(os.listdir(R[3]["actdir"]))
            rs2, g2 = load_arm(r, scenes=set(sub))
            if rs2:
                out.append(summarize(r, rs2, TAU, g2, f"{r['model']}/{r['arm']} [30场景]"))

    dv = {(x["model"], x["arm"]): x["expH_3col"]
          for x in json.load(open(f"{E}/40_faktual_baseline/norot_dvar.json"))}
    print("%-26s %5s %5s %7s %17s %8s %8s %7s %9s" % (
        "臂", "条数", "场景", "SR_sel", "95%CI(聚类)", "SR_grsp", "SR_plce",
        "D_var", "忠实度"))
    print("-" * 104)
    for o in out:
        k = (o["model"], "frzact" if o["arm"] == "frzact" else o["arm"])
        d = dv.get((o["model"], o["arm"]))
        print("%-26s %5d %5d %7.3f  [%.3f, %.3f] %8.3f %8.3f %7s %9s%s" % (
            o["label"], o["n"], o["scenes"], o["SR_sel"], o["sel_lo"], o["sel_hi"],
            o["SR_grasp"], o["SR_place"],
            ("%.2f" % d) if d else "-",
            ("%d/%d" % (o["gate_ok"], o["gate_n"])) if o["gate_n"] else "无参照",
            ("  ★单调破 %d" % o["mono_viol"]) if o["mono_viol"] else ""))
    print("\n失败判定树(互斥穷尽,占该臂全部 rollout 的比例)")
    print("%-26s %8s %12s %11s %11s | %7s %7s | %s" % (
        "臂", "success", "没朝对物体去", "朝对没抓到", "抓到没放好",
        "timeout", "jitter", "错选落首格"))
    print("-" * 112)
    for o in out:
        c = o["cls"]
        hb = "%.3f (n=%d)" % (o["home_bias"], o["n_wrong"]) if o["home_bias"] is not None else "-"
        print("%-26s %8.3f %12.3f %11.3f %11.3f | %7.3f %7.3f | %s" % (
            o["label"], c["success"], c["wrong_target"],
            c["not_grasped"], c["not_placed"], o["timeout"], o["jitter"], hb))
    json.dump(dict(tau_z=TAU, arms=out), open(f"{D50}/sel_all.json", "w"),
              indent=1, ensure_ascii=False)
    print(f"\n写入 {D50}/sel_all.json")


if __name__ == "__main__":
    main()
