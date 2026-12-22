"""exp51 #6/#7: 17 臂 180x6 同源出数。SR / D_var(正文口径 xyz 三列) / 失败四类,全部来自 out/<tag>/。
失败判定逐字复用 50_sel_all_models/agg_all.py(load_arm/classify/summarize),只把数据目录换成录制时记的位置。
D_var 逐字复用 40_faktual_baseline/final_dvar.py 的 groups/H_exp + norot_dvar.py 的 path3。
π0.5 三臂原本就是 180x6,照旧读 exp49 的数据,一并列出。
输出: agg51.json + 屏幕表(含与旧值对比)。"""
import glob, json, math, os, sys
import numpy as np
D = os.path.dirname(os.path.abspath(__file__)); E = os.path.dirname(D)
sys.path.insert(0, f"{E}/50_sel_all_models"); sys.path.insert(0, f"{E}/40_faktual_baseline"); sys.path.insert(0, D)
import agg_all as A
from final_dvar import groups, H_exp
from arms17 import ARMS
RUN = os.environ.get("RUNROOT", f"{D}/out")
PB6 = A.PB6

def path3(a, isd):
    x = np.asarray(a, np.float64)[:, :3]
    p = np.cumsum(x, 0) if isd else x
    return p - p[0]

def dvar(actdir, isd):
    G = groups(actdir)
    return (float(np.mean([H_exp([path3(a, isd) for a in g])[1] for g in G])) if G else float("nan")), len(G)

def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"),) * 2
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d

def mcnemar(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)

# 旧值(表 3 与失败图),只用于对比
OLD_SR = {"OpenVLA": (11.1, None, 58.0), "UniVLA": (12.2, 57.9, 83.7), "X-VLA": (14.1, 24.9, 25.6),
          "pi0": (15.6, 87.1, 89.1), "MemoryVLA": (14.0, 66.0, 59.2), "VLA-JEPA": (16.2, 48.1, 70.1)}
OLD_DV = {(x["model"], x["arm"]): x["expH_3col"] for x in json.load(open(f"{E}/40_faktual_baseline/norot_dvar.json"))}
OLD_DV[("VLA-JEPA", "base")] = 2.52   # 表 3 用的是 gflip 版
AI = {"base": 0, "frzact": 1, "oracle": 2}

res, succ = [], {}
for tag, (model, arm, env) in ARMS.items():
    O = f"{RUN}/{tag}"; isd = model != "X-VLA"
    # --- 覆盖 ---
    js = {}
    for f in glob.glob(f"{O}/r/*.json"):
        for x in json.load(open(f)):
            if x.get("init", 0) == 0: js[(x["scene"], x["target"])] = bool(x["final_in"])
    npz = sorted(glob.glob(f"{O}/pos/*.npz")); nact_dirs = len(glob.glob(f"{O}/r_action_files/*/*.npy"))
    # --- 失败分解(复用 agg_all) ---
    r = dict(model=model, arm=arm, refdir=(None if model == "X-VLA" else f"{O}/r"),
             maxsteps=800 if model == "X-VLA" else 400, succ_from_len=False)
    A.replay_dir = lambda rr, _p=f"{O}/pos": _p
    rs, gate = A.load_arm(r)
    if not rs:
        print("[缺数据]", tag); continue
    s = A.summarize(r, rs, None, gate, f"{model}/{arm}")
    for x in ("eef", "grip", "objs"): pass
    succ[tag] = {(x["scene"], x["target"]): x["final_in"] for x in rs}
    k = sum(x["final_in"] for x in rs); n = len(rs)
    dv, ng = dvar(f"{O}/r_action_files", isd)
    lo, hi = wilson(k, n)
    s.update(tag=tag, SR=k / n, SR_k=k, SR_lo=lo, SR_hi=hi, Dvar=dv, Dvar_groups=ng,
             n_json=len(js), n_npz=len(npz), n_actfiles=nact_dirs,
             old_SR=OLD_SR[model][AI[arm]], old_Dvar=OLD_DV.get((model, arm)))
    res.append(s)

# McNemar 相邻臂(base->frozen->unfrozen,OpenVLA base->unfrozen)
by = {}
for s in res: by.setdefault(s["model"], {})[s["arm"]] = s
for m, d in by.items():
    order = [a for a in ("base", "frzact", "oracle") if a in d]
    for a0, a1 in zip(order, order[1:]):
        S0, S1 = succ[d[a0]["tag"]], succ[d[a1]["tag"]]
        keys = set(S0) & set(S1)
        b = sum(S1[x] and not S0[x] for x in keys); c = sum(S0[x] and not S1[x] for x in keys)
        d[a1]["mcnemar_vs_prev"] = dict(prev=a0, gain=b, loss=c, n=len(keys), p=mcnemar(b, c))

print("%-18s %5s %4s %4s %4s | %6s %15s %6s | %6s %6s %5s | %6s %6s %6s %6s | %s" % (
    "臂", "n", "json", "npz", "act", "SR%", "95%CI", "旧SR", "Dvar", "旧Dvar", "组", "succ", "wrong", "nogr", "nopl", "门(json=npz)"))
for s in res:
    c = s["cls"]
    print("%-18s %5d %4d %4d %4d | %6.1f  [%5.1f,%5.1f] %6s | %6.2f %6s %5d | %6.3f %6.3f %6.3f %6.3f | %d/%d" % (
        s["tag"], s["n"], s["n_json"] // 6 if s["n_json"] else 0, s["n_npz"], s["n_actfiles"],
        100 * s["SR"], 100 * s["SR_lo"], 100 * s["SR_hi"], s["old_SR"],
        s["Dvar"], "%.2f" % s["old_Dvar"] if s["old_Dvar"] else "-", s["Dvar_groups"],
        c["success"], c["wrong_target"], c["not_grasped"], c["not_placed"], s["gate_ok"], s["gate_n"]))
for s in res:
    if "mcnemar_vs_prev" in s:
        m = s["mcnemar_vs_prev"]; print(f"  McNemar {s['tag']} vs {m['prev']}: +{m['gain']} -{m['loss']} (n={m['n']}) p={m['p']:.3g}")
json.dump(res, open(f"{D}/agg51.json", "w"), indent=1, ensure_ascii=False, default=float)
print("写入", f"{D}/agg51.json")
