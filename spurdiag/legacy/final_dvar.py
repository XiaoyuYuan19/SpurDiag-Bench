"""七个模型的 D_var，两处修正后重算。FAKTUAL 原论文口径 (arXiv 2603.11634)。

口径：K_ii=1 余弦 -> rho=K/n -> H=-Tr(rho ln rho) 纳特。无 /log n、无 alpha^k。
      n=6 固定（同场景 6 个目标，全部 rollout 不按成功筛）。截断深度 L=3，附加时间坐标。

两处修正：
  1) 路径只用运动 6 列，排除夹爪列。实测夹爪列占路径幅度 80~91%（见 gripdom.log），
     且它是二值指令、cumsum 无物理意义；base 反复开合（3.7~42 次 vs 微调 1.4~7.5）
     的差异会被当成"轨迹多样性"。
  2) 路径减去自身起点。X-VLA 输出绝对位姿，basepoint 接的"原点->起点"一跳模长 3.1，
     而真实运动幅度仅 0.32，公共前缀主导签名致余弦全 0.995。对增量模型无影响。

增量动作模型：路径 = cumsum(动作[:, :6])；绝对位姿模型(X-VLA)：路径 = 动作[:, :6]。
两者都再减起点。
"""
import numpy as np, glob, os, json, pickle, collections, sys
sys.path.insert(0, "/scratch/project_2019711/xyuan/SpurDiag-Bench/experiments/31_dvar")
from analysis.signature import path_signature

E = "/scratch/project_2019711/xyuan/SpurDiag-Bench/experiments"
DEPTH, NFIX = 3, 6
M = [
 ("pi0.5", 1, [("base",   f"{E}/23_train/eval/dvar_actions/base_action_files"),
               ("frzact", f"{E}/23_train/eval/dvar_actions/frzact5999_action_files"),
               ("lora",   f"{E}/23_train/eval/dvar_actions/lora5999_action_files")]),
 ("VLA-JEPA", 1, [("base",   f"{E}/31_dvar/base_action_files"),
                  ("frzact", f"{E}/31_dvar/frzact22k_action_files"),
                  ("oracle", f"{E}/31_dvar/oracle22k_action_files")]),
 ("UniVLA", 1, [("base",   f"{E}/24_univla/dvar_actions/base_action_files"),
                ("frzact", f"{E}/24_univla/dvar_actions/frzact30k_action_files"),
                ("oracle", f"{E}/24_univla/dvar_actions/oracle30k_action_files")]),
 ("MemoryVLA", 1, [("base",   f"{E}/34_memvla_official_basket/dvar_actions/base_action_files"),
                   ("frzact", f"{E}/34_memvla_official_basket/dvar_actions/frzact_action_files"),
                   ("oracle", f"{E}/34_memvla_official_basket/dvar_actions/oracle_action_files")]),
 ("OpenVLA", 1, [("base",   f"{E}/35_openvla_official_basket/dvar_actions/base_action_files"),
                 ("oracle", f"{E}/35_openvla_official_basket/dvar_actions/oracle_action_files")]),
 ("X-VLA", 0, [("base",   f"{E}/36_xvla_official_basket/dvar_actions/base_action_files"),
               ("frzact", f"{E}/36_xvla_official_basket/dvar_actions/frzact20k_action_files"),
               ("oracle", f"{E}/36_xvla_official_basket/dvar_actions/oracle20k_action_files")]),
 ("pi0", 1, [("base",   f"{E}/37_pi0_official_basket/dvar_actions/base_action_files"),
             ("frzact", f"{E}/37_pi0_official_basket/dvar_actions/frzact_action_files"),
             ("oracle", f"{E}/37_pi0_official_basket/dvar_actions/oracle_action_files")]),
]


def H_exp(paths):
    S = np.stack([path_signature(p, DEPTH, time_aug=True, basepoint=True) for p in paths])
    nr = np.linalg.norm(S, axis=1, keepdims=True)
    X = S / np.where(nr > 0, nr, 1.0)
    K = 0.5 * (X @ X.T + (X @ X.T).T)
    n = K.shape[0]
    lam = np.linalg.eigvalsh(K / n); lam = lam[lam > 1e-12]
    iu = np.triu_indices(n, 1)
    H = float(-(lam * np.log(lam)).sum())
    return H, float(np.exp(H)), float(K[iu].mean())


def make_path(a, is_delta):
    x = a[:, :6]
    p = np.cumsum(x, 0) if is_delta else x
    return p - p[0]                      # 减起点


def groups(d):
    out = []
    if not os.path.isdir(d):
        return out
    for sc in sorted(os.listdir(d)):
        td = os.path.join(d, sc)
        if not os.path.isdir(td):
            continue
        eps = [np.asarray(e, np.float64) for f in sorted(glob.glob(td + "/*.npy"))
               for e in np.load(f, allow_pickle=True)
               if np.asarray(e).ndim == 2 and len(np.asarray(e)) >= 2]
        if len(eps) == NFIX:
            out.append(eps)
    return out


def demo_v1(n=30):
    recs = pickle.load(open(f"{E}/31_dvar/cache_demos_v1.pkl", "rb"))
    rng = np.random.default_rng(0)
    by = collections.defaultdict(list)
    for r in recs:
        by[r["target"]].append(r["actions"].astype(np.float64))
    ts = sorted(by)
    for t in ts:
        rng.shuffle(by[t])
    return [[by[t][i] for t in ts] for i in range(min(n, min(len(v) for v in by.values())))]


if __name__ == "__main__":
    print("D_var 最终版：FAKTUAL 原论文口径 + 去夹爪列 + 路径减起点")
    print("n=6 固定（同场景 6 目标，全部 rollout），L=3，无 alpha，无 /log n\n")
    print("%-11s %-7s | %8s %8s %8s | %6s %s" % (
        "模型", "臂", "H(nat)", "exp(H)", "余弦K", "场景数", "备注"))
    print("-" * 82)
    rows = []


    def do(tag, arm, G, isd, note=""):
        if not G:
            print("%-11s %-7s | 无数据" % (tag, arm)); return
        v = [H_exp([make_path(a, isd) for a in g]) for g in G]
        h, e, k = (np.mean([x[i] for x in v]) for i in range(3))
        print("%-11s %-7s | %8.3f %8.2f %8.3f | %6d %s" % (tag, arm, h, e, k, len(G), note), flush=True)
        rows.append(dict(model=tag, arm=arm, H_nats=float(h), expH=float(e), K_mean=float(k),
                         n_groups=len(G), is_delta=bool(isd)))


    do("demo v1", "真值", demo_v1(), True, "6 个不同目标各一条")
    print("-" * 82)
    for name, isd, arms in M:
        for arm, d in arms:
            do(name, arm, groups(d), bool(isd), "绝对位姿" if not isd else "")
        print("-" * 82)
    json.dump(rows, open(f"{E}/40_faktual_baseline/final_dvar.json", "w"), indent=1)
    print("\n写入 final_dvar.json")
