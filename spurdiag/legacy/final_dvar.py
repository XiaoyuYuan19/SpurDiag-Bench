"""D_var of the seven models, recomputed after two corrections. Original FAKTUAL paper protocol (arXiv 2603.11634).

Protocol: K_ii=1 cosine -> rho=K/n -> H=-Tr(rho ln rho) in nats. No /log n, no alpha^k.
      n=6 fixed (6 targets of the same scene, all rollouts, not filtered by success). Truncation depth L=3, time coordinate appended.

Two corrections:
  1) The path uses only the 6 motion columns; the gripper column is excluded. Measured: the gripper column accounts for 80~91% of the path magnitude (see gripdom.log),
     and it is a binary command whose cumsum has no physical meaning; the difference between base opening/closing repeatedly (3.7~42 times vs 1.4~7.5 fine-tuned)
     would be counted as "trajectory diversity".
  2) The path is shifted by its own start point. X-VLA outputs absolute poses; the "origin -> start" hop added by basepoint has norm 3.1
     while the real motion range is only 0.32, so the shared prefix dominates the signature and all cosines are 0.995. No effect on delta models.

Delta-action models: path = cumsum(action[:, :6]); absolute-pose model (X-VLA): path = action[:, :6].
Both are then shifted by the start point.
"""
import numpy as np, glob, os, json, pickle, collections, sys
sys.path.insert(0, os.environ["SPURDIAG_ROOT"] + "/experiments/31_dvar")
from analysis.signature import path_signature

E = os.environ["SPURDIAG_ROOT"] + "/experiments"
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
    return p - p[0]                      # subtract start point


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
    print("D_var final version: original FAKTUAL paper protocol + gripper column removed + path shifted by start point")
    print("n=6 fixed (6 targets of the same scene, all rollouts), L=3, no alpha, no /log n\n")
    print("%-11s %-7s | %8s %8s %8s | %6s %s" % (
        "model", "arm", "H(nat)", "exp(H)", "cosK", "scenes", "note"))
    print("-" * 82)
    rows = []


    def do(tag, arm, G, isd, note=""):
        if not G:
            print("%-11s %-7s | no data" % (tag, arm)); return
        v = [H_exp([make_path(a, isd) for a in g]) for g in G]
        h, e, k = (np.mean([x[i] for x in v]) for i in range(3))
        print("%-11s %-7s | %8.3f %8.2f %8.3f | %6d %s" % (tag, arm, h, e, k, len(G), note), flush=True)
        rows.append(dict(model=tag, arm=arm, H_nats=float(h), expH=float(e), K_mean=float(k),
                         n_groups=len(G), is_delta=bool(isd)))


    do("demo v1", "gt", demo_v1(), True, "6 distinct targets, one each")
    print("-" * 82)
    for name, isd, arms in M:
        for arm, d in arms:
            do(name, arm, groups(d), bool(isd), "abs pose" if not isd else "")
        print("-" * 82)
    json.dump(rows, open(f"{E}/40_faktual_baseline/final_dvar.json", "w"), indent=1)
    print("\nwrote final_dvar.json")
