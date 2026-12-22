"""Baseline under the original FAKTUAL paper protocol (arXiv 2603.11634, Sirigiri et al.).

Strictly the paper formulas, nothing of our own added:
    k^sig(x,y) = <phi(x), phi(y)>         truncated signature inner product
    K in R^{n x n},  K_ii = 1              cosine (diagonal normalised)
    H = -Tr( (K/n) ln (K/n) )              von Neumann entropy, in nats
Not in the paper, so not done by this script:
    - no division by log n (our earlier squashing to [0,1] was our own addition)
    - no alpha^k level weights (the paper relies on the natural factorial decay of the signature)
    - no path scale / arc-length normalisation (not in the paper)
In the paper, so done as is:
    - append a monotone time coordinate (Section V: "appending a monotone 'time' coordinate")
    - fixed set size (Definition 5 only compares at |D_m| = m) -> this script uses n=6 throughout
Also reports exp(H) = effective number of trajectories, and H/ln(6) for comparison with our old D_var.
Both basepoint settings are reported (not mentioned in the paper; the signature itself depends only on increments).
"""
import numpy as np, glob, os, re, json, pickle, collections, sys
sys.path.insert(0, os.environ["SPURDIAG_ROOT"] + "/experiments/31_dvar")
from analysis.io import trajectory_from_actions
from analysis.signature import path_signature

SB = os.environ["SPURDIAG_ROOT"]
DV = SB + "/experiments/24_univla/dvar_actions"
OUT = SB + "/experiments/40_faktual_baseline"
N_FIX = 6                      # fixed set size (paper Definition 5)
DEPTHS = (2, 3)
ARMS = [("v1 base", "base_action_files"), ("v1 frzact", "frzact30k_action_files"),
        ("v1 oracle", "oracle30k_action_files"), ("v2 frzact", "frzact_v2_action_files"),
        ("v2 oracle", "oracle_v2_action_files")]


def H_nats(paths, depth, basepoint):
    """Paper formula: K diagonal-normalised -> rho = K/n -> H = -Tr(rho ln rho), in nats."""
    S = np.stack([path_signature(p, depth, time_aug=True, basepoint=basepoint) for p in paths])
    nrm = np.linalg.norm(S, axis=1, keepdims=True)
    X = S / np.where(nrm > 0, nrm, 1.0)          # K_ii = 1
    K = 0.5 * (X @ X.T + (X @ X.T).T)
    n = K.shape[0]
    lam = np.linalg.eigvalsh(K / n)
    lam = lam[lam > 1e-12]
    iu = np.triu_indices(n, 1)
    return float(-(lam * np.log(lam)).sum()), float(K[iu].mean())


def segs(a):
    i = np.where(a[:, 6] > 0)[0]
    if not len(i):
        return {"full": a, "reach": a, "post": None}
    g = int(i[0])
    return {"full": a, "reach": a[:g + 1], "post": a[g:]}


def arm_groups(d):
    out = []
    for name in sorted(os.listdir(d)):
        td = os.path.join(d, name)
        if not os.path.isdir(td):
            continue
        eps = [np.asarray(e, np.float64) for f in sorted(glob.glob(td + "/*.npy"))
               for e in np.load(f, allow_pickle=True)
               if np.asarray(e).ndim == 2 and len(np.asarray(e)) >= 2]
        if len(eps) == N_FIX:
            out.append(eps)
    return out


def demo_groups(ver, n=30):
    recs = pickle.load(open(f"{SB}/experiments/31_dvar/cache_demos_{ver}.pkl", "rb"))
    if ver == "v2":
        by = collections.defaultdict(dict)
        for r in recs:
            m = re.match(r"ep_(\d{4}_[a-z_]+?)__([a-z_]+)__", r["file"])
            if m:
                by[m.group(1)].setdefault(m.group(2), r["actions"].astype(np.float64))
        ks = sorted(k for k, v in by.items() if len(v) == N_FIX)[:n]
        return [[by[k][t] for t in sorted(by[k])] for k in ks]
    rng = np.random.default_rng(0)          # v1 has only 1 target per scene -> use "6 distinct targets", one each
    by = collections.defaultdict(list)
    for r in recs:
        by[r["target"]].append(r["actions"].astype(np.float64))
    ts = sorted(by)
    for t in ts:
        rng.shuffle(by[t])
    return [[by[t][i] for t in ts] for i in range(min(n, min(len(v) for v in by.values())))]


SETS = [("demo v1", demo_groups("v1")), ]
for tag, d in ARMS[:3]:
    SETS.append((tag, arm_groups(f"{DV}/{d}")))
SETS.append(("demo v2", demo_groups("v2")))
for tag, d in ARMS[3:]:
    SETS.append((tag, arm_groups(f"{DV}/{d}")))

rows = []
for bp in (True, False):
    print("\n########## basepoint=%s ##########" % bp, flush=True)
    for depth in DEPTHS:
        print("\n=== truncation depth L=%d, n=%d fixed ===" % (depth, N_FIX), flush=True)
        print("%-11s %-6s %7s %7s %8s %8s %7s" % (
            "set", "seg", "H(nat)", "exp(H)", "H/ln6", "cosK", "groups"), flush=True)
        for tag, G in SETS:
            for w in ("full", "reach", "post"):
                hs, ks = [], []
                for g in G:
                    P = [segs(a)[w] for a in g]
                    P = [p for p in P if p is not None and len(p) >= 2]
                    if len(P) != N_FIX:
                        continue
                    h, k = H_nats([trajectory_from_actions(p) for p in P], depth, bp)
                    hs.append(h); ks.append(k)
                if not hs:
                    continue
                h, k = float(np.mean(hs)), float(np.mean(ks))
                print("%-11s %-6s %7.3f %7.2f %8.3f %8.3f %7d" % (
                    tag, w, h, np.exp(h), h / np.log(N_FIX), k, len(hs)), flush=True)
                rows.append(dict(basepoint=bp, depth=depth, set=tag, seg=w, H_nats=h,
                                 eff=float(np.exp(h)), H_over_log6=h / np.log(N_FIX),
                                 K_mean=k, n_groups=len(hs), n_fixed=N_FIX))
os.makedirs(OUT, exist_ok=True)
json.dump(rows, open(OUT + "/results.json", "w"), indent=1)
print("\nwrote", OUT + "/results.json", flush=True)
