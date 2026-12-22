"""D_var: variation of the executed trajectories across the six instructions of one layout
(Appendix F of the paper), following the FAKTUAL protocol.

For one layout the six executed action streams are turned into paths (cumulative sum of the
six motion channels for delta-action models; the raw channels for absolute-pose models;
the gripper channel is excluded), each shifted to start at the origin. Their truncated
path signatures (depth 3, time channel appended) are normalized, the cosine Gram matrix
K is formed, and D_var = -Tr(rho log rho) with rho = K / n is the von Neumann entropy in
nats. The reported D_var of a checkpoint is the mean over layouts.

D_var depends on the action representation and scale, so it compares checkpoints of the
same model only.

Input: the `actions/<layout>.npy` files written by `spurdiag.runner --record-actions`
(a ragged object array of six (T_i, 7) episodes per layout).
"""
import glob
import os

import numpy as np

from .signature import path_signature

DEPTH = 3
N_PER_LAYOUT = 6


def layout_dvar(episodes, is_delta=True):
    """episodes: six (T_i, 7) arrays. Returns (H, exp(H), mean off-diagonal cosine)."""
    paths = []
    for a in episodes:
        x = np.asarray(a, np.float64)[:, :6]
        p = np.cumsum(x, 0) if is_delta else x
        paths.append(p - p[0])
    S = np.stack([path_signature(p, DEPTH, time_aug=True, basepoint=True) for p in paths])
    nr = np.linalg.norm(S, axis=1, keepdims=True)
    X = S / np.where(nr > 0, nr, 1.0)
    K = X @ X.T
    K = 0.5 * (K + K.T)
    n = K.shape[0]
    lam = np.linalg.eigvalsh(K / n)
    lam = lam[lam > 1e-12]
    H = float(-(lam * np.log(lam)).sum())
    iu = np.triu_indices(n, 1)
    return H, float(np.exp(H)), float(K[iu].mean())


def load_layouts(actions_dir):
    out = {}
    for f in sorted(glob.glob(os.path.join(actions_dir, "*.npy"))):
        eps = [np.asarray(e, np.float64) for e in np.load(f, allow_pickle=True)
               if np.asarray(e).ndim == 2 and len(np.asarray(e)) >= 2]
        if len(eps) == N_PER_LAYOUT:
            out[os.path.basename(f)[:-4]] = eps
    return out


def summarize(actions_dir, is_delta=True):
    per = {name: layout_dvar(eps, is_delta)[0] for name, eps in load_layouts(actions_dir).items()}
    vals = np.array(list(per.values()))
    return {"layouts": len(per), "D_var": float(vals.mean()) if len(vals) else None,
            "D_var_sem": float(vals.std(ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else None,
            "per_layout": per}
