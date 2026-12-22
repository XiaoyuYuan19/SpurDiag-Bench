r"""Truncated path signature + signature kernel (pure numpy, Chen's identity).

A path X : [0, T] -> R^d is approximated by its piecewise-linear interpolation
on T sample points. Its truncated signature up to depth M is the list
    S(X) = (1, S^1, S^2, ..., S^M)
where S^k is a rank-k tensor in (R^d)^{\otimes k}. The signature kernel is
    k^sig(X, Y) = sum_{k=0}^M <S^k(X), S^k(Y)>_F .

For one linear segment with displacement dx, the segment signature is
S^k_seg = dx^{\otimes k} / k!. Signatures compose across segments via
Chen's identity: (S(X # Y))^k = sum_{i+j=k} S^i(X) \otimes S^j(Y).

Optional backend: `iisignature` (faster); set use_iisignature=True to try it.
"""

from __future__ import annotations

import math
from typing import List, Sequence

import numpy as np

LevelWeights = Sequence[float] | np.ndarray

try:  # optional fast backend
    import iisignature as _iis  # type: ignore
    _HAS_IIS = True
except ImportError:
    _HAS_IIS = False


TensorSig = List[np.ndarray]


def _segment_signature(dx: np.ndarray, depth: int) -> TensorSig:
    out: TensorSig = [np.array(1.0)]
    current = np.array(1.0)
    for k in range(1, depth + 1):
        current = np.tensordot(current, dx, axes=0)
        out.append(current / math.factorial(k))
    return out


def _chen_product(a: TensorSig, b: TensorSig, depth: int) -> TensorSig:
    out: TensorSig = [None] * (depth + 1)  # type: ignore[list-item]
    for k in range(depth + 1):
        acc = np.zeros_like(a[k]) if a[k].ndim else np.array(0.0)
        for i in range(k + 1):
            j = k - i
            acc = acc + np.tensordot(a[i], b[j], axes=0)
        out[k] = acc
    return out


def _flatten_sig(sig: TensorSig) -> np.ndarray:
    return np.concatenate([level.ravel() for level in sig])


def path_signature(
    path: np.ndarray,
    depth: int,
    *,
    basepoint: bool = True,
    time_aug: bool = False,
    use_iisignature: bool = False,
) -> np.ndarray:
    """Truncated signature of a path, returned as a flat 1-D vector.

    path: (T, d) array. Returns length sum_{k=0..depth} d_eff^k, where
    d_eff = d (+1 if time_aug).

    basepoint=True prepends (0,...,0) so signatures of translated paths match.
    time_aug=True appends a uniform time channel so signature becomes
    sensitive to re-parameterizations (recommended for action trajectories).
    """
    X = np.asarray(path, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"path must be (T, d); got shape {X.shape}")
    if time_aug:
        T = X.shape[0]
        t = np.linspace(0.0, 1.0, T, dtype=np.float64).reshape(-1, 1)
        X = np.concatenate([X, t], axis=1)
    if basepoint:
        X = np.concatenate([np.zeros((1, X.shape[1]), dtype=np.float64), X], axis=0)

    if use_iisignature and _HAS_IIS:
        sig = _iis.sig(X, depth)  # length = d_eff + d_eff^2 + ... + d_eff^depth
        # prepend the level-0 constant "1" to match our convention
        return np.concatenate([[1.0], sig.astype(np.float64)])

    d = X.shape[1]
    acc: TensorSig = [np.array(1.0)] + [np.zeros((d,) * k) for k in range(1, depth + 1)]
    for t in range(X.shape[0] - 1):
        dx = X[t + 1] - X[t]
        seg = _segment_signature(dx, depth)
        acc = _chen_product(acc, seg, depth)
    return _flatten_sig(acc)


def geometric_level_weights(depth: int, alpha: float) -> np.ndarray:
    """w_k = alpha^k for k = 0..depth. alpha=1 reproduces the unweighted kernel."""
    if depth < 0:
        raise ValueError(f"depth must be >= 0; got {depth}")
    return np.array([alpha ** k for k in range(depth + 1)], dtype=np.float64)


def _infer_sig_dim(sig_len: int, depth: int) -> int:
    """Solve sig_len = 1 + d + d^2 + ... + d^depth for d (small positive integer)."""
    for d in range(1, 4096):
        total = 0
        power = 1
        for _ in range(depth + 1):
            total += power
            power *= d
        if total == sig_len:
            return d
    raise ValueError(f"cannot infer feature dim from sig_len={sig_len}, depth={depth}")


def _expand_sqrt_weights(d: int, depth: int, weights: LevelWeights) -> np.ndarray:
    """Expand per-level weights into a flat sqrt-weight vector matching path_signature."""
    w = np.asarray(weights, dtype=np.float64)
    if w.shape != (depth + 1,):
        raise ValueError(
            f"level_weights must have length depth+1={depth + 1}; got {w.shape}"
        )
    if np.any(w < 0):
        raise ValueError("level_weights must be non-negative")
    sqrt_w = np.sqrt(w)
    blocks = [np.full(d ** k, sqrt_w[k], dtype=np.float64) for k in range(depth + 1)]
    return np.concatenate(blocks)


def apply_level_weights(
    sig: np.ndarray, depth: int, weights: LevelWeights
) -> np.ndarray:
    """Scale each signature level block by sqrt(w_k).

    The signature kernel ``<S(X), S(Y)>`` then equals
    ``Σ_k w_k <S^k(X), S^k(Y)>`` — i.e. per-level reweighted kernel.
    """
    if sig.ndim != 1:
        raise ValueError(f"sig must be 1-D; got shape {sig.shape}")
    d = _infer_sig_dim(sig.size, depth)
    sqrt_w = _expand_sqrt_weights(d, depth, weights)
    return sig * sqrt_w


def signature_kernel(
    path1: np.ndarray,
    path2: np.ndarray,
    depth: int,
    **kwargs,
) -> float:
    """Inner product of truncated signatures."""
    s1 = path_signature(path1, depth, **kwargs)
    s2 = path_signature(path2, depth, **kwargs)
    return float(np.dot(s1, s2))


def gram_matrix(
    paths: Sequence[np.ndarray],
    depth: int,
    *,
    normalize: bool = False,
    level_weights: LevelWeights | None = None,
    **kwargs,
) -> np.ndarray:
    """Pairwise signature-kernel Gram matrix for a set of paths.

    normalize=True divides each signature by its own norm, making K_ii = 1 and
    K_ij in [-1, 1] (cosine form). Recommended when averaging across paths of
    very different lengths.

    level_weights: optional length depth+1 sequence. Each level's block is
    scaled by sqrt(w_k) before the inner product, yielding the reweighted
    kernel Σ_k w_k <S^k(X), S^k(Y)>. Cosine normalisation (when enabled) is
    computed in this reweighted space. None = unweighted (all w_k = 1).
    """
    sigs = [path_signature(p, depth, **kwargs) for p in paths]
    S = np.stack(sigs, axis=0)
    if level_weights is not None:
        d = _infer_sig_dim(S.shape[1], depth)
        sqrt_w = _expand_sqrt_weights(d, depth, level_weights)
        S = S * sqrt_w[None, :]
    if normalize:
        norms = np.linalg.norm(S, axis=1, keepdims=True)
        norms = np.where(norms > 0, norms, 1.0)
        S = S / norms
    return S @ S.T
