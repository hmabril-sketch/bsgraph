"""Boundary-scale model.

``BS_s = (M M^T)^(s-1) M`` over F2, where ``M`` is the vertex--edge incidence
matrix. Over the integers ``M M^T = D + A`` (signless Laplacian), so
``BS_{s+1} = Qbar BS_s`` with ``Qbar = (D + A) mod 2`` (Lemma 1 of the paper).

Per scale we compute 26 descriptors (``DESCRIPTOR_NAMES``):

* ``rank``      F2-rank of BS_s (beta_0 = n - rank, beta_1 = m - rank)
* ``r_*``       statistics of vertex degrees r_s(v) (row sums)
* ``c_*``       statistics of hyperedge sizes c_s(e) (column sums)
* ``F_*``       statistics of hyperedge strengths F_s(e) = sum_v BS_s(v,e) r_s(v)
* ``Phi_*``     statistics of vertex strengths (mean of F_s over hyperedges containing v)
* ``nuclear``   nuclear norm over R (sum of singular values)

Statistics are mean, std, max, q25, q50, q75. The Frobenius norm is not used:
for a 0/1 matrix its square equals the sum of vertex degrees.
"""
from __future__ import annotations

import hashlib

import numpy as np
import scipy.sparse as sp

from .data import Graph

STATS = ("mean", "std", "max", "q25", "q50", "q75")
DESCRIPTOR_NAMES = (["rank"]
                    + [f"r_{s}" for s in STATS] + [f"c_{s}" for s in STATS]
                    + [f"F_{s}" for s in STATS] + [f"Phi_{s}" for s in STATS]
                    + ["nuclear"])
DESCRIPTOR_GROUPS = (["rank"] + ["deg"] * 12 + ["strength"] * 12 + ["spec"])
N_DESC = len(DESCRIPTOR_NAMES)


# ----------------------------------------------------------------------------- matrices
def incidence(g: Graph) -> np.ndarray:
    """Dense 0/1 incidence matrix, shape (n, m), uint8."""
    M = np.zeros((g.n, g.m), dtype=np.uint8)
    if g.m:
        cols = np.arange(g.m)
        M[g.edges[:, 0], cols] = 1
        M[g.edges[:, 1], cols] = 1
    assert M.shape == (g.n, g.m)
    return M


def adjacency(g: Graph) -> sp.csr_matrix:
    if g.m == 0:
        return sp.csr_matrix((g.n, g.n), dtype=np.int32)
    r = np.concatenate([g.edges[:, 0], g.edges[:, 1]])
    c = np.concatenate([g.edges[:, 1], g.edges[:, 0]])
    return sp.csr_matrix((np.ones(r.size, dtype=np.int32), (r, c)), shape=(g.n, g.n))


def signless_mod2(g: Graph) -> sp.csr_matrix:
    """Qbar = (D + A) mod 2 as a sparse 0/1 int32 matrix."""
    A = adjacency(g)
    d = np.asarray(A.sum(axis=1)).ravel() % 2
    return (A + sp.diags(d.astype(np.int32), dtype=np.int32)).tocsr()


def signless(g: Graph) -> sp.csr_matrix:
    A = adjacency(g).astype(np.float64)
    d = np.asarray(A.sum(axis=1)).ravel()
    return (A + sp.diags(d, dtype=np.float64)).tocsr()


def rank_f2(B: np.ndarray) -> int:
    """Rank over F2 of a 0/1 matrix by Gaussian elimination on bit-packed rows."""
    B = np.asarray(B, dtype=np.uint8) & 1
    if B.size == 0:
        return 0
    if B.shape[0] > B.shape[1]:
        B = B.T
    n, m = B.shape
    packed = np.packbits(B, axis=1, bitorder="little")
    pad = (-packed.shape[1]) % 8
    if pad:
        packed = np.concatenate([packed, np.zeros((n, pad), dtype=np.uint8)], axis=1)
    rows = np.ascontiguousarray(packed).view(np.uint64).copy()
    rank = 0
    for col in range(m):
        if rank == n:
            break
        w, b = divmod(col, 64)
        bit = np.uint64(1) << np.uint64(b)
        cand = np.flatnonzero(rows[rank:, w] & bit)
        if cand.size == 0:
            continue
        p = rank + int(cand[0])
        if p != rank:
            rows[[rank, p]] = rows[[p, rank]]
        below = rank + 1 + np.flatnonzero(rows[rank + 1:, w] & bit)
        if below.size:
            rows[below] ^= rows[rank]
        rank += 1
    return rank


def _hash(B: np.ndarray) -> bytes:
    return hashlib.blake2b(np.packbits(B, axis=None).tobytes() + str(B.shape).encode(), digest_size=16).digest()


# ----------------------------------------------------------------------------- descriptors
def _stats(x: np.ndarray) -> list[float]:
    if x.size == 0:
        return [0.0] * len(STATS)
    x = x.astype(np.float64)
    q25, q50, q75 = np.quantile(x, [0.25, 0.5, 0.75])
    return [float(x.mean()), float(x.std()), float(x.max()), float(q25), float(q50), float(q75)]


def _singular_values(B: np.ndarray, max_dim: int) -> np.ndarray | None:
    n, m = B.shape
    if min(n, m) == 0:
        return np.zeros(0)
    if min(n, m) > max_dim:
        return None
    X = B.astype(np.float64)
    G = X @ X.T if n <= m else X.T @ X
    ev = np.linalg.eigvalsh(G)
    return np.sqrt(np.clip(ev, 0.0, None))


def describe(B: np.ndarray, binary: bool = True, spectral_max_dim: int = 2500, rank: bool = True) -> np.ndarray:
    """26 descriptors of one scale (see module docstring); ``rank=False`` leaves the F2-rank out (NaN)."""
    n, m = B.shape
    X = B.astype(np.float64)
    r = X.sum(axis=1)                       # vertex degrees
    c = X.sum(axis=0)                       # hyperedge sizes
    F = r @ X                               # hyperedge strengths
    num = X @ F
    Phi = np.divide(num, r, out=np.zeros_like(num), where=r > 0)   # vertex strengths
    sv = _singular_values(B, spectral_max_dim)
    if binary:
        rank = float(rank_f2(B)) if rank else np.nan
    elif sv is None:
        rank = np.nan
    else:
        tol = (sv.max() if sv.size else 0.0) * max(n, m) * np.finfo(float).eps
        rank = float((sv > tol).sum())
    nuclear = np.nan if sv is None else float(sv.sum())
    return np.array([rank] + _stats(r) + _stats(c) + _stats(F) + _stats(Phi) + [nuclear], dtype=np.float64)


# ----------------------------------------------------------------------------- sequences
def bs_sequence(g: Graph, r_max: int) -> list[np.ndarray]:
    """First ``r_max`` matrices BS_1..BS_r_max (no periodicity shortcut; for tests and small graphs)."""
    Q = signless_mod2(g)
    B = incidence(g)
    out = [B]
    for _ in range(1, r_max):
        B = (np.asarray(Q @ B.astype(np.int32)) % 2).astype(np.uint8)
        out.append(B)
    return out


def bs_descriptors(g: Graph, r_max: int = 8, s_cap: int = 64, spectral_max_dim: int = 2500,
                   rank: bool = True) -> tuple[np.ndarray, dict]:
    """Descriptors for scales 1..r_max plus periodicity metadata.

    The sequence is iterated until a matrix repeats (detected by hashing) or
    ``s_cap`` scales have been computed. Scales beyond the first repetition are
    filled from the cycle, so every graph yields an ``(r_max, 26)`` array.

    Returns (desc, meta) with meta = {"s0": first scale of the cycle or None,
    "period": p or None, "zero": True if the cycle is the zero matrix}.
    """
    Q = signless_mod2(g)
    B = incidence(g)
    seen: dict[bytes, int] = {}
    descs: list[np.ndarray] = []
    s0 = period = None
    s = 1
    while True:
        h = _hash(B)
        if h in seen:
            s0 = seen[h]
            period = s - s0
            break
        seen[h] = s
        if s <= r_max:
            descs.append(describe(B, binary=True, spectral_max_dim=spectral_max_dim, rank=rank))
        if s >= max(s_cap, r_max):
            break
        B = (np.asarray(Q @ B.astype(np.int32)) % 2).astype(np.uint8)
        s += 1
    zero = bool(s0 is not None and not B.any())
    while len(descs) < r_max:
        t = len(descs) + 1
        idx = s0 + ((t - s0) % period)
        descs.append(descs[idx - 1])
    return np.vstack(descs[:r_max]), {"s0": s0, "period": period, "zero": zero}


def bs_real_descriptors(g: Graph, r_max: int = 8, spectral_max_dim: int = 2500) -> np.ndarray:
    """Ablation: the same diffusion over R, ``Q^(s-1) M`` normalised by 2*max_degree at each step."""
    Q = signless(g)
    B = incidence(g).astype(np.float64)
    deg = g.degrees()
    scale = float(2 * deg.max()) if g.m else 1.0
    out = []
    for _ in range(r_max):
        out.append(describe(B, binary=False, spectral_max_dim=spectral_max_dim))
        B = np.asarray(Q @ B) / scale
    return np.vstack(out)
