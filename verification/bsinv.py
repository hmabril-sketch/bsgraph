"""Independent implementation of the boundary-scale (BS) invariants and of exact
Weisfeiler-Leman tests, written from the definitions in the manuscript only.

BS_s = (M M^T)^{s-1} M over F_2, M the n x m vertex-edge incidence matrix.
Descriptors per scale (Section 4.1 / Table 1 of the manuscript):
  * rank over F_2
  * multisets of vertex degrees d_s, hyperedge sizes c_s,
    hyperedge strengths F_s(e) = sum_v B(v,e) d_s(v),
    vertex strengths Phi_s(v) = mean of F_s over hyperedges containing v (0 if none)
  * spectrum of B B^T over Z (equivalently the singular values of B)

Exactness: ranks, degree/strength multisets and 2-FWL / 3-FWL are exact.
Spectra are decided by exact power sums tr((B B^T)^k) modulo primes p > n:
a difference modulo any prime proves the integer traces, hence the spectra,
differ; equality of tr(G^k) mod p for all k <= n is equivalent to equality of
the characteristic polynomials mod p (Newton identities, p > n).  For a
rigorous proof of equal spectra we use enough primes that their product
exceeds twice a Gershgorin bound on |tr(G^k)|, k <= n.
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

# --------------------------------------------------------------------------
# graph6
# --------------------------------------------------------------------------

def parse_graph6(s: bytes | str):
    """Return (n, sorted edge list) for a graph6 string (no header)."""
    if isinstance(s, bytes):
        s = s.decode("ascii")
    s = s.strip()
    if s.startswith(">>graph6<<"):
        s = s[10:]
    vals = [ord(ch) - 63 for ch in s]
    if any(v < 0 or v > 63 for v in vals[1:]) or vals[0] < 0:
        raise ValueError("not a graph6 string")
    if vals[0] < 63:
        n, pos = vals[0], 1
    elif vals[1] < 63:
        n, pos = (vals[1] << 12) | (vals[2] << 6) | vals[3], 4
    else:
        n = 0
        for v in vals[2:8]:
            n = (n << 6) | v
        pos = 8
    bits = []
    for v in vals[pos:]:
        for sh in range(5, -1, -1):
            bits.append((v >> sh) & 1)
    edges, k = [], 0
    for j in range(1, n):
        for i in range(j):
            if bits[k]:
                edges.append((i, j))
            k += 1
    return n, edges


def adjacency(n, edges):
    A = np.zeros((n, n), dtype=np.int64)
    for a, b in edges:
        A[a, b] = A[b, a] = 1
    return A


def incidence(n, edges):
    M = np.zeros((n, len(edges)), dtype=np.int64)
    for j, (a, b) in enumerate(edges):
        M[a, j] = 1
        M[b, j] = 1
    return M


# --------------------------------------------------------------------------
# boundary-scale sequence and descriptors
# --------------------------------------------------------------------------

def bs_sequence(n, edges, smax):
    """[BS_1, ..., BS_smax] as int64 0/1 matrices, computed over F_2."""
    M = incidence(n, edges)
    Q = (M @ M.T) % 2                     # (D + A) mod 2
    Qf = Q.astype(np.float64)
    out, B = [], M % 2
    for _ in range(smax):
        out.append(B.copy())
        B = (np.rint(Qf @ B.astype(np.float64)).astype(np.int64)) % 2  # exact: entries <= n
    return out


def rank_f2(B):
    """Exact rank over F_2 (rows as Python-int bit masks)."""
    pivots = {}
    r = 0
    for row in B:
        x = int("".join("1" if v & 1 else "0" for v in row) or "0", 2)
        while x:
            p = x.bit_length() - 1
            if p in pivots:
                x ^= pivots[p]
            else:
                pivots[p] = x
                r += 1
                break
    return r


def degree_strength(B):
    """Sorted multisets (exact) of d_s, c_s, F_s, Phi_s."""
    d = B.sum(axis=1)
    c = B.sum(axis=0)
    F = B.T @ d
    num = B @ F
    phi = [Fraction(int(num[v]), int(d[v])) if d[v] else Fraction(0) for v in range(B.shape[0])]
    return (tuple(sorted(d.tolist())), tuple(sorted(c.tolist())),
            tuple(sorted(F.tolist())), tuple(sorted(phi)))


def gram(B):
    return B @ B.T                        # exact int64 (entries <= m)


def eig_sorted(G):
    return np.sort(np.linalg.eigvalsh(G.astype(np.float64)))


def float_spectra_differ(G1, G2, rtol=1e-6):
    e1, e2 = eig_sorted(G1), eig_sorted(G2)
    if e1.shape != e2.shape:
        return True
    scale = max(1.0, float(np.max(np.abs(e1))), float(np.max(np.abs(e2))))
    return bool(np.max(np.abs(e1 - e2)) > rtol * scale)


# --------------------------------------------------------------------------
# exact modular power sums
# --------------------------------------------------------------------------

def is_prime(p):
    if p < 2:
        return False
    for q in range(2, int(math.isqrt(p)) + 1):
        if p % q == 0:
            return False
    return True


def primes_below(limit, count):
    out, p = [], limit - 1
    while len(out) < count:
        if is_prime(p):
            out.append(p)
        p -= 1
    return out


# primes < 2^20: products of two residues summed over n <= 8192 terms stay < 2^53,
# so float64 BLAS matrix products are exact.
PRIMES = primes_below(1 << 20, 200)
assert all(p < (1 << 20) for p in PRIMES)


def power_sums_mod(G, p, kmax):
    """[tr(G^k) mod p for k = 1..kmax], exact (float64 products of residues < 2^20)."""
    n = G.shape[0]
    assert n * (p - 1) ** 2 < 2 ** 53
    Gp = (G % p).astype(np.float64)
    P = Gp.copy()
    out = []
    for k in range(1, kmax + 1):
        out.append(int(np.trace(P)) % p)
        if k < kmax:
            P = np.fmod(P @ Gp, p)
    return out


def compare_power_sums(G1, G2, p, kmax):
    """First k <= kmax with tr(G1^k) != tr(G2^k) mod p, as (k, t1, t2); None if all equal."""
    n = G1.shape[0]
    assert n * (p - 1) ** 2 < 2 ** 53
    A, B = (G1 % p).astype(np.float64), (G2 % p).astype(np.float64)
    PA, PB = A.copy(), B.copy()
    for k in range(1, kmax + 1):
        ta, tb = int(np.trace(PA)) % p, int(np.trace(PB)) % p
        if ta != tb:
            return (k, ta, tb)
        if k < kmax:
            PA, PB = np.fmod(PA @ A, p), np.fmod(PB @ B, p)
    return None


def first_trace_difference(G1, G2, primes, kmax):
    """Smallest k <= kmax with tr(G1^k) != tr(G2^k) mod some prime, and the witness."""
    best = None
    for p in primes:
        t1 = power_sums_mod(G1, p, kmax)
        t2 = power_sums_mod(G2, p, kmax)
        for k, (a, b) in enumerate(zip(t1, t2), start=1):
            if a != b:
                if best is None or k < best[0]:
                    best = (k, p, a, b)
                break
    return best


def trace_bound_bits(G):
    """log2 of 2 * max_{k<=n} |tr(G^k)| <= 2 n R^n, R = max absolute row sum (Gershgorin)."""
    n = G.shape[0]
    R = max(1, int(np.max(np.abs(G).sum(axis=1))))
    return 1 + math.log2(n) + n * math.log2(R)


def certify_equal_spectra(G1, G2):
    """Rigorous proof that G1, G2 (symmetric integer) have the same spectrum:
    tr(G1^k) = tr(G2^k) mod enough primes for all k <= n, so the integer power
    sums agree (CRT + bound) and Newton's identities give equal char. polynomials.
    Returns (True, number_of_primes) or (False, witness)."""
    n = G1.shape[0]
    need = max(trace_bound_bits(G1), trace_bound_bits(G2))
    bits, used = 0.0, 0
    for p in PRIMES:
        t1 = power_sums_mod(G1, p, n)
        t2 = power_sums_mod(G2, p, n)
        if t1 != t2:
            k = next(i for i, (a, b) in enumerate(zip(t1, t2), 1) if a != b)
            return False, (k, p)
        bits += math.log2(p)
        used += 1
        if bits > need:
            return True, used
    raise RuntimeError("not enough primes for the bound")


# --------------------------------------------------------------------------
# exact Weisfeiler-Leman tests (run jointly on two graphs)
# --------------------------------------------------------------------------

def _relabel(rows_list):
    """Joint canonical relabelling of 2-D integer arrays of identical width."""
    R = np.ascontiguousarray(np.concatenate(rows_list, axis=0))
    V = R.view(np.dtype((np.void, R.dtype.itemsize * R.shape[1]))).ravel()
    _, inv = np.unique(V, return_inverse=True)
    inv = inv.ravel()
    out, start = [], 0
    for r in rows_list:
        out.append(inv[start:start + r.shape[0]])
        start += r.shape[0]
    return out, int(inv.max()) + 1


def wl1(A1, A2):
    """Colour refinement; True iff it distinguishes the graphs."""
    n1, n2 = A1.shape[0], A2.shape[0]
    if n1 != n2:
        return True
    c1 = np.zeros(n1, dtype=np.int64)
    c2 = np.zeros(n2, dtype=np.int64)
    nc = 1
    while True:
        def sig(A, c):
            H = np.zeros((A.shape[0], nc), dtype=np.int64)
            for v in range(A.shape[0]):
                np.add.at(H[v], c[A[v] == 1], 1)
            return np.concatenate([c[:, None], H], axis=1)
        (c1n, c2n), ncn = _relabel([sig(A1, c1), sig(A2, c2)])
        if not np.array_equal(np.bincount(c1n, minlength=ncn), np.bincount(c2n, minlength=ncn)):
            return True
        if ncn == nc:
            return False
        c1, c2, nc = c1n, c2n, ncn


def fwl2(A1, A2, return_rounds=False, col1=None, col2=None):
    """Exact 2-dimensional folklore WL on ordered pairs, run jointly.
    Refines c(u,v) with the multiset {(c(u,w), c(w,v)) : w}.  True iff distinguished.
    Optional integer vertex colours col1, col2 (same naming in both graphs)."""
    n = A1.shape[0]
    if A2.shape[0] != n:
        return (True, 0) if return_rounds else True
    eye = np.eye(n, dtype=bool)
    C = [np.where(eye, 2, A).astype(np.int64) for A in (A1, A2)]
    if col1 is not None:
        cols = [np.asarray(col1, dtype=np.int64), np.asarray(col2, dtype=np.int64)]
        raw = [np.stack([Cg, np.broadcast_to(c[:, None], (n, n)), np.broadcast_to(c[None, :], (n, n))], axis=2).reshape(n * n, 3)
               for Cg, c in zip(C, cols)]
        (l1, l2), _ = _relabel(raw)
        C = [l1.reshape(n, n), l2.reshape(n, n)]
    nc, rounds = int(max(C[0].max(), C[1].max())) + 1, 0
    if not np.array_equal(np.bincount(C[0].ravel(), minlength=nc), np.bincount(C[1].ravel(), minlength=nc)):
        return (True, 0) if return_rounds else True
    while True:
        rounds += 1
        rows = []
        for Cg in C:
            K = Cg[:, None, :] * nc + Cg.T[None, :, :]      # K[u,v,w] = (c(u,w), c(w,v))
            K.sort(axis=2)
            rows.append(np.concatenate([Cg.reshape(-1, 1), K.reshape(n * n, n)], axis=1))
        (l1, l2), ncn = _relabel(rows)
        C = [l1.reshape(n, n), l2.reshape(n, n)]
        if not np.array_equal(np.bincount(l1, minlength=ncn), np.bincount(l2, minlength=ncn)):
            return (True, rounds) if return_rounds else True
        if ncn == nc:
            return (False, rounds) if return_rounds else False
        nc = ncn


def fwl3(A1, A2, return_rounds=False, col1=None, col2=None):
    """Exact 3-dimensional folklore WL on ordered triples (small graphs only):
    c(x,y,z) <- (c(x,y,z), {{(c(w,y,z), c(x,w,z), c(x,y,w)) : w}})."""
    n = A1.shape[0]
    if A2.shape[0] != n:
        return (True, 0) if return_rounds else True
    idx = np.arange(n)
    X, Y, Z = np.meshgrid(idx, idx, idx, indexing="ij")

    def atomic(A):
        code = ((X == Y) * 1 + (X == Z) * 2 + (Y == Z) * 4
                + A[X, Y] * 8 + A[X, Z] * 16 + A[Y, Z] * 32)
        return code.astype(np.int64)

    if col1 is None:
        feats = [atomic(A1).reshape(-1, 1), atomic(A2).reshape(-1, 1)]
    else:
        feats = []
        for A, c in ((A1, col1), (A2, col2)):
            c = np.asarray(c, dtype=np.int64)
            feats.append(np.stack([atomic(A), c[X], c[Y], c[Z]], axis=3).reshape(-1, 4))
    (l1, l2), nc = _relabel(feats)
    C = [l1.reshape(n, n, n), l2.reshape(n, n, n)]
    rounds = 0
    if not np.array_equal(np.bincount(l1, minlength=nc), np.bincount(l2, minlength=nc)):
        return (True, 0) if return_rounds else True
    while True:
        rounds += 1
        rows = []
        for Cg in C:
            T1 = np.broadcast_to(Cg.transpose(1, 2, 0)[None, :, :, :], (n, n, n, n))  # c(w,y,z)
            T2 = np.broadcast_to(Cg.transpose(0, 2, 1)[:, None, :, :], (n, n, n, n))  # c(x,w,z)
            T3 = np.broadcast_to(Cg[:, :, None, :], (n, n, n, n))                     # c(x,y,w)
            K = (T1 * nc + T2) * nc + T3
            K = np.sort(K, axis=3)
            rows.append(np.concatenate([Cg.reshape(-1, 1), K.reshape(n ** 3, n)], axis=1))
            del T1, T2, T3, K
        (l1, l2), ncn = _relabel(rows)
        del rows
        C = [l1.reshape(n, n, n), l2.reshape(n, n, n)]
        if not np.array_equal(np.bincount(l1, minlength=ncn), np.bincount(l2, minlength=ncn)):
            return (True, rounds) if return_rounds else True
        if ncn == nc:
            return (False, rounds) if return_rounds else False
        nc = ncn


# --------------------------------------------------------------------------
# CFI construction (Cai-Fuerer-Immerman over F_2)
# --------------------------------------------------------------------------

def cfi_pair(base_n, base_edges):
    """Untwisted and once-twisted CFI graphs over a connected base graph."""
    from itertools import combinations
    inc = {v: [] for v in range(base_n)}
    for j, (u, v) in enumerate(base_edges):
        inc[u].append(j)
        inc[v].append(j)

    def build(twist):
        ids, edges = {}, []

        def vid(key):
            if key not in ids:
                ids[key] = len(ids)
            return ids[key]
        for v in range(base_n):
            for e in inc[v]:
                vid(("a", v, e, 0)); vid(("a", v, e, 1))
            es = inc[v]
            for r in range(0, len(es) + 1, 2):
                for S in combinations(es, r):
                    m = vid(("m", v, S))
                    for e in es:
                        edges.append((m, vid(("a", v, e, 1 if e in S else 0))))
        for j, (u, v) in enumerate(base_edges):
            for i in (0, 1):
                k = 1 - i if (twist and j == 0) else i
                edges.append((vid(("a", u, j, i)), vid(("a", v, j, k))))
        n = len(ids)
        return n, sorted(tuple(sorted(e)) for e in edges)

    return build(False), build(True)
