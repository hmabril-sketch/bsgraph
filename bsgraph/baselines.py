"""Learning-free baselines: degree histogram, LDP, NetLSD and 1-WL subtree features."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

from .bs import adjacency
from .data import Graph


# ----------------------------------------------------------------------------- degree histogram
def degree_histogram(graphs: list[Graph], kmax: int = 100) -> tuple[np.ndarray, list[str]]:
    max_deg = max((int(g.degrees().max()) if g.n else 0) for g in graphs)
    K = min(max_deg, kmax)
    X = np.zeros((len(graphs), K + 1))
    for i, g in enumerate(graphs):
        d = np.minimum(g.degrees(), K)
        X[i] = np.bincount(d, minlength=K + 1) / max(g.n, 1)
    return X, [f"deg_{k}" for k in range(K)] + [f"deg_ge{K}"]


# ----------------------------------------------------------------------------- LDP (Cai & Wang, 2018)
def _ldp_node_features(g: Graph) -> np.ndarray:
    A = adjacency(g)
    d = g.degrees().astype(np.float64)
    out = np.zeros((g.n, 5))
    out[:, 0] = d
    indptr, idx = A.indptr, A.indices
    for v in range(g.n):
        nb = d[idx[indptr[v]:indptr[v + 1]]]
        if nb.size:
            out[v, 1:] = [nb.min(), nb.max(), nb.mean(), nb.std()]
    return out


def ldp(graphs: list[Graph], bins: int = 32, log: bool = True) -> tuple[np.ndarray, list[str]]:
    feats = [_ldp_node_features(g) for g in graphs]
    allf = np.vstack([f for f in feats if f.size]) if any(f.size for f in feats) else np.zeros((1, 5))
    tf = (lambda x: np.log1p(x)) if log else (lambda x: x)
    edges = []
    for j in range(5):
        lo, hi = tf(allf[:, j]).min(), tf(allf[:, j]).max()
        edges.append(np.linspace(lo, hi if hi > lo else lo + 1.0, bins + 1))
    X = np.zeros((len(graphs), 5 * bins))
    for i, f in enumerate(feats):
        for j in range(5):
            h, _ = np.histogram(tf(f[:, j]), bins=edges[j])
            X[i, j * bins:(j + 1) * bins] = h / max(len(f), 1)
    names = [f"ldp_{k}_{b}" for k in ("deg", "min", "max", "mean", "std") for b in range(bins)]
    return X, names


# ----------------------------------------------------------------------------- NetLSD (Tsitsulin et al., 2018)
def _normalized_laplacian(g: Graph) -> sp.csr_matrix:
    A = adjacency(g).astype(np.float64)
    d = np.asarray(A.sum(axis=1)).ravel()
    inv = np.zeros_like(d)
    inv[d > 0] = 1.0 / np.sqrt(d[d > 0])
    Dm = sp.diags(inv)
    L = sp.diags((d > 0).astype(np.float64)) - Dm @ A @ Dm
    return L.tocsr()


def _laplacian_spectrum(g: Graph, max_exact: int, k_approx: int) -> np.ndarray:
    L = _normalized_laplacian(g)
    n = g.n
    if n == 0:
        return np.zeros(0)
    if n <= max_exact:
        return np.linalg.eigvalsh(L.toarray())
    # NetLSD-style approximation: k extreme eigenvalues at each end, linear interpolation in between
    lo = np.sort(eigsh(L, k=k_approx, which="SA", return_eigenvectors=False))
    hi = np.sort(eigsh(L, k=k_approx, which="LA", return_eigenvectors=False))
    mid = np.linspace(lo[-1], hi[0], n - 2 * k_approx + 2)[1:-1]
    return np.concatenate([lo, mid, hi])


def netlsd(graphs: list[Graph], n_t: int = 250, t_min: float = 1e-2, t_max: float = 1e2,
           max_exact: int = 3000, k_approx: int = 150) -> tuple[np.ndarray, list[str]]:
    ts = np.logspace(np.log10(t_min), np.log10(t_max), n_t)
    X = np.zeros((len(graphs), n_t))
    for i, g in enumerate(graphs):
        ev = _laplacian_spectrum(g, max_exact, k_approx)
        X[i] = np.exp(-np.outer(ts, ev)).sum(axis=1) / max(g.n, 1)  # "empty graph" normalisation
    return X, [f"heat_{j}" for j in range(n_t)]


# ----------------------------------------------------------------------------- 1-WL subtree features
def wl_subtree(graphs: list[Graph], h_max: int = 5, use_labels: bool = False) -> tuple[sp.csr_matrix, np.ndarray]:
    """Counts of WL colours for iterations 0..h_max (shared palette). Returns (X, iteration of each column)."""
    palette: dict = {}
    rows, cols, vals = [], [], []
    col_iter: list[int] = []

    def colour(key, it):
        if key not in palette:
            palette[key] = len(palette)
            col_iter.append(it)
        return palette[key]

    adj = [adjacency(g) for g in graphs]
    current = []
    for g in graphs:
        if use_labels and g.node_labels is not None:
            current.append([colour((0, int(l)), 0) for l in g.node_labels])
        else:
            current.append([colour((0, 0), 0)] * g.n)
    for it in range(h_max + 1):
        for i, cs in enumerate(current):
            u, cnt = np.unique(np.asarray(cs, dtype=np.int64), return_counts=True)
            rows.extend([i] * len(u)); cols.extend(u.tolist()); vals.extend(cnt.tolist())
        if it == h_max:
            break
        nxt = []
        for i, (g, A) in enumerate(zip(graphs, adj)):
            cs = current[i]
            indptr, idx = A.indptr, A.indices
            nxt.append([colour((it + 1, cs[v], tuple(sorted(cs[w] for w in idx[indptr[v]:indptr[v + 1]]))), it + 1)
                        for v in range(g.n)])
        current = nxt
    X = sp.csr_matrix((np.asarray(vals, dtype=np.float64), (rows, cols)), shape=(len(graphs), len(palette)))
    return X, np.asarray(col_iter, dtype=np.int64)
