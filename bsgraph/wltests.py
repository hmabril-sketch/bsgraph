"""Pairwise isomorphism heuristics: 1-WL (colour refinement) and 2-FWL (folklore 2-WL)."""
from __future__ import annotations

import numpy as np

from .bs import adjacency
from .data import Graph


def wl1_distinguishes(G: Graph, H: Graph, max_iter: int | None = None) -> bool:
    if G.n != H.n or G.m != H.m:
        return True
    graphs = [G, H]
    adj = [adjacency(g) for g in graphs]
    cols = [np.zeros(g.n, dtype=np.int64) for g in graphs]
    n_colours = 1
    for _ in range(max_iter or (G.n + H.n)):
        sigs = []
        for g, A, c in zip(graphs, adj, cols):
            sigs.append([(int(c[v]), tuple(sorted(c[A.indices[A.indptr[v]:A.indptr[v + 1]]].tolist())))
                         for v in range(g.n)])
        palette = {s: i for i, s in enumerate(sorted(set(sigs[0]) | set(sigs[1])))}
        cols = [np.array([palette[s] for s in sg], dtype=np.int64) for sg in sigs]
        if sorted(cols[0].tolist()) != sorted(cols[1].tolist()):
            return True
        if len(palette) == n_colours:
            return False
        n_colours = len(palette)
    return False


def fwl2_distinguishes(G: Graph, H: Graph, max_iter: int | None = None) -> bool:
    """Folklore 2-WL on ordered pairs, vectorised; memory O(n^3)."""
    if G.n != H.n or G.m != H.m:
        return True
    n = G.n
    mats = []
    for g in (G, H):
        A = adjacency(g).toarray()
        C = A.astype(np.int64) + 2 * np.eye(n, dtype=np.int64)   # 0 non-edge, 1 edge, 2 diagonal
        mats.append(C)
    n_colours = len(np.unique(np.concatenate([m.ravel() for m in mats])))
    for _ in range(max_iter or 4 * n):
        rows = []
        for C in mats:
            K = int(max(m.max() for m in mats)) + 1
            P = C[:, None, :] * K + C.T[None, :, :]           # P[u, v, w] = (c(u,w), c(w,v))
            P = np.sort(P, axis=2)
            rows.append(np.concatenate([C[:, :, None], P], axis=2).reshape(n * n, n + 1))
        allrows = np.concatenate(rows, axis=0)
        _, inv = np.unique(allrows, axis=0, return_inverse=True)
        inv = inv.ravel()
        new = [inv[:n * n].reshape(n, n), inv[n * n:].reshape(n, n)]
        if not np.array_equal(np.sort(new[0].ravel()), np.sort(new[1].ravel())):
            return True
        k = len(np.unique(inv))
        mats = new
        if k == n_colours:
            return False
        n_colours = k
    return False
