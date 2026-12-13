"""Recomputation of the BREC rows of Table 1 of the paper: degree/strength multisets, spectrum and
F_2-rank of BS_s = (M M^T)^(s-1) M mod 2, s <= 6. Uses only numpy and networkx.

    python results/expressivity_brec/verify_prl_claims.py BREC/brec_v3.npy

brec_v3.npy comes from BREC_data_all.zip of the BREC repository (Wang and Zhang, 2024); pair i is formed by
graphs 64 i and 64 i + 1. Pair indices are global (0-based) BREC indices. Writes verify_prl_claims.json
next to this script.
"""
import json
import os
import sys
import numpy as np
import networkx as nx

HERE = os.path.dirname(os.path.abspath(__file__))


def result_path(name):
    return os.path.join(HERE, name)


def graph(b):
    return nx.convert_node_labels_to_integers(nx.from_graph6_bytes(b))


def brec(path=None):
    """{category: [(g6_a, g6_b), ...]} in BREC order (categories as in OFFSET)."""
    D = np.load(path or sys.argv[1], allow_pickle=True)
    pairs = [(D[64 * i], D[64 * i + 1]) for i in range(400)]
    out, bounds = {}, sorted(OFFSET.items(), key=lambda kv: kv[1]) + [("end", 400)]
    for (c, a), (_, b) in zip(bounds, bounds[1:]):
        out[c] = pairs[a:b]
    return out

S = 6
OFFSET = {"Basic": 0, "Regular": 60, "Extension": 160, "CFI": 260, "4-Vertex": 360, "Dist.Reg": 380}


def rank2(X):
    X = (X % 2).astype(np.uint8).copy(); r = 0
    for c in range(X.shape[1]):
        p = np.nonzero(X[r:, c])[0]
        if len(p) == 0: continue
        p = p[0] + r
        X[[r, p]] = X[[p, r]]
        rows = np.nonzero(X[:, c])[0]
        for i in rows:
            if i != r: X[i] ^= X[r]
        r += 1
        if r == X.shape[0]: break
    return r


def scales(G):
    M = nx.incidence_matrix(nx.convert_node_labels_to_integers(G), oriented=False).toarray().astype(np.int64)
    Q = (M @ M.T) % 2
    P = np.eye(M.shape[0], dtype=np.int64)
    out = []
    for s in range(1, S + 1):
        out.append((P @ M) % 2)
        P = (P @ Q) % 2
    return out


def feats(G):
    rk, ds, sp = [], [], []
    for B in scales(G):
        rk.append(rank2(B))
        d, c = B.sum(1), B.sum(0)
        F = B.T @ d                       # hyperedge strengths
        Phi = np.where(d > 0, (B @ F) / np.maximum(d, 1), 0)
        ds.append((tuple(sorted(d)), tuple(sorted(c)), tuple(sorted(F)), tuple(np.round(sorted(Phi), 9))))
        sv = np.linalg.svd(B.astype(float), compute_uv=False)
        sp.append(np.sort(sv))
    return rk, ds, sp


def spectra_differ(a, b, tol=1e-6):
    for x, y in zip(a, b):
        if len(x) != len(y) or not np.allclose(x, y, rtol=tol, atol=tol): return True
    return False


if __name__ == "__main__":
    data = brec(); res = {"rank": [], "degstr": [], "spectrum": [], "any": []}
    for c, pairs in data.items():
        for i, (x, y) in enumerate(pairs):
            g = OFFSET[c] + i
            fa, fb = feats(graph(x)), feats(graph(y))
            r = fa[0] != fb[0]; d = fa[1] != fb[1]; sp = spectra_differ(fa[2], fb[2])
            for k, v in (("rank", r), ("degstr", d), ("spectrum", sp), ("any", r or d or sp)):
                if v: res[k].append(g)
    def cat(g):
        for c in ("Dist.Reg", "4-Vertex", "CFI", "Extension", "Regular", "Basic"):
            if g >= OFFSET[c]:
                if c == "Regular": return "Simple regular" if g < 110 else "Strongly regular"
                return c
    for k, v in res.items():
        by = {}
        for g in v: by[cat(g)] = by.get(cat(g), 0) + 1
        print(k, len(v), by)
    json.dump(res, open(result_path("verify_prl_claims.json"), "w"))
