"""Descriptors of Supplementary Section S8 (strong classical baseline on TU benchmarks).

    python s8/features.py --data data/TU --out work/s8/embeddings [--datasets A,B,...] [--n-jobs 8]

Missing TU datasets are downloaded into --data first (from https://www.chrsmrrs.com/graphkerneldatasets).

Writes one ``Embedding-NAME.csv`` per dataset: column ``ID`` (graph number in the TU files, from 1),
then the descriptors below.  Graphs are taken without self-loops or repeated edges.

* ``gr-*`` base (5): number of maximal cliques, degree sum, beta_0 and beta_1 of G, ||D+A||_F
  (rounded to 2 decimals).
* ``st-*`` classical (28; with the base set, the 33 classical descriptors).
* ``Hy-* - i`` boundary-scale block (24), i = 0..3 for BS_2..BS_5 over F_2: number of ones, beta_0 = n - rank,
  beta_1 = m - rank, nuclear and Frobenius norms rounded to integers, largest mean strength Phi_s (rounded).
* ``hx-*`` inter-scale (14), ``rk-*`` ranks of A and D+A over F_p, p = 2, 3, 5, 7 (8).
* ``ldp-*`` (50), ``netlsd-*`` (50), ``sf-*`` (30): external baselines.
* ``nl-*``: node-label frequencies and entropy, edge-label frequencies (only for labelled datasets).

The definitions reproduce the descriptors of the original S8 pipeline; ``s8/check_features.py`` compares them
with its Embedding files (all columns agree on samples of all 38 datasets checked).  Two deliberate differences,
both on graphs with more than about 1500 vertices (4 graphs of DD, a few of PROTEINS and REDDIT-BINARY): the
shortest-path statistics are exact here, where the original estimated them from sampled sources, and the
Laplacian energy is exact, where the original used the standard deviation of the spectrum in its place.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path
from scipy.stats import skew

LEVELS = 4                                    # BS_2 .. BS_5
NETLSD_T = np.logspace(-2, 2, 50)
# LDP: log2(1 + x) histograms with these edges (identical to the original files up to 31; above 31 the
# original edges are not determined by its outputs, so the last two bins are [31, 127) and [127, inf)).
LDP_EDGES = np.array([0.0, 2 ** 0.5 - 1, 1.0, 2 ** 1.5 - 1, 3.0, 2 ** 2.5 - 1, 2 ** 3.2 - 1, 15.0, 31.0, 127.0, np.inf])


# ------------------------------------------------------------------ data
def load_tu(root: str, name: str):
    b = os.path.join(root, name, name)
    gi = np.loadtxt(f"{b}_graph_indicator.txt", dtype=np.int64, ndmin=1)
    A = np.loadtxt(f"{b}_A.txt", delimiter=",", dtype=np.int64, ndmin=2)
    y = np.loadtxt(f"{b}_graph_labels.txt", dtype=np.int64, ndmin=1)
    nl = np.loadtxt(f"{b}_node_labels.txt", dtype=np.int64, ndmin=1) if os.path.exists(f"{b}_node_labels.txt") else None
    el = np.loadtxt(f"{b}_edge_labels.txt", dtype=np.int64, ndmin=1) if os.path.exists(f"{b}_edge_labels.txt") else None
    G = int(gi.max())
    starts = np.searchsorted(gi, np.arange(1, G + 2))
    eg = gi[A[:, 0] - 1]
    order = np.argsort(eg, kind="stable")
    A, eg = A[order], eg[order]
    if el is not None:
        el = el[order]
    es = np.searchsorted(eg, np.arange(1, G + 2))
    graphs = []
    for g in range(G):
        lo, n = int(starts[g]), int(starts[g + 1] - starts[g])
        E = A[es[g]:es[g + 1]] - 1 - lo
        keep = E[:, 0] != E[:, 1]
        E = E[keep]
        elab = el[es[g]:es[g + 1]][keep] if el is not None else None
        # one edge per unordered pair, first occurrence kept (TU lists both directions)
        key = np.minimum(E[:, 0], E[:, 1]) * n + np.maximum(E[:, 0], E[:, 1])
        _, first = np.unique(key, return_index=True)
        first.sort()
        E = np.sort(E[first], axis=1)
        graphs.append(dict(n=n, edges=E, y=int(y[g]),
                           node_labels=None if nl is None else nl[lo:lo + n],
                           edge_labels=None if elab is None else elab[first]))
    return graphs


# ------------------------------------------------------------------ algebra
def rank_f2(B: np.ndarray) -> int:
    """Rank over F_2 by elimination on bit-packed rows."""
    B = np.asarray(B, dtype=np.uint8) & 1
    if B.shape[0] > B.shape[1]:
        B = B.T
    if not B.any():
        return 0
    P = np.packbits(B, axis=1)                         # rows x ceil(cols/8) bytes
    rows = P.shape[0]
    r = 0
    for col in range(B.shape[1]):
        byte, bit = divmod(col, 8)
        mask = np.uint8(0x80 >> bit)
        cand = np.flatnonzero(P[r:, byte] & mask)
        if not len(cand):
            continue
        piv = r + cand[0]
        if piv != r:
            P[[r, piv]] = P[[piv, r]]
        others = np.flatnonzero(P[:, byte] & mask)
        others = others[others != r]
        if len(others):
            P[others] ^= P[r]
        r += 1
        if r == rows:
            break
    return r


def rank_mod_p(M: np.ndarray, p: int) -> int:
    """Rank over F_p (p prime, small) by Gaussian elimination."""
    if p == 2:
        return rank_f2(M)
    A = np.asarray(M, dtype=np.int64) % p
    A = A[A.any(1)]
    if A.shape[0] > A.shape[1]:
        A = A.T.copy()
    A = A.astype(np.int32)
    inv = [0] + [pow(i, p - 2, p) for i in range(1, p)]
    rows, cols = A.shape
    r = 0
    for c in range(cols):
        if r == rows:
            break
        cand = np.flatnonzero(A[r:, c])
        if not len(cand):
            continue
        piv = r + cand[0]
        if piv != r:
            A[[r, piv]] = A[[piv, r]]
        A[r] = (A[r] * inv[A[r, c]]) % p
        below = r + 1 + np.flatnonzero(A[r + 1:, c])
        if len(below):
            A[below] = (A[below] - np.outer(A[below, c], A[r])) % p
        r += 1
    return r


def nuclear_norm(B: np.ndarray) -> float:
    if not B.any():
        return 0.0
    X = B.astype(np.float64)
    G = X @ X.T if X.shape[0] <= X.shape[1] else X.T @ X
    ev = np.linalg.eigvalsh(G)
    return float(np.sqrt(np.clip(ev, 0, None)).sum())


def max_mean_strength(B: np.ndarray) -> float:
    Bi = B.astype(np.int64)
    d = Bi.sum(1)
    F = Bi.T @ d
    tot = Bi @ F
    phi = np.where(d > 0, tot / np.maximum(d, 1), 0.0)
    return float(phi.max()) if len(phi) else 0.0


# ------------------------------------------------------------------ descriptors
def _hist(x, edges):
    h = np.histogram(np.asarray(x, float), bins=edges)[0].astype(float)
    return h / h.sum() if h.sum() else h


def descriptors(g: dict, label_sets: tuple | None = None) -> dict:
    n, E = g["n"], g["edges"]
    m = len(E)
    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from(map(tuple, E))
    Asp = sp.csr_matrix((np.ones(2 * m, dtype=np.int64), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n))
    deg = np.asarray(Asp.sum(1)).ravel()
    A = Asp.toarray()
    DA = A + np.diag(deg)
    f: dict[str, float] = {}
    c = nx.number_connected_components(G) if n else 0
    f["gr-Cliques"] = float(sum(1 for _ in nx.find_cliques(G))) if n else 0.0
    f["gr-Dist-Degree-Nodes"] = float(deg.sum())
    f["gr-Betti0"] = float(c)
    f["gr-Betti1"] = float(m - n + c)
    f["gr-Norm-Frob"] = float(np.round(np.sqrt((DA.astype(float) ** 2).sum()), 2))

    # boundary-scale sequence over F_2: BS_1 = M, BS_{s+1} = (Q mod 2) BS_s
    M = np.zeros((n, m), dtype=np.uint8)
    if m:
        M[E[:, 0], np.arange(m)] = 1
        M[E[:, 1], np.arange(m)] = 1
    Qb = sp.csr_matrix(DA % 2)
    seq = [M]
    B = M
    for _ in range(LEVELS):
        B = (np.asarray(Qb @ B.astype(np.int64)) % 2).astype(np.uint8)
        seq.append(B)
    ranks = [rank_f2(X) for X in seq]
    ones = [int(X.sum()) for X in seq]
    nucs = [nuclear_norm(X) for X in seq]
    for i in range(LEVELS):
        X = seq[i + 1]
        f[f"Hy-Dist-Degree-Nodes - {i}"] = float(ones[i + 1])
        f[f"Hy-Betti0 - {i}"] = float(n - ranks[i + 1])
        f[f"Hy-Betti1 - {i}"] = float(m - ranks[i + 1])
        f[f"Hy-Norm-Nuc - {i}"] = float(np.round(nucs[i + 1]))
        f[f"Hy-Dist-Strengh-Nodes - {i}"] = float(np.round(max_mean_strength(X)))
        f[f"Hy-Norm-Frob - {i}"] = float(np.round(np.sqrt(ones[i + 1])))
    for p in (2, 3, 5, 7):
        f[f"rk-A-{p}"] = float(rank_mod_p(A, p))
        f[f"rk-L0-{p}"] = float(rank_mod_p(DA, p))
    for i in range(LEVELS):
        X = seq[i + 1]
        f[f"hx-chi-act-{i}"] = float(X.any(1).sum() - X.any(0).sum())
    for i, lab in enumerate(["base0", "01", "12", "23"]):
        f[f"hx-drank-{lab}"] = (ranks[i] - ranks[i + 1]) / n if n else 0.0
    zero = [k for k in range(1, LEVELS + 1) if ones[k] == 0]
    f["hx-nilp-step"] = float(zero[0] - 1 if zero else LEVELS)
    stab = [k for k in range(LEVELS) if ranks[k + 1] == ranks[k]]
    f["hx-rank-stab-step"] = float(stab[0] if stab else LEVELS)
    for i in range(LEVELS - 1):
        f[f"hx-nuc-ratio-{i}{i + 1}"] = nucs[i + 2] / nucs[i + 1] if nucs[i + 1] else 0.0
    f["hx-dens-ratio-03"] = ones[4] / (ones[1] + 1)

    # classical
    f["st-deg-mean"] = float(deg.mean()) if n else 0.0
    f["st-deg-std"] = float(deg.std()) if n else 0.0
    f["st-deg-skew"] = float(skew(deg)) if n > 2 and deg.std() > 0 else 0.0
    f["st-deg-max-norm"] = float(deg.max() / (n - 1)) if n > 1 else 0.0
    _, cnt = np.unique(deg, return_counts=True)
    pr = cnt / cnt.sum()
    f["st-deg-entropy"] = float(-(pr * np.log(pr)).sum())
    f["st-density"] = nx.density(G) if n > 1 else 0.0
    h = np.array([(deg <= 1).sum(), (deg == 2).sum(), (deg == 3).sum(), (deg >= 4).sum()]) / max(n, 1)
    for i in range(4):
        f[f"st-deg-hist-{i}"] = float(h[i])
    cl = np.array(list(nx.clustering(G).values())) if n else np.zeros(1)
    f["st-clust-mean"], f["st-clust-std"], f["st-clust-max"] = float(cl.mean()), float(cl.std()), float(cl.max())
    f["st-transitivity"] = float(nx.transitivity(G))
    t = sum(nx.triangles(G).values()) / 3
    f["st-triangles-total"] = float(t)
    f["st-triangles-per-edge"] = float(t / m) if m else 0.0
    try:
        with np.errstate(all="ignore"):
            f["st-assortativity"] = float(nx.degree_assortativity_coefficient(G))
    except Exception:
        f["st-assortativity"] = float("nan")
    comps = [len(cc) for cc in nx.connected_components(G)]
    L = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    f["st-lcc-frac"] = max(comps) / n
    f["st-cc-size-std"] = float(np.std(comps))
    f["st-cc-edge-frac"] = L.number_of_edges() / m if m else 0.0
    # exact all-pairs distances in the largest component (the original pipeline sampled sources on large ones)
    nL = L.number_of_nodes()
    if nL > 1:
        AL = nx.to_scipy_sparse_array(L, format="csr")
        dmax, dsum, isum = 0.0, 0.0, 0.0
        for s0 in range(0, nL, 512):
            Dm = shortest_path(AL, directed=False, unweighted=True, indices=np.arange(s0, min(nL, s0 + 512)))
            dmax = max(dmax, float(Dm.max())); dsum += float(Dm.sum())
            with np.errstate(divide="ignore"):
                isum += float(np.where(Dm > 0, 1.0 / Dm, 0.0).sum())
        pairs = nL * (nL - 1)
        f["st-sp-diameter"], f["st-sp-avg-path"], f["st-sp-global-eff"] = dmax, dsum / pairs, isum / pairs
    else:
        f["st-sp-diameter"] = f["st-sp-avg-path"] = f["st-sp-global-eff"] = 0.0
    lam = np.sort(np.linalg.eigvalsh(nx.normalized_laplacian_matrix(G, nodelist=range(n)).toarray())) if n else np.zeros(1)
    f["st-nlap-lambdamax"] = float(lam[-1])
    f["st-nlap-mean"] = float(lam.mean())
    f["st-nlap-std"] = float(lam.std())
    f["st-nlap-energy"] = float(np.abs(lam - 1).mean())

    # external baselines
    nb_min, nb_max, nb_mean, nb_std = (np.zeros(n) for _ in range(4))
    for v in range(n):
        nb = deg[A[v] > 0]
        if len(nb):
            nb_min[v], nb_max[v], nb_mean[v], nb_std[v] = nb.min(), nb.max(), nb.mean(), nb.std()
    k = 0
    for x in (deg, nb_min, nb_max, nb_mean, nb_std):
        for v in _hist(x, LDP_EDGES):
            f[f"ldp-{k}"] = float(v); k += 1
    hk = np.exp(-np.outer(NETLSD_T, lam)).sum(1) / max(n, 1)
    for i, v in enumerate(hk):
        f[f"netlsd-{i}"] = float(v)
    if nL > 1:
        lamL = np.sort(np.linalg.eigvalsh(nx.normalized_laplacian_matrix(L).toarray()))
        lamL = lamL[lamL > 1e-9][:30]
    else:
        lamL = np.zeros(0)
    f["st-nlap-lambda2"] = float(lamL[0]) if len(lamL) else 0.0     # algebraic connectivity of the largest component
    for i in range(30):
        f[f"sf-{i}"] = float(lamL[i]) if i < len(lamL) else 0.0

    # labels
    if label_sets is not None:
        node_set, edge_set = label_sets
        if node_set is not None:
            nlab = g["node_labels"]
            fr = np.array([(nlab == v).mean() if n else 0.0 for v in node_set])
            for v, x in zip(node_set, fr):
                f[f"nl-node-{v}"] = float(x)
            q = fr[fr > 0]
            f["nl-node-entropy"] = float(-(q * np.log(q)).sum())
        if edge_set is not None:
            elab = g["edge_labels"]
            for v in edge_set:
                f[f"nl-edge-{v}"] = float((elab == v).mean()) if m else 0.0
    return f


def dataset_embedding(root: str, name: str, n_jobs: int = 1) -> pd.DataFrame:
    from joblib import Parallel, delayed
    graphs = load_tu(root, name)
    node_set = sorted(set(np.concatenate([g["node_labels"] for g in graphs]).tolist())) if graphs[0]["node_labels"] is not None else None
    edge_set = (sorted(set(np.concatenate([g["edge_labels"] for g in graphs if len(g["edge_labels"])]).tolist()))
                if graphs[0]["edge_labels"] is not None else None)
    rows = Parallel(n_jobs=n_jobs, batch_size=64)(delayed(descriptors)(g, (node_set, edge_set)) for g in graphs)
    df = pd.DataFrame(rows)
    df.insert(0, "ID", np.arange(1, len(graphs) + 1))
    df["y"] = [g["y"] for g in graphs]
    return df


S8_DATASETS = ("AIDS,BZR,BZR_MD,COX2,COX2_MD,DD,DHFR,DHFR_MD,ENZYMES,ER_MD,IMDB-BINARY,IMDB-MULTI,KKI,MCF-7,MCF-7H,"
               "MOLT-4,MOLT-4H,MUTAG,Mutagenicity,NCI1,NCI109,NCI-H23,NCI-H23H,OHSU,OVCAR-8,OVCAR-8H,P388,P388H,PC-3,"
               "PC-3H,Peking_1,PROTEINS,PROTEINS_full,PTC_FM,PTC_FR,PTC_MM,PTC_MR,REDDIT-BINARY,SYNTHETIC,SYNTHETICnew,"
               "Synthie")


TU_URL = "https://www.chrsmrrs.com/graphkerneldatasets/{}.zip"


def fetch(root: str, name: str) -> None:
    """Download and unpack a TU dataset into root/NAME unless it is already there."""
    if os.path.exists(os.path.join(root, name, f"{name}_A.txt")):
        return
    import io
    import urllib.request
    import zipfile
    print(f"{name}: downloading", flush=True)
    req = urllib.request.Request(TU_URL.format(name), headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=300) as r:
        zipfile.ZipFile(io.BytesIO(r.read())).extractall(root)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="data/TU")
    ap.add_argument("--out", default="work/s8/embeddings")
    ap.add_argument("--datasets", default=S8_DATASETS)
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.data, exist_ok=True)
    for name in a.datasets.split(","):
        fetch(a.data, name)
    log_path = os.path.join(a.out, "extraction_times.csv")
    new = not os.path.exists(log_path)
    log = open(log_path, "a")
    if new:
        log.write("dataset,graphs,seconds,n_jobs\n")
    for name in a.datasets.split(","):
        path = os.path.join(a.out, f"Embedding-{name}.csv")
        if os.path.exists(path) and not a.overwrite:
            print(f"{name}: exists, skipped", flush=True)
            continue
        t = time.perf_counter()
        df = dataset_embedding(a.data, name, a.n_jobs)
        df.to_csv(path + ".tmp", index=False)
        os.replace(path + ".tmp", path)
        dt = time.perf_counter() - t
        log.write(f"{name},{len(df)},{dt:.1f},{a.n_jobs}\n"); log.flush()
        print(f"{name}: {len(df)} graphs, {df.shape[1] - 2} descriptors, {dt:.1f} s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
