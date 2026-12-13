"""Sanity checks against positional leakage and implementation errors.

1. Label blocks: are graphs stored in class blocks in the input files?
2. Index correlation: Spearman correlation of every feature with the position
   of the graph in the file. With class-sorted files, a feature that tracks the
   position (an ID column, a data-frame index, a global node id used to size a
   matrix) separates the classes perfectly.
3. Invariance: features must not change when graphs are reordered and when the
   vertices of each graph are relabelled.
4. Label permutation: the whole nested protocol with randomly permuted labels
   must give chance-level accuracy.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from .data import Graph, GraphDataset
from .features import compute_family


def label_blocks(ds: GraphDataset) -> dict:
    runs = ds.label_runs()
    return {"n_runs": len(runs), "n_classes": int(len(set(ds.y.tolist()))), "first_runs": runs[:10],
            "class_blocks": len(runs) <= 2 * len(set(ds.y.tolist()))}


def index_correlation(X: np.ndarray, names: list[str], top: int = 5) -> dict:
    X = np.asarray(X, dtype=np.float64)
    idx = np.arange(X.shape[0], dtype=np.float64)
    ri = (idx - idx.mean()) / idx.std()
    out = []
    for j in range(X.shape[1]):
        col = X[:, j]
        if not np.isfinite(col).all() or np.ptp(col) == 0:
            continue
        rc = rankdata(col)
        rc = (rc - rc.mean()) / rc.std()
        out.append((abs(float(np.mean(ri * rc))), names[j]))
    out.sort(reverse=True)
    return {"max_abs_spearman": out[0][0] if out else 0.0, "top": out[:top]}


def _relabel(g: Graph, rng: np.random.Generator) -> Graph:
    perm = rng.permutation(g.n)
    e = perm[g.edges] if g.m else g.edges
    e = np.sort(e, axis=1)
    e = e[rng.permutation(len(e))] if g.m else e
    nl = None
    if g.node_labels is not None:
        nl = np.empty_like(g.node_labels)
        nl[perm] = g.node_labels
    return Graph(n=g.n, edges=e, node_labels=nl)


def invariance(ds: GraphDataset, families: list[str], cfg: dict, n_sample: int = 100, seed: int = 0) -> dict:
    """Recompute features on a shuffled, relabelled copy of a sample of graphs and compare."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ds), size=min(n_sample, len(ds)), replace=False)
    base = GraphDataset(ds.name, [ds.graphs[i] for i in idx], ds.y[idx])
    order = rng.permutation(len(idx))
    shuffled = GraphDataset(ds.name, [_relabel(base.graphs[i], rng) for i in order], base.y[order])
    res = {}
    for fam in families:
        if fam in ("wl", "wl_labels", "ldp", "deg_hist"):
            continue  # dataset-level palettes/bins: compared through bs/tau only
        a = compute_family(base, fam, cfg).X[order]
        b = compute_family(shuffled, fam, cfg).X
        diff = np.nanmax(np.abs(a - b)) if a.size else 0.0
        scale = np.nanmax(np.abs(a)) if a.size else 1.0
        res[fam] = {"max_abs_diff": float(diff), "max_abs_value": float(scale),
                    "ok": bool(diff <= 1e-6 * max(1.0, scale))}
    return res


def majority_rate(y: np.ndarray) -> float:
    return float(np.bincount(y).max() / len(y))
