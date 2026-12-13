"""Feature families, caching and column selection.

A *family* is a feature matrix computed once per dataset and cached on disk:

=============  =========================================================
``bs``         boundary-scale descriptors, scales 1..r_max (26 per scale)
``bs_real``    ablation: Q^(s-1) M over R, divided by (2 max degree)^(s-1)
``tau``        graph-level descriptors tau(G)
``deg_hist``   degree histogram
``ldp``        LDP (Cai & Wang, 2018)
``netlsd``     NetLSD heat-trace signature
``wl``         1-WL subtree counts, uniform initial colours (sparse)
``wl_labels``  1-WL subtree counts, node labels as initial colours (sparse)
=============  =========================================================

All families are unsupervised: graph labels are never read here.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from joblib import Parallel, delayed

from . import baselines
from .bs import DESCRIPTOR_GROUPS, DESCRIPTOR_NAMES, N_DESC, bs_descriptors, bs_real_descriptors
from .data import GraphDataset
from .graphfeat import TAU_NAMES, tau

FAMILIES = ("bs", "bs_real", "tau", "deg_hist", "ldp", "netlsd", "wl", "wl_labels")


@dataclass
class FeatureBlock:
    family: str
    X: np.ndarray | sp.csr_matrix
    names: list[str]
    scale: np.ndarray | None = None      # bs families: scale of each column (1-based)
    group: np.ndarray | None = None      # bs families: descriptor group of each column
    wl_iter: np.ndarray | None = None    # wl families: iteration of each column
    meta: dict = field(default_factory=dict)

    @property
    def sparse(self) -> bool:
        return sp.issparse(self.X)


# ----------------------------------------------------------------------------- computation
def _bs_one(g, r_max, s_cap, spectral_max_dim, rank=True):
    d, m = bs_descriptors(g, r_max=r_max, s_cap=s_cap, spectral_max_dim=spectral_max_dim, rank=rank)
    return d.ravel(), m


def compute_family(ds: GraphDataset, family: str, cfg: dict, n_jobs: int = 1) -> FeatureBlock:
    r_max = int(cfg.get("r_max", 8))
    s_cap = int(cfg.get("s_cap", 64))
    smax = int(cfg.get("spectral_max_dim", 2500))
    h_max = int(cfg.get("wl_h_max", 5))
    t0 = time.perf_counter()
    if family == "bs":
        rank = bool(cfg.get("rank", True))
        out = Parallel(n_jobs=n_jobs)(delayed(_bs_one)(g, r_max, s_cap, smax, rank) for g in ds.graphs)
        X = np.vstack([o[0] for o in out])
        metas = [o[1] for o in out]
        names = [f"s{s}_{d}" for s in range(1, r_max + 1) for d in DESCRIPTOR_NAMES]
        block = FeatureBlock(family, X, names,
                             scale=np.repeat(np.arange(1, r_max + 1), N_DESC),
                             group=np.array(DESCRIPTOR_GROUPS * r_max),
                             meta={"s0": [m["s0"] for m in metas], "period": [m["period"] for m in metas],
                                   "zero": [m["zero"] for m in metas], "r_max": r_max, "s_cap": s_cap})
    elif family == "bs_real":
        out = Parallel(n_jobs=n_jobs)(delayed(bs_real_descriptors)(g, r_max, smax) for g in ds.graphs)
        X = np.vstack([o.ravel() for o in out])
        names = [f"s{s}_{d}" for s in range(1, r_max + 1) for d in DESCRIPTOR_NAMES]
        block = FeatureBlock(family, X, names, scale=np.repeat(np.arange(1, r_max + 1), N_DESC),
                             group=np.array(DESCRIPTOR_GROUPS * r_max), meta={"r_max": r_max})
    elif family == "tau":
        cap = int(cfg.get("clique_cap", 1_000_000))
        X = np.vstack(Parallel(n_jobs=n_jobs)(delayed(tau)(g, cap) for g in ds.graphs))
        block = FeatureBlock(family, X, list(TAU_NAMES))
    elif family == "deg_hist":
        X, names = baselines.degree_histogram(ds.graphs)
        block = FeatureBlock(family, X, names)
    elif family == "ldp":
        X, names = baselines.ldp(ds.graphs, bins=int(cfg.get("ldp_bins", 32)))
        block = FeatureBlock(family, X, names)
    elif family == "netlsd":
        X, names = baselines.netlsd(ds.graphs)
        block = FeatureBlock(family, X, names)
    elif family in ("wl", "wl_labels"):
        use_labels = family == "wl_labels"
        if use_labels and not ds.has_node_labels:
            raise ValueError(f"{ds.name} has no node labels")
        X, it = baselines.wl_subtree(ds.graphs, h_max=h_max, use_labels=use_labels)
        block = FeatureBlock(family, X, [f"wl{i}_{j}" for j, i in enumerate(it)], wl_iter=it)
    else:
        raise ValueError(f"unknown family {family!r}")
    block.meta["seconds"] = time.perf_counter() - t0
    block.meta["n_graphs"] = len(ds)
    return block


# ----------------------------------------------------------------------------- cache
def _paths(cache_dir: str, ds_name: str, family: str) -> tuple[str, str]:
    d = os.path.join(cache_dir, ds_name)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{family}.npz"), os.path.join(d, f"{family}.json")


def save_block(block: FeatureBlock, cache_dir: str, ds_name: str) -> None:
    xp, jp = _paths(cache_dir, ds_name, block.family)
    if block.sparse:
        sp.save_npz(xp, block.X.tocsr())
    else:
        np.savez_compressed(xp, X=block.X)
    info = {"family": block.family, "names": block.names, "sparse": block.sparse, "meta": block.meta,
            "scale": None if block.scale is None else block.scale.tolist(),
            "group": None if block.group is None else block.group.tolist(),
            "wl_iter": None if block.wl_iter is None else block.wl_iter.tolist()}
    with open(jp, "w") as f:
        json.dump(info, f)


def load_block(cache_dir: str, ds_name: str, family: str) -> FeatureBlock | None:
    xp, jp = _paths(cache_dir, ds_name, family)
    if not (os.path.exists(xp) and os.path.exists(jp)):
        return None
    with open(jp) as f:
        info = json.load(f)
    X = sp.load_npz(xp).tocsr() if info["sparse"] else np.load(xp)["X"]
    arr = lambda k: None if info.get(k) is None else np.asarray(info[k])
    return FeatureBlock(family, X, info["names"], scale=arr("scale"), group=arr("group"),
                        wl_iter=arr("wl_iter"), meta=info["meta"])


def get_block(ds: GraphDataset, family: str, cfg: dict, cache_dir: str, n_jobs: int = 1,
              recompute: bool = False) -> FeatureBlock:
    if not recompute:
        b = load_block(cache_dir, ds.name, family)
        if b is not None and b.X.shape[0] == len(ds):
            return b
    b = compute_family(ds, family, cfg, n_jobs=n_jobs)
    save_block(b, cache_dir, ds.name)
    return b


# ----------------------------------------------------------------------------- selection
def select_bs(block: FeatureBlock, r: int | None = None, groups: list[str] | None = None) -> np.ndarray:
    mask = np.ones(block.X.shape[1], dtype=bool)
    if r is not None:
        mask &= block.scale <= r
    if groups is not None:
        mask &= np.isin(block.group, groups)
    return block.X[:, mask]


def select_wl(block: FeatureBlock, h: int) -> sp.csr_matrix:
    X = block.X[:, np.flatnonzero(block.wl_iter <= h)].tocsr()
    norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
    norms[norms == 0] = 1.0
    return sp.diags(1.0 / norms) @ X  # per-graph l2 normalisation (no information across graphs)
