"""Experimental variants: which feature families, what is tuned, which classifiers.

``kind``:
  dense   -> imputer + standard scaler + one of the dense classifiers
  sparse  -> linear or RBF SVM on l2-normalised WL counts
  hybrid  -> WL counts + standardised dense block (BS and tau), SVM

Rows of Table 3 / Table 4 of the paper map to these keys (see ``PAPER_LABELS``).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .features import FeatureBlock, select_bs, select_wl

DENSE_CLASSIFIERS = ["dt", "rf", "gb", "svm_lin", "svm_rbf", "mlp"]
SPARSE_CLASSIFIERS = ["svm_lin", "svm_rbf"]

VARIANTS: dict[str, dict] = {
    # main comparison (Table 3)
    "deg_hist":  {"families": ["deg_hist"], "kind": "dense"},
    "ldp":       {"families": ["ldp"], "kind": "dense"},
    "netlsd":    {"families": ["netlsd"], "kind": "dense"},
    "wl":        {"families": ["wl"], "kind": "sparse", "select_h": True},
    "wl_labels": {"families": ["wl_labels"], "kind": "sparse", "select_h": True},
    "tau":       {"families": ["tau"], "kind": "dense"},
    "bs":        {"families": ["bs"], "kind": "dense", "select_r": True},
    "bs_tau":    {"families": ["bs", "tau"], "kind": "dense", "select_r": True},
    "wl_bs_tau": {"families": ["wl", "bs", "tau"], "kind": "hybrid", "select_r": True, "select_h": True},
    # ablations (Table 4)
    "bs_r1":     {"families": ["bs"], "kind": "dense", "fixed_r": 1},
    "bs_real":   {"families": ["bs_real"], "kind": "dense", "select_r": True},
    "bs_rank":   {"families": ["bs"], "kind": "dense", "select_r": True, "groups": ["rank"]},
    "bs_deg":    {"families": ["bs"], "kind": "dense", "select_r": True, "groups": ["deg", "strength"]},
    "bs_spec":   {"families": ["bs"], "kind": "dense", "select_r": True, "groups": ["spec"]},
}

PAPER_LABELS = {
    "deg_hist": "Degree histogram",
    "ldp": "LDP~\\cite{cai2018ldp}",
    "netlsd": "NetLSD~\\cite{tsitsulin2018netlsd}",
    "wl": "WL subtree, no labels",
    "wl_labels": "WL subtree, labels",
    "tau": "$\\tau(G)$ only",
    "bs": "$f_{\\mathrm{BS}}$",
    "bs_tau": "$f_{\\mathrm{BS}}\\oplus\\tau$",
    "wl_bs_tau": "$f_{\\mathrm{WL}\\oplus\\mathrm{BS}}$",
    "bs_r1": "$f_{\\mathrm{BS}}$, $k=1$ (no scales)",
    "bs_real": "$Q^{s-1}M$ over $\\mathbb{R}$ (no mod 2)",
    "bs_rank": "Rank only",
    "bs_deg": "Degrees and strengths only",
    "bs_spec": "Nuclear norm only",
}
MAIN_VARIANTS = ["deg_hist", "ldp", "netlsd", "wl", "wl_labels", "tau", "bs", "bs_tau", "wl_bs_tau"]
ABLATION_VARIANTS = ["bs", "bs_r1", "bs_real", "bs_rank", "bs_deg", "bs_spec"]


class FeatureProvider:
    """Builds the design matrix of a variant for given (r, h); results are memoised."""

    def __init__(self, variant: str, blocks: dict[str, FeatureBlock]):
        self.variant = variant
        self.spec = VARIANTS[variant]
        self.blocks = blocks
        self._cache: dict = {}

    @property
    def kind(self) -> str:
        return self.spec["kind"]

    def r_max(self) -> int:
        for fam in ("bs", "bs_real"):
            if fam in self.blocks:
                return int(self.blocks[fam].scale.max())
        return 0

    def h_max(self) -> int:
        for fam in ("wl", "wl_labels"):
            if fam in self.blocks:
                return int(self.blocks[fam].wl_iter.max())
        return 0

    def build(self, r: int | None = None, h: int | None = None):
        """Returns (X, n_dense). For hybrid, the first n_dense columns are the dense block."""
        if "fixed_r" in self.spec:
            r = self.spec["fixed_r"]
        key = (r, h)
        if key in self._cache:
            return self._cache[key]
        dense_parts, wl_part = [], None
        for fam in self.spec["families"]:
            b = self.blocks[fam]
            if fam in ("bs", "bs_real"):
                dense_parts.append(select_bs(b, r=r, groups=self.spec.get("groups")))
            elif fam in ("wl", "wl_labels"):
                wl_part = select_wl(b, h)
            else:
                dense_parts.append(b.X)
        if self.kind == "dense":
            out = (np.hstack(dense_parts).astype(np.float64), None)
        elif self.kind == "sparse":
            out = (wl_part, None)
        else:
            D = np.hstack(dense_parts).astype(np.float64)
            # explicit NaNs survive in CSR and are imputed inside the pipeline (BlockStandardizer)
            out = (sp.hstack([sp.csr_matrix(D), wl_part]).tocsr(), D.shape[1])
        self._cache[key] = out
        return out
