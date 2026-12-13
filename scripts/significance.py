"""Paired tests of Section 7 (Results): two-sided Wilcoxon signed-rank tests over the ten outer folds,
for each dataset, with Holm correction across the datasets of each comparison.

    python scripts/significance.py [--folds work/tables/all_folds.csv] [--alpha 0.05]
                                   [--svm-folds work/tables_svm/all_folds.csv]

The SVM-only runs (configs/svm_only.yaml, written by `python -m bsgraph tables --config
configs/svm_only.yaml`) are read from --svm-folds, renamed bs_svm and bs_tau_svm, and compared with the WL subtree features, which use the same SVMs.

For each comparison A vs. B it prints the datasets where the mean of A is higher and lower, and the
significant wins and losses of A after correction.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

COMPARISONS = [
    # (A, B, datasets: None = every dataset where both exist)
    ("bs_tau", "wl", None),
    ("bs_tau", "deg_hist", None),
    ("bs_tau", "ldp", None),
    ("bs_tau", "netlsd", None),
    ("bs", "bs_tau", None),
    ("tau", "bs_tau", None),
    ("wl_bs_tau", "wl", None),
    ("bs", "bs_r1", None),
    ("bs", "bs_real", None),
    ("bs", "bs_rank", None),
    ("bs", "bs_deg", None),
    ("bs", "bs_spec", None),
    ("bs_tau_svm", "wl", None),
    ("bs_svm", "wl", None),
    ("bs_tau_svm", "bs_tau", None),
]


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    adj = np.empty_like(p)
    m = len(p)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (m - k) * p[i])
        adj[i] = min(1.0, running)
    return adj


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--folds", default="work/tables/all_folds.csv")
    ap.add_argument("--metric", default="acc")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--svm-folds", default="work/tables_svm/all_folds.csv")
    a = ap.parse_args()
    df = pd.read_csv(a.folds)
    if os.path.exists(a.svm_folds):
        svm = pd.read_csv(a.svm_folds)
        svm["variant"] = svm["variant"] + "_svm"
        df = pd.concat([df, svm], ignore_index=True)
    for A, B, only in COMPARISONS:
        rows = []
        dsets = only or sorted(set(df[df.variant == A].dataset) & set(df[df.variant == B].dataset))
        for ds in dsets:
            x = df[(df.dataset == ds) & (df.variant == A)].sort_values("fold")[a.metric].to_numpy()
            y = df[(df.dataset == ds) & (df.variant == B)].sort_values("fold")[a.metric].to_numpy()
            if len(x) != 10 or len(y) != 10:
                continue
            d = x - y
            p = 1.0 if np.allclose(d, 0) else wilcoxon(x, y).pvalue
            rows.append((ds, float(np.mean(d)) * 100, p))
        if not rows:
            continue
        p_adj = holm(np.array([r[2] for r in rows]))
        higher = [r[0] for r in rows if r[1] > 0]
        lower = [r[0] for r in rows if r[1] < 0]
        wins = [r[0] for r, q in zip(rows, p_adj) if q < a.alpha and r[1] > 0]
        losses = [r[0] for r, q in zip(rows, p_adj) if q < a.alpha and r[1] < 0]
        print(f"{A} vs {B} ({len(rows)} datasets): higher on {len(higher)}, lower on {len(lower)}; "
              f"significant wins {len(wins)} {wins}, losses {len(losses)} {losses}")


if __name__ == "__main__":
    main()
