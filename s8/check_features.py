"""Compare s8/features.py with the Embedding files of the original S8 pipeline, column by column.

    python s8/check_features.py --data data/TU --ref ORIGINAL_EMBEDDINGS_DIR [--datasets ...] [--graphs 40]

For each dataset, a sample of graphs (evenly spaced, always including the largest) is recomputed and compared
with the reference (relative and absolute tolerance 1e-6; NaN matches NaN).
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import S8_DATASETS, descriptors, load_tu  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/TU")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--datasets", default=S8_DATASETS)
    ap.add_argument("--graphs", type=int, default=40)
    a = ap.parse_args()
    total_bad = 0
    for name in a.datasets.split(","):
        path = os.path.join(a.ref, f"Embedding-{name}.csv")
        if not os.path.exists(path):
            print(f"{name}: no reference file"); continue
        ref = pd.read_csv(path)
        graphs = load_tu(a.data, name)
        assert len(graphs) == len(ref), (name, len(graphs), len(ref))
        node_set = sorted(set(np.concatenate([g["node_labels"] for g in graphs]).tolist())) if graphs[0]["node_labels"] is not None else None
        edge_set = (sorted(set(np.concatenate([g["edge_labels"] for g in graphs if len(g["edge_labels"])]).tolist()))
                    if graphs[0]["edge_labels"] is not None else None)
        sizes = np.array([g["n"] for g in graphs])
        idx = sorted(set(np.linspace(0, len(graphs) - 1, min(a.graphs, len(graphs))).astype(int)) | {int(sizes.argmax())})
        mine = pd.DataFrame([descriptors(graphs[i], (node_set, edge_set)) for i in idx])
        R = ref.iloc[idx].reset_index(drop=True)
        cols = [c for c in mine.columns if c in R.columns]
        bad = []
        for c in cols:
            x, y = mine[c].to_numpy(float), R[c].to_numpy(float)
            ok = np.isclose(x, y, rtol=1e-6, atol=1e-6) | (np.isnan(x) & np.isnan(y))
            if not ok.all():
                j = np.flatnonzero(~ok)[0]
                bad.append(f"{c} ({(~ok).sum()} graphs; graph {idx[j] + 1}: {x[j]:.6g} vs {y[j]:.6g})")
        missing = [c for c in R.columns if c not in mine.columns and c not in ("ID", "gr-Norm-Nuc")]
        total_bad += len(bad)
        print(f"{name}: {len(idx)} graphs, {len(cols)} columns, mismatches: {len(bad)}"
              + (f"; not computed: {missing}" if missing else ""), flush=True)
        for b in bad:
            print("    " + b)
    print("TOTAL columns with mismatches:", total_bad)


if __name__ == "__main__":
    main()
