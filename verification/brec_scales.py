"""BREC pairs separated by the fixed-length embedding f_BS with k = 1, ..., 8 scales (cumulative), for each group
of descriptors and in total (Supplementary Section S5).

    python verification/brec_scales.py BREC/brec_v3.npy

Writes verification/brec_scales.json.
"""
import json
import os
import sys

import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bsgraph.bs import bs_descriptors  # noqa: E402
from check_fbs_brec import GROUPS, PARTS, differ, graph  # noqa: E402

K = 8


def one(p):
    return [bs_descriptors(g, r_max=K)[0] for g in p]


def main():
    D = np.load(sys.argv[1], allow_pickle=True)
    pairs = [(graph(D[64 * i]), graph(D[64 * i + 1])) for i in range(400)]
    res = Parallel(n_jobs=-1)(delayed(one)(p) for p in pairs)
    out = {}
    for k in range(1, K + 1):
        out[k] = {grp: [i for i in range(400) if differ(*res[i], cols, list(range(k)))] for grp, cols in GROUPS.items()}
        print(f"k={k}: " + ", ".join(f"{g} {len(x)}" for g, x in out[k].items()),
              {p: sum(a <= i < c for i in out[k]["all"]) for p, (a, c) in PARTS.items()})
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "brec_scales.json"), "w"))


if __name__ == "__main__":
    main()
