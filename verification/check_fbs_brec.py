"""BREC pairs separated by the fixed-length embedding f_BS used for classification (rank, summary statistics,
nuclear norm; bsgraph.bs.bs_descriptors with r_max=8), compared with the full invariants of Table 1.

    python verification/check_fbs_brec.py BREC/brec_v3.npy [results/expressivity_brec/verify_prl_claims.json]

brec_v3.npy comes from BREC_data_all.zip of the BREC repository (Wang and Zhang, 2024); pair i is formed by
graphs 64 i and 64 i + 1. Separation: some descriptor differs by more than 1e-6 relative, as in Table 1.
Separations by the nuclear norm alone beyond s = 6 are confirmed with exact power sums of B B^T modulo 10^6+3.
Writes verification/fbs_brec.json.
"""
import json
import os
import sys

import networkx as nx
import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from bsgraph.bs import bs_descriptors, incidence, signless_mod2  # noqa: E402
from bsgraph.data import Graph  # noqa: E402

P = 1_000_003
PARTS = {"Basic": (0, 60), "Regular": (60, 160), "Extension": (160, 260), "CFI": (260, 360),
         "4-Vertex": (360, 380), "Dist.Reg": (380, 400)}
GROUPS = {"stats": list(range(1, 25)), "rank": [0], "nuclear": [25], "all": list(range(26))}


def graph(b):
    G = nx.convert_node_labels_to_integers(nx.from_graph6_bytes(b))
    e = np.array(sorted(tuple(sorted(x)) for x in G.edges()), dtype=np.int64).reshape(-1, 2)
    return Graph(n=G.number_of_nodes(), edges=e)


def differ(a, b, cols, rows):
    x, y = a[np.ix_(rows, cols)], b[np.ix_(rows, cols)]
    return bool((np.abs(x - y) > 1e-6 * np.maximum(1.0, np.maximum(np.abs(x), np.abs(y)))).any())


def power_sums(B, K=6):
    def mul(A, C):
        return ((A // 1024) @ C % P * 1024 + (A % 1024) @ C) % P
    G = (B @ B.T) % P
    M, out = np.eye(len(G), dtype=np.int64), []
    for _ in range(K):
        M = mul(M, G)
        out.append(int(np.trace(M) % P))
    return out


def scale(g, s):
    Q, B = signless_mod2(g), incidence(g)
    for _ in range(s - 1):
        B = (np.asarray(Q @ B.astype(np.int32)) % 2).astype(np.uint8)
    return B.astype(np.int64)


def main():
    D = np.load(sys.argv[1], allow_pickle=True)
    pairs = [(graph(D[64 * i]), graph(D[64 * i + 1])) for i in range(400)]
    desc = Parallel(n_jobs=-1)(delayed(lambda p: [bs_descriptors(g, r_max=8)[0] for g in p])(p) for p in pairs)
    out = {}
    for name, rows in (("s<=6", list(range(6))), ("k=8", list(range(8)))):
        for grp, cols in GROUPS.items():
            out[f"{name} {grp}"] = [i for i in range(400) if differ(*desc[i], cols, rows)]
    extra = sorted(set(out["k=8 all"]) - set(out["s<=6 all"]))
    only_nuc = [i for i in extra if i not in out["k=8 stats"] and i not in out["k=8 rank"]]
    out["exact_confirmation"] = {}
    for i in only_nuc:
        g, h = pairs[i]
        out["exact_confirmation"][i] = [s for s in (7, 8) if power_sums(scale(g, s)) != power_sums(scale(h, s))]
    for k, v in out.items():
        if k != "exact_confirmation":
            print(f"{k:12s} {len(v):3d}", {p: sum(a <= i < b for i in v) for p, (a, b) in PARTS.items()})
    print("separated beyond s=6 only by the nuclear norm, exact power sums differ at:", out["exact_confirmation"])
    if len(sys.argv) > 2:
        ref = json.load(open(sys.argv[2]))
        for mine, theirs in (("stats", "degstr"), ("nuclear", "spectrum"), ("rank", "rank"), ("all", "any")):
            print(f"s<=6 {mine} = Table 1 {theirs}: {set(out['s<=6 ' + mine]) == set(ref[theirs])}")
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fbs_brec.json"), "w"))


if __name__ == "__main__":
    main()
