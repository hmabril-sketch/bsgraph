"""(a) The F_2-rank pairs that 2-FWL does not separate, and the scale where the ranks differ;
(b) exact confirmation of spectral separations with integer traces tr((B B^T)^j), j <= 8, s <= 6.

    python results/expressivity_brec/verify_prl_claims2.py BREC/brec_v3.npy

Needs verify_prl_claims.json (from verify_prl_claims.py). 2-FWL is the exact implementation of
verification/bsinv.py."""
import json
import os
import sys
import numpy as np
import networkx as nx
from verify_prl_claims import scales, rank2, OFFSET, result_path, brec, graph

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "verification"))
from bsinv import fwl2  # noqa: E402


def fwl2_checked(G, H):
    A = nx.to_numpy_array(G, dtype=np.int64, nodelist=range(G.number_of_nodes()))
    B = nx.to_numpy_array(H, dtype=np.int64, nodelist=range(H.number_of_nodes()))
    return (fwl2(A, B),)

res = json.load(open(result_path("verify_prl_claims.json")))
inv = {OFFSET[c] + i: (c, i) for c, p in brec().items() for i in range(len(p))}
data = brec()
print("(a) F2-rank pairs not separated by 2-FWL")
for g in res["rank"]:
    c, i = inv[g]; G, H = (graph(x) for x in data[c][i])
    sep = fwl2_checked(G, H)[0]
    if not sep:
        ra = [rank2(B) for B in scales(G)]; rb = [rank2(B) for B in scales(H)]
        s = next(k + 1 for k in range(6) if ra[k] != rb[k])
        print(" global", g, c, i, "ranks differ first at s =", s, ra, rb)
def traces(B):
    A = (B @ B.T).astype(object); P = A.copy(); out = []
    for j in range(1, 9):
        out.append(int(np.trace(P))); P = P.dot(A)
    return out
print("(b) spectral separations confirmed with exact integer traces")
bad = []
for g in res["spectrum"]:
    c, i = inv[g]; G, H = (graph(x) for x in data[c][i])
    ok = any(traces(a) != traces(b) for a, b in zip(scales(G), scales(H)))
    if not ok: bad.append(g)
print(" spectrum pairs:", len(res["spectrum"]), "not confirmed by traces j<=8:", bad)
