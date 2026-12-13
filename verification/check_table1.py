"""Independent check of the non-BREC rows of Table 1 of the PRL paper, all columns, including the
spectrum column and the EXP row, which the repository bsgraph does not yet compute.

The pairs are built as in bsgraph/expressivity.py (same networkx calls; the paper used networkx 3.7),
and EXP is read from GRAPHSAT.txt of github.com/ralphabb/GNN-RNI (graphs 2i and 2i+1 form pair i).
Invariants come from bs_verify/bsinv.py: BS_s over F_2 for s = 1..6, exact F_2-rank, exact degree, size
and strength multisets, and spectra of BS_s BS_s^T decided exactly (a power sum that differs modulo a
prime proves a separation; equal spectra are proved with certify_equal_spectra).
usage: python3 -I check_table1.py BSINV_DIR GRAPHSAT.txt
"""
import itertools
import sys
import time

import networkx as nx
import numpy as np

sys.path.insert(0, sys.argv[1])
import bsinv as bi  # noqa: E402

SMAX = 6
P = bi.PRIMES[:2]


# ---- pairs as in bsgraph/expressivity.py -------------------------------------------------------
def cayley_z4z4(gens):
    G = nx.Graph()
    els = [(a, b) for a in range(4) for b in range(4)]
    G.add_nodes_from(els)
    for a, b in els:
        for x, y in gens:
            G.add_edge((a, b), ((a + x) % 4, (b + y) % 4))
    return G


def cfi(base, twisted_edge=None):
    H = nx.Graph()
    for v in base:
        inc = [tuple(sorted(e)) for e in base.edges(v)]
        for e in inc:
            for i in (0, 1):
                H.add_node(("a", v, e, i))
        for k in range(0, len(inc) + 1, 2):
            for S in itertools.combinations(inc, k):
                for e in inc:
                    H.add_edge(("m", v, S), ("a", v, e, 1 if e in S else 0))
    tw = None if twisted_edge is None else tuple(sorted(twisted_edge))
    for u, v in base.edges():
        e = tuple(sorted((u, v)))
        for i in (0, 1):
            H.add_edge(("a", u, e, i), ("a", v, e, (1 - i) if e == tw else i))
    return H


def cubic_family(ns=(10, 12, 14, 16), per_n=40, seeds=400):
    out = []
    for n in ns:
        seen = []
        for seed in range(seeds):
            G = nx.random_regular_graph(3, n, seed=seed)
            if nx.is_connected(G) and not any(nx.is_isomorphic(G, H) for H in seen):
                seen.append(G)
            if len(seen) >= per_n:
                break
        out.append(seen)
    return out


def read_exp(path):
    tok = open(path).read().split()
    it = iter(tok)
    graphs = []
    for _ in range(int(next(it))):
        n, label = int(next(it)), int(next(it))
        G = nx.Graph()
        G.add_nodes_from(range(n))
        for v in range(n):
            next(it)                          # node label (not used: structure only)
            for _ in range(int(next(it))):
                G.add_edge(v, int(next(it)))
        graphs.append((G, label))
    return graphs


def to_ne(G):
    G = nx.convert_node_labels_to_integers(G, ordering="sorted") if all(isinstance(v, int) for v in G) \
        else nx.convert_node_labels_to_integers(G)
    return G.number_of_nodes(), sorted(tuple(sorted(e)) for e in G.edges())


# ---- tests -------------------------------------------------------------------------------------
def spectra_differ(G1, G2):
    for p in P:
        if bi.compare_power_sums(G1, G2, p, G1.shape[0]) is not None:
            return True
    ok = bi.certify_equal_spectra(G1, G2)
    assert ok, "neither a separation nor an equality certificate"
    return False


def evaluate(g, h):
    A1, A2 = bi.adjacency(*g), bi.adjacency(*h)
    r = {"1-WL": bi.wl1(A1, A2), "2-FWL": bi.fwl2(A1, A2),
         "triangles": sorted(nx.triangles(nx.from_numpy_array(A1)).values()) !=
                      sorted(nx.triangles(nx.from_numpy_array(A2)).values())}
    B1, B2 = bi.bs_sequence(*g, SMAX), bi.bs_sequence(*h, SMAX)
    deg = spec = rank = False
    for X, Y in zip(B1, B2):
        deg = deg or bi.degree_strength(X) != bi.degree_strength(Y)
        rank = rank or bi.rank_f2(X) != bi.rank_f2(Y)
        if not spec and X.shape == Y.shape:
            spec = spectra_differ(bi.gram(X), bi.gram(Y))
        elif X.shape != Y.shape:
            spec = True
    r.update({"BS deg./str.": deg, "BS spectrum": spec, "BS rank": rank, "BS (all)": deg or spec or rank})
    return r


fam = {}
fam["C6 vs 2C3"] = [(nx.cycle_graph(6), nx.disjoint_union(nx.cycle_graph(3), nx.cycle_graph(3)))]
cub = []
for f in cubic_family():
    cub.extend(itertools.combinations(f, 2))
fam["Random cubic"] = cub
fam["Shrikhande vs rook"] = [(cayley_z4z4([(1, 0), (3, 0), (0, 1), (0, 3), (1, 1), (3, 3)]),
                              nx.cartesian_product(nx.complete_graph(4), nx.complete_graph(4)))]
fam["CFI(K4), CFI(K3,3)"] = [(cfi(nx.complete_graph(4)), cfi(nx.complete_graph(4), (0, 1))),
                             (cfi(nx.complete_bipartite_graph(3, 3)), cfi(nx.complete_bipartite_graph(3, 3), (0, 3)))]
csls = [nx.circulant_graph(41, [1, R]) for R in (2, 3, 4, 5, 6, 9, 11, 12, 13, 16)]
fam["CSL"] = list(itertools.combinations(csls, 2))
exp = read_exp(sys.argv[2])
assert len(exp) == 1200 and all(exp[2 * i][1] != exp[2 * i + 1][1] for i in range(600)), "EXP pairing"
fam["EXP"] = [(exp[2 * i][0], exp[2 * i + 1][0]) for i in range(600)]

cols = ["1-WL", "2-FWL", "triangles", "BS deg./str.", "BS spectrum", "BS rank", "BS (all)"]
print(f"{'family':22s} {'pairs':>6s} " + " ".join(f"{c:>13s}" for c in cols))
for name, pairs in fam.items():
    t = time.time()
    tot = dict.fromkeys(cols, 0)
    for G, H in pairs:
        r = evaluate(to_ne(G), to_ne(H))
        for c in cols:
            tot[c] += bool(r[c])
    print(f"{name:22s} {len(pairs):6d} " + " ".join(f"{tot[c]:13d}" for c in cols) + f"   ({time.time()-t:.0f} s)",
          flush=True)
