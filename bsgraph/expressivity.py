"""Expressivity experiments (Table 1 of the paper).

Pair sets
---------
* ``c6_2c3``    C6 vs. two disjoint triangles
* ``cubic``     random connected cubic graphs, all pairs (all 1-WL-equivalent)
* ``srg``       Shrikhande vs. 4x4 rook's graph, SRG(16,6,2,2)
* ``cfi_k4``, ``cfi_k33``  Cai-Fuerer-Immerman pairs over K4 and K3,3
* ``csl``       circular skip-link graphs C(41,{1,R}), one per class, all pairs
* ``brec``      BREC (Wang & Zhang), 400 pairs + 400 reliability pairs, read
                from ``brec_v3.npy`` (graph6 strings; no pickle)

Tests
-----
``1wl``, ``2fwl``, ``triangles`` (multiset of T(v)), ``bs_deg`` (multisets of
r_s and c_s, s <= r), ``bs_rank`` (F2-rank per scale), ``bs`` (both), ``tau``.
For invariants, "distinguishes" means the signatures differ. On the BREC
reliability pairs (isomorphic copies) a correct invariant must never differ.
"""
from __future__ import annotations

import itertools
import time

import networkx as nx
import numpy as np

from .bs import bs_sequence, rank_f2
from .data import Graph, graph_from_networkx
from .graphfeat import tau
from .wltests import fwl2_distinguishes, wl1_distinguishes

BREC_PARTS = {"Basic": (0, 60), "Regular": (60, 160), "Extension": (160, 260), "CFI": (260, 360),
              "4-Vertex_Condition": (360, 380), "Distance_Regular": (380, 400)}
BREC_RELABEL = 32


# ----------------------------------------------------------------------------- constructions
def cayley_z4z4(gens) -> nx.Graph:
    G = nx.Graph()
    els = [(a, b) for a in range(4) for b in range(4)]
    G.add_nodes_from(els)
    for a, b in els:
        for x, y in gens:
            G.add_edge((a, b), ((a + x) % 4, (b + y) % 4))
    return G


def shrikhande() -> nx.Graph:
    return cayley_z4z4([(1, 0), (3, 0), (0, 1), (0, 3), (1, 1), (3, 3)])


def rook4() -> nx.Graph:
    return nx.cartesian_product(nx.complete_graph(4), nx.complete_graph(4))


def cfi(base: nx.Graph, twisted_edge=None) -> nx.Graph:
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


def csl(n: int = 41, R: int = 2) -> nx.Graph:
    return nx.circulant_graph(n, [1, R])


def cubic_family(ns=(10, 12, 14, 16), per_n: int = 40, seeds: int = 400) -> list[nx.Graph]:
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


def builtin_pairs() -> dict[str, list[tuple[Graph, Graph]]]:
    g = graph_from_networkx
    pairs = {
        "c6_2c3": [(g(nx.cycle_graph(6)), g(nx.disjoint_union(nx.cycle_graph(3), nx.cycle_graph(3))))],
        "srg": [(g(shrikhande()), g(rook4()))],
        "cfi_k4": [(g(cfi(nx.complete_graph(4))), g(cfi(nx.complete_graph(4), (0, 1))))],
        "cfi_k33": [(g(cfi(nx.complete_bipartite_graph(3, 3))), g(cfi(nx.complete_bipartite_graph(3, 3), (0, 3))))],
    }
    cub = []
    for fam in cubic_family():
        gs = [g(x) for x in fam]
        cub.extend(itertools.combinations(gs, 2))
    pairs["cubic"] = cub
    csls = [g(csl(41, R)) for R in (2, 3, 4, 5, 6, 9, 11, 12, 13, 16)]
    pairs["csl"] = list(itertools.combinations(csls, 2))
    return pairs


def load_brec(path: str) -> tuple[dict[str, list[tuple[Graph, Graph]]], list[tuple[Graph, Graph]]]:
    """Pairs per BREC category and the 400 reliability (isomorphic) pairs.

    Layout of brec_v3.npy: for pair id, entries [64*id, 64*id+64) alternate the
    two graphs (32 relabellings each), so the pair is (2k, 2k+1) inside the block.
    """
    data = np.load(path, allow_pickle=False)
    g = lambda i: graph_from_networkx(nx.from_graph6_bytes(bytes(data[i])))
    block = 2 * BREC_RELABEL
    parts = {name: [(g(i * block), g(i * block + 1)) for i in range(a, b)] for name, (a, b) in BREC_PARTS.items()}
    reliability = [(g(i * block), g(i * block + 1)) for i in range(400, 800)]
    return parts, reliability


# ----------------------------------------------------------------------------- signatures
def sig_triangles(g: Graph):
    return tuple(sorted(nx.triangles(g.to_networkx()).values()))


def sig_bs(g: Graph, r: int, deg: bool = True, rank: bool = True):
    out = []
    for B in bs_sequence(g, r):
        item = []
        if deg:
            item += [tuple(sorted(B.sum(axis=1).tolist())), tuple(sorted(B.sum(axis=0).tolist()))]
        if rank:
            item.append(rank_f2(B))
        out.append(tuple(item))
    return tuple(out)


def sig_tau(g: Graph):
    return tuple(np.round(tau(g), 9).tolist())


def distinguishes(test: str, G: Graph, H: Graph, r: int, fwl_max_n: int) -> bool | None:
    if test == "1wl":
        return wl1_distinguishes(G, H)
    if test == "2fwl":
        return None if max(G.n, H.n) > fwl_max_n else fwl2_distinguishes(G, H)
    if test == "triangles":
        return sig_triangles(G) != sig_triangles(H)
    if test == "bs":
        return sig_bs(G, r) != sig_bs(H, r)
    if test == "bs_deg":
        return sig_bs(G, r, rank=False) != sig_bs(H, r, rank=False)
    if test == "bs_rank":
        return sig_bs(G, r, deg=False) != sig_bs(H, r, deg=False)
    if test == "tau":
        return sig_tau(G) != sig_tau(H)
    raise ValueError(test)


def evaluate_pairs(pairs: list[tuple[Graph, Graph]], tests: list[str], r: int = 6, fwl_max_n: int = 64) -> dict:
    res = {}
    for t in tests:
        t0 = time.perf_counter()
        vals = [distinguishes(t, G, H, r, fwl_max_n) for G, H in pairs]
        done = [v for v in vals if v is not None]
        res[t] = {"distinguished": int(sum(done)), "evaluated": len(done), "total": len(pairs),
                  "ids": [i for i, v in enumerate(vals) if v], "not_computed": [i for i, v in enumerate(vals) if v is None],
                  "seconds": time.perf_counter() - t0}
    if "2fwl" in res:
        # Proposition 4: degree/strength/spectrum descriptors never separate 2-FWL-equivalent graphs
        fwl_no = set(range(len(pairs))) - set(res["2fwl"]["ids"]) - set(res["2fwl"]["not_computed"])
        for t in ("bs", "bs_deg", "bs_rank", "triangles"):
            if t in res:
                res[t]["beyond_2fwl"] = sorted(fwl_no & set(res[t]["ids"]))
    return res
