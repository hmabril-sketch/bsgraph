import itertools

import networkx as nx
import numpy as np
import pytest

from bsgraph.bs import (bs_descriptors, bs_sequence, describe, incidence, rank_f2, signless_mod2)
from bsgraph.data import Graph, graph_from_networkx
from bsgraph.expressivity import rook4, shrikhande


def rand_graph(n, p, seed):
    return graph_from_networkx(nx.gnp_random_graph(n, p, seed=seed))


def rank_f2_reference(B):
    rows = [int("".join(map(str, r[::-1])), 2) if r.size else 0 for r in (B % 2)]
    basis = []
    for x in rows:
        for b in basis:
            x = min(x, x ^ b)
        if x:
            basis.append(x)
            basis.sort(reverse=True)
    return len(basis)


@pytest.mark.parametrize("seed", range(20))
def test_rank_f2_matches_reference(seed):
    rng = np.random.default_rng(seed)
    n, m = rng.integers(1, 40, size=2)
    B = (rng.random((n, m)) < rng.uniform(0.05, 0.6)).astype(np.uint8)
    assert rank_f2(B) == rank_f2_reference(B)


def test_rank_of_incidence_is_n_minus_components():
    for seed in range(10):
        g = rand_graph(25, 0.08, seed)
        c = nx.number_connected_components(g.to_networkx())
        assert rank_f2(incidence(g)) == g.n - c


def test_signless_form():
    g = rand_graph(15, 0.3, 1)
    M = incidence(g).astype(int)
    A = nx.to_numpy_array(g.to_networkx(), nodelist=range(g.n)).astype(int)
    assert np.array_equal(M @ M.T, np.diag(A.sum(1)) + A)
    seq = bs_sequence(g, 4)
    Q = signless_mod2(g).toarray()
    for s in range(1, 4):
        assert np.array_equal(seq[s], (np.linalg.matrix_power(Q, s) @ M) % 2)


@pytest.mark.parametrize("seed", range(10))
def test_equivariance_and_invariance(seed):
    rng = np.random.default_rng(seed)
    g = rand_graph(18, 0.25, seed)
    P = rng.permutation(g.n)
    e = P[g.edges]
    e = np.sort(e, axis=1)[rng.permutation(g.m)]
    h = Graph(g.n, e)
    # equivariance of the matrices: compare as sets of (vertex, edge) incidences after relabelling
    for Bg, Bh in zip(bs_sequence(g, 5), bs_sequence(h, 5)):
        assert sorted(Bg.sum(0).tolist()) == sorted(Bh.sum(0).tolist())
        assert sorted(Bg.sum(1).tolist()) == sorted(Bh.sum(1).tolist())
        assert rank_f2(Bg) == rank_f2(Bh)
    dg, _ = bs_descriptors(g, 6)
    dh, _ = bs_descriptors(h, 6)
    assert np.allclose(dg, dh, equal_nan=True)


@pytest.mark.parametrize("seed", range(30))
def test_triangle_formulas(seed):
    rng = np.random.default_rng(seed)
    G = nx.gnp_random_graph(int(rng.integers(5, 25)), float(rng.uniform(0.1, 0.6)), seed=seed)
    g = graph_from_networkx(G)
    if g.m == 0:
        return
    B2 = bs_sequence(g, 2)[1]
    deg = dict(G.degree())
    for j, (a, b) in enumerate(g.edges.tolist()):
        t = len(set(G[a]) & set(G[b]))
        assert B2[:, j].sum() == (deg[a] + 1) % 2 + (deg[b] + 1) % 2 + deg[a] + deg[b] - 2 - 2 * t
    for v in range(g.n):
        pred = deg[v] * ((deg[v] + 1) % 2) + sum(deg[u] - 1 for u in G[v]) - 2 * nx.triangles(G, v)
        assert B2[v].sum() == pred
    tri = sum(nx.triangles(G).values()) / 3
    total = sum(d * ((d + 1) % 2) for d in deg.values()) + sum(d * (d - 1) for d in deg.values()) - 6 * tri
    assert B2.sum() == total


def test_srg_vanishes_after_two_scales():
    for G in (shrikhande(), rook4()):
        seq = bs_sequence(graph_from_networkx(G), 5)
        assert seq[1].any()
        assert all(not B.any() for B in seq[2:])


@pytest.mark.parametrize("seed", range(10))
def test_periodicity_bound_and_fill(seed):
    g = rand_graph(12, 0.3, seed)
    d, meta = bs_descriptors(g, r_max=8, s_cap=64)
    assert meta["s0"] is not None and meta["s0"] <= g.n + 1
    full = [describe(B) for B in bs_sequence(g, 8)]
    assert np.allclose(d, np.vstack(full), equal_nan=True)


def test_c6_vs_two_triangles():
    a = graph_from_networkx(nx.cycle_graph(6))
    b = graph_from_networkx(nx.disjoint_union(nx.cycle_graph(3), nx.cycle_graph(3)))
    assert bs_sequence(a, 2)[1].sum(1).tolist() == [4] * 6
    assert bs_sequence(b, 2)[1].sum(1).tolist() == [2] * 6
    assert rank_f2(incidence(a)) == 5 and rank_f2(incidence(b)) == 4


def test_empty_graph():
    g = Graph(4, np.zeros((0, 2), dtype=np.int64))
    d, meta = bs_descriptors(g, r_max=3)
    assert d.shape == (3, 26) and meta["zero"]
