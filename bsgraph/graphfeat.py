"""Graph-level descriptors tau(G) computed on G itself."""
from __future__ import annotations

import networkx as nx
import numpy as np

from .data import Graph

TAU_NAMES = ["n", "m", "density", "avg_clustering", "cycle_rank", "triangles", "max_cliques"]


def count_maximal_cliques(G: nx.Graph, cap: int) -> float:
    k = 0
    for _ in nx.find_cliques(G):
        k += 1
        if k >= cap:
            return float(cap)
    return float(k)


def tau(g: Graph, clique_cap: int = 1_000_000) -> np.ndarray:
    G = g.to_networkx()
    n, m = g.n, g.m
    c = nx.number_connected_components(G) if n else 0
    tri = sum(nx.triangles(G).values()) / 3 if n else 0
    clus = nx.average_clustering(G) if n else 0.0
    cliques = count_maximal_cliques(G, clique_cap) if n else 0.0
    return np.array([n, m, m / max(n, 1), clus, m - n + c, tri, cliques], dtype=np.float64)
