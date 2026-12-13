"""Dataset loading.

Two formats are supported:

* ``tu``  -- the raw TU format (``NAME_A.txt``, ``NAME_graph_indicator.txt``,
  ``NAME_graph_labels.txt`` and, optionally, ``NAME_node_labels.txt``). This is
  the format used by the published splits of Errica et al. (2020); graph ``i``
  is the ``i``-th graph in the TU files.
* ``gin`` -- the single text file distributed with the GIN repository
  (``NAME/NAME.txt``). Only meant for quick local tests: graph order and
  preprocessing may differ from the TU originals.

Every graph is stored with *local* vertex indices ``0..n-1``. Global TU node
identifiers never leave this module: sizing a matrix with a global identifier
leaks the position of the graph in the file, and TU files are often stored in
class blocks (see ``bsgraph.sanity``).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import networkx as nx
import numpy as np
import pandas as pd


@dataclass
class Graph:
    n: int
    edges: np.ndarray  # (m, 2) int64, u < v, unique, no self-loops
    node_labels: np.ndarray | None = None

    @property
    def m(self) -> int:
        return int(self.edges.shape[0])

    def to_networkx(self) -> nx.Graph:
        G = nx.Graph()
        G.add_nodes_from(range(self.n))
        G.add_edges_from(map(tuple, self.edges.tolist()))
        return G

    def degrees(self) -> np.ndarray:
        d = np.zeros(self.n, dtype=np.int64)
        if self.m:
            np.add.at(d, self.edges[:, 0], 1)
            np.add.at(d, self.edges[:, 1], 1)
        return d


@dataclass
class GraphDataset:
    name: str
    graphs: list[Graph]
    y: np.ndarray
    source: str = ""
    class_names: list = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.graphs)

    @property
    def has_node_labels(self) -> bool:
        return all(g.node_labels is not None for g in self.graphs)

    def label_runs(self) -> list[tuple[int, int]]:
        """Runs of identical consecutive labels in file order: [(label, length), ...]."""
        runs: list[tuple[int, int]] = []
        for lab in self.y.tolist():
            if runs and runs[-1][0] == lab:
                runs[-1] = (lab, runs[-1][1] + 1)
            else:
                runs.append((lab, 1))
        return runs


def clean_edges(edges: np.ndarray, n: int) -> np.ndarray:
    """Undirected, sorted, unique, no self-loops; checks the local index range."""
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    if edges.size and (edges.min() < 0 or edges.max() >= n):
        raise ValueError(f"edge index outside 0..{n - 1}: local indices expected")
    edges = edges[edges[:, 0] != edges[:, 1]]
    edges = np.sort(edges, axis=1)
    if edges.size:
        edges = np.unique(edges, axis=0)
    return edges.reshape(-1, 2)


def graph_from_networkx(G: nx.Graph) -> Graph:
    G = nx.convert_node_labels_to_integers(G)
    return Graph(n=G.number_of_nodes(), edges=clean_edges(np.array(list(G.edges()), dtype=np.int64).reshape(-1, 2), G.number_of_nodes()))


def _read_ints(path: str, ncols: int = 1) -> np.ndarray:
    df = pd.read_csv(path, header=None, sep=",", skipinitialspace=True)
    arr = df.to_numpy()
    if ncols == 1:
        arr = arr[:, 0]
    return arr.astype(np.int64)


def _tu_file(root: str, name: str, suffix: str) -> str | None:
    for base in (os.path.join(root, name), root):
        p = os.path.join(base, f"{name}_{suffix}.txt")
        if os.path.exists(p):
            return p
    return None


def load_tu(root: str, name: str) -> GraphDataset:
    a_path = _tu_file(root, name, "A")
    if a_path is None:
        raise FileNotFoundError(f"{name}_A.txt not found under {root} or {root}/{name}")
    gi = _read_ints(_tu_file(root, name, "graph_indicator"))  # 1-based graph id per node
    raw_labels = _read_ints(_tu_file(root, name, "graph_labels"))
    A = _read_ints(a_path, ncols=2) - 1  # 0-based global node ids
    nl_path = _tu_file(root, name, "node_labels")
    node_labels = _read_ints(nl_path) if nl_path else None

    n_graphs = int(gi.max())
    if len(raw_labels) != n_graphs:
        raise ValueError("graph_labels and graph_indicator disagree on the number of graphs")
    if np.any(np.diff(gi) < 0):
        raise ValueError("graph_indicator is not sorted; unsupported TU layout")
    counts = np.bincount(gi, minlength=n_graphs + 1)[1:]
    offsets = np.concatenate([[0], np.cumsum(counts)[:-1]])

    g_src, g_dst = gi[A[:, 0]], gi[A[:, 1]]
    if np.any(g_src != g_dst):
        raise ValueError("edge between different graphs")
    order = np.argsort(g_src, kind="stable")
    A, g_src = A[order], g_src[order]
    bounds = np.searchsorted(g_src, np.arange(1, n_graphs + 2))

    classes = sorted(set(raw_labels.tolist()))
    remap = {c: i for i, c in enumerate(classes)}
    y = np.array([remap[c] for c in raw_labels.tolist()], dtype=np.int64)

    graphs = []
    for g in range(n_graphs):
        n = int(counts[g])
        local = A[bounds[g]:bounds[g + 1]] - offsets[g]
        nl = None
        if node_labels is not None:
            nl = node_labels[offsets[g]:offsets[g] + n].copy()
        graphs.append(Graph(n=n, edges=clean_edges(local, n), node_labels=nl))
    return GraphDataset(name=name, graphs=graphs, y=y, source=f"tu:{a_path}", class_names=classes)


def load_gin(root: str, name: str) -> GraphDataset:
    path = os.path.join(root, name, f"{name}.txt")
    graphs, raw = [], []
    with open(path) as f:
        n_graphs = int(f.readline())
        for _ in range(n_graphs):
            n, lab = map(int, f.readline().split())
            edges, tags = [], []
            for i in range(n):
                row = list(map(int, f.readline().split()))
                tags.append(row[0])
                for j in row[2:2 + row[1]]:
                    edges.append((i, j))
            graphs.append(Graph(n=n, edges=clean_edges(np.array(edges, dtype=np.int64).reshape(-1, 2), n),
                                node_labels=np.array(tags, dtype=np.int64)))
            raw.append(lab)
    classes = sorted(set(raw))
    remap = {c: i for i, c in enumerate(classes)}
    return GraphDataset(name=name, graphs=graphs, y=np.array([remap[c] for c in raw]), source=f"gin:{path}",
                        class_names=classes)


def load_dataset(name: str, root: str, fmt: str = "tu") -> GraphDataset:
    if fmt == "tu":
        return load_tu(root, name)
    if fmt == "gin":
        return load_gin(root, name)
    raise ValueError(f"unknown format {fmt!r}")
