import os

import numpy as np

from bsgraph.data import Graph, GraphDataset, load_tu
from bsgraph.features import compute_family
from bsgraph.protocol import make_splits, run_variant, validate_splits
from bsgraph.sanity import index_correlation, invariance, label_blocks
from bsgraph.variants import FeatureProvider


def write_tu(tmp, name, graphs, labels, node_labels=True):
    d = os.path.join(tmp, name)
    os.makedirs(d)
    A, gi, nl = [], [], []
    off = 0
    for k, (n, edges) in enumerate(graphs):
        for u, v in edges:
            A += [(u + off + 1, v + off + 1), (v + off + 1, u + off + 1)]
        gi += [k + 1] * n
        nl += [(i % 3) for i in range(n)]
        off += n
    with open(os.path.join(d, f"{name}_A.txt"), "w") as f:
        f.write("\n".join(f"{a}, {b}" for a, b in A))
    with open(os.path.join(d, f"{name}_graph_indicator.txt"), "w") as f:
        f.write("\n".join(map(str, gi)))
    with open(os.path.join(d, f"{name}_graph_labels.txt"), "w") as f:
        f.write("\n".join(map(str, labels)))
    if node_labels:
        with open(os.path.join(d, f"{name}_node_labels.txt"), "w") as f:
            f.write("\n".join(map(str, nl)))


def test_tu_loader_uses_local_indices(tmp_path):
    graphs = [(3, [(0, 1), (1, 2)]), (4, [(0, 1), (1, 2), (2, 3), (3, 0)]), (2, [(0, 1)])]
    write_tu(str(tmp_path), "TOY", graphs, [1, -1, 1])
    ds = load_tu(str(tmp_path), "TOY")
    assert [g.n for g in ds.graphs] == [3, 4, 2]
    assert ds.graphs[1].edges.max() == 3          # local, not global (would be 6)
    assert ds.y.tolist() == [1, 0, 1]
    assert ds.has_node_labels


def toy_dataset(n_graphs=120, seed=0, sorted_labels=True):
    """Two classes that differ in triangle density; labels stored in class blocks."""
    import networkx as nx
    from bsgraph.data import graph_from_networkx
    rng = np.random.default_rng(seed)
    gs, y = [], []
    for k in range(n_graphs):
        c = int(k >= n_graphs // 2) if sorted_labels else int(rng.integers(2))
        n = int(rng.integers(12, 20))
        G = nx.powerlaw_cluster_graph(n, 2, 0.9 if c else 0.0, seed=int(rng.integers(1e9)))
        gs.append(graph_from_networkx(G)); y.append(c)
    return GraphDataset("TOY", gs, np.array(y))


def test_splits_are_valid():
    y = np.array([0] * 30 + [1] * 20)
    s = make_splits(y)
    validate_splits(s, len(y))


def test_nested_protocol_learns_and_permutation_is_at_chance():
    ds = toy_dataset()
    cfg = {"r_max": 3}
    blocks = {"bs": compute_family(ds, "bs", cfg), "tau": compute_family(ds, "tau", cfg)}
    prov = FeatureProvider("bs_tau", blocks)
    splits = make_splits(ds.y)
    ev = {"trials": 5, "n_refits": 1, "classifiers": ["rf", "svm_rbf"]}
    res = run_variant(prov, ds.y, splits, list(range(10)), ev, out_dir=None)
    acc = np.mean([r["test_acc"] for r in res])
    assert acc > 0.75
    rng = np.random.default_rng(1)
    res_p = run_variant(prov, rng.permutation(ds.y), splits, list(range(10)), ev, out_dir=None)
    assert np.mean([r["test_acc"] for r in res_p]) < 0.68


def test_sanity_detects_position_leak():
    ds = toy_dataset()
    assert label_blocks(ds)["class_blocks"]
    leak = np.arange(len(ds), dtype=float)[:, None]         # an "ID" column
    assert index_correlation(leak, ["ID"])["max_abs_spearman"] > 0.99
    blocks = compute_family(ds, "bs", {"r_max": 3})
    assert index_correlation(blocks.X, blocks.names)["max_abs_spearman"] < 0.95
    inv = invariance(ds, ["bs", "tau"], {"r_max": 3}, n_sample=30)
    assert all(v["ok"] for v in inv.values())
