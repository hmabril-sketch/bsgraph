"""Independent re-computation of the BREC rows of Table 1.

usage: python3 -I verify_brec.py /path/to/brec_v3.npy OUTDIR [--workers 2]

brec_v3.npy (from BREC_data_all.zip in github.com/GraphPKU/BREC) is a fixed-width
byte array of 51,200 graph6 strings; it is read with allow_pickle=False.
Pair i (0-based) is graphs 64 i (G) and 64 i + 1 (H); its reliability pair is
64 (i + 400) and 64 (i + 400) + 1 (two relabelled copies of G).
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bsinv as bi  # noqa: E402

SMAX = 6
P_SEP = bi.PRIMES[:2]          # two primes < 2^20 for spectral decisions
PARTS = [("Basic", 0, 60), ("Simple regular", 60, 110), ("Strongly regular", 110, 160),
         ("Extension", 160, 260), ("CFI", 260, 360), ("4-vertex condition", 360, 380),
         ("Distance-regular", 380, 400)]


def part_of(i):
    for name, a, b in PARTS:
        if a <= i < b:
            return name


def bs_compare(g, h, full_spectrum=True):
    """Per-scale comparison of the BS descriptors of graphs g, h = (n, edges)."""
    Bg, Bh = bi.bs_sequence(*g, SMAX), bi.bs_sequence(*h, SMAX)
    out = []
    for s in range(SMAX):
        B1, B2 = Bg[s], Bh[s]
        r1, r2 = bi.rank_f2(B1), bi.rank_f2(B2)
        ds1, ds2 = bi.degree_strength(B1), bi.degree_strength(B2)
        G1, G2 = bi.gram(B1), bi.gram(B2)
        rec = {"s": s + 1, "rank": [r1, r2],
               "deg_differs": [ds1[i] != ds2[i] for i in range(4)],   # d, c, F, Phi
               "spec_float_differs": bi.float_spectra_differ(G1, G2)}
        kmax = G1.shape[0] if full_spectrum else min(G1.shape[0], 20)
        cert = None
        if G1.shape != G2.shape:
            cert = {"k": 0, "reason": "different sizes"}
        else:
            for p in P_SEP:
                w = bi.compare_power_sums(G1, G2, p, kmax)
                if w is not None and (cert is None or w[0] < cert["k"]):
                    cert = {"k": w[0], "p": p, "tr_G_mod_p": w[1], "tr_H_mod_p": w[2]}
        rec["spec_cert"] = cert
        out.append(rec)
    return out


def summarise(scales):
    rank = any(r["rank"][0] != r["rank"][1] for r in scales)
    deg = any(any(r["deg_differs"]) for r in scales)
    spec = any(r["spec_cert"] is not None for r in scales)
    spec_float = any(r["spec_float_differs"] for r in scales)
    return {"rank": rank, "deg_str": deg, "spectrum": spec, "spectrum_float": spec_float,
            "all": rank or deg or spec}


def work(args):
    i, sg, sh, rg, rh = args
    t0 = time.time()
    g, h = bi.parse_graph6(sg), bi.parse_graph6(sh)
    Ag, Ah = bi.adjacency(*g), bi.adjacency(*h)
    res = {"pair": i, "part": part_of(i), "n": [g[0], h[0]], "m": [len(g[1]), len(h[1])]}
    res["wl1"] = bi.wl1(Ag, Ah)
    res["fwl2"], res["fwl2_rounds"] = bi.fwl2(Ag, Ah, return_rounds=True)
    res["scales"] = bs_compare(g, h)
    res["sep"] = summarise(res["scales"])
    # reliability pair: two relabelled copies of G
    r1, r2 = bi.parse_graph6(rg), bi.parse_graph6(rh)
    rel_scales = bs_compare(r1, r2, full_spectrum=False)
    res["reliability"] = summarise(rel_scales)
    res["reliability"]["wl1"] = bi.wl1(bi.adjacency(*r1), bi.adjacency(*r2))
    res["seconds"] = round(time.time() - t0, 2)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npy")
    ap.add_argument("outdir")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--pairs", type=str, default="")
    a = ap.parse_args()
    data = np.load(a.npy, allow_pickle=False)
    assert data.dtype.kind == "S" and data.shape == (51200,), (data.dtype, data.shape)
    ids = [int(x) for x in a.pairs.split(",")] if a.pairs else list(range(400))
    # cross-check the graph6 parser against networkx on every graph used
    import networkx as nx
    for i in ids:
        for j in (64 * i, 64 * i + 1, 64 * (i + 400), 64 * (i + 400) + 1):
            n, E = bi.parse_graph6(data[j])
            Gx = nx.from_graph6_bytes(data[j])
            assert n == Gx.number_of_nodes() and set(E) == {tuple(sorted(e)) for e in Gx.edges()}, j
    jobs = [(i, data[64 * i], data[64 * i + 1], data[64 * (i + 400)], data[64 * (i + 400) + 1])
            for i in ids]
    jobs.sort(key=lambda j: -len(j[1]))          # big graphs first for load balance
    os.makedirs(a.outdir, exist_ok=True)
    out_path = os.path.join(a.outdir, "brec_pairs.jsonl")
    with Pool(a.workers) as pool, open(out_path, "w") as f:
        for k, res in enumerate(pool.imap_unordered(work, jobs), 1):
            f.write(json.dumps(res) + "\n")
            f.flush()
            print(f"[{k}/{len(jobs)}] pair {res['pair']} n={res['n'][0]} {res['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
