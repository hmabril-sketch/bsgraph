"""Detailed, rigorous report for the four BREC pairs separated by the F2-rank but not by 2-FWL.
usage: python3 -I certify_rank_pairs.py /path/to/brec_v3.npy OUT.json"""
import json, sys, os, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bsinv as bi
data = np.load(sys.argv[1], allow_pickle=False)
report = []
for i in (124, 343, 398, 399):
    g, h = bi.parse_graph6(data[64*i]), bi.parse_graph6(data[64*i+1])
    Ag, Ah = bi.adjacency(*g), bi.adjacency(*h)
    t = time.time()
    fw, rounds = bi.fwl2(Ag, Ah, return_rounds=True)
    Bg, Bh = bi.bs_sequence(*g, 6), bi.bs_sequence(*h, 6)
    scales = []
    for s in range(6):
        G1, G2 = bi.gram(Bg[s]), bi.gram(Bh[s])
        ok, info = bi.certify_equal_spectra(G1, G2)
        scales.append({"s": s+1, "rank_G": bi.rank_f2(Bg[s]), "rank_H": bi.rank_f2(Bh[s]),
                       "deg_str_equal": bi.degree_strength(Bg[s]) == bi.degree_strength(Bh[s]),
                       "spectra_equal_proved": ok, "primes_used_or_witness": info,
                       "nnz_G": int(Bg[s].sum()), "nnz_H": int(Bh[s].sum())})
    rec = {"pair": i, "n": g[0], "m": len(g[1]), "wl1": bi.wl1(Ag, Ah),
           "fwl2_distinguishes": fw, "fwl2_rounds_to_stable": rounds, "scales": scales,
           "seconds": round(time.time()-t, 1)}
    report.append(rec)
    print(json.dumps({k: rec[k] for k in ("pair","n","m","wl1","fwl2_distinguishes","fwl2_rounds_to_stable","seconds")}))
    for sc in scales: print("   ", sc)
json.dump(report, open(sys.argv[2], "w"), indent=1)
