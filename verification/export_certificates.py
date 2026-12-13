"""Write CSV certificates from brec_pairs.jsonl. usage: python3 export_certificates.py OUTDIR"""
import csv, json, os, sys
d = sys.argv[1]
rows = sorted((json.loads(l) for l in open(os.path.join(d, "brec_pairs.jsonl"))), key=lambda r: r["pair"])
with open(os.path.join(d, "spectral_certificates.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["pair", "part", "fwl2_separates", "s", "k", "prime", "tr_G_k_mod_p", "tr_H_k_mod_p"])
    for r in rows:
        for s in r["scales"]:
            c = s["spec_cert"]
            if c:
                w.writerow([r["pair"], r["part"], r["fwl2"], s["s"], c["k"], c["p"], c["tr_G_mod_p"], c["tr_H_mod_p"]])
with open(os.path.join(d, "f2_ranks.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["pair", "part", "n", "m", "fwl2_separates"] + [f"rank_G_s{s}" for s in range(1, 7)] + [f"rank_H_s{s}" for s in range(1, 7)])
    for r in rows:
        w.writerow([r["pair"], r["part"], r["n"][0], r["m"][0], r["fwl2"]] + [s["rank"][0] for s in r["scales"]] + [s["rank"][1] for s in r["scales"]])
with open(os.path.join(d, "separations_by_pair.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["pair", "part", "n", "m", "wl1", "fwl2", "bs_deg_str", "bs_spectrum", "bs_rank", "bs_all"])
    for r in rows:
        S = r["sep"]
        w.writerow([r["pair"], r["part"], r["n"][0], r["m"][0], r["wl1"], r["fwl2"], S["deg_str"], S["spectrum"], S["rank"], S["all"]])
print("certificates:", sum(1 for _ in open(os.path.join(d, "spectral_certificates.csv"))) - 1, "pair-scale rows")
