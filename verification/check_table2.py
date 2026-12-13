"""Rebuild Table 2 of the PRL paper from all_folds.csv and compare it with the table in main.tex;
redo the paired tests of Section 7 as significance.py does (scipy default) and with the exact test.
usage: python3 -I check_table2.py ALL_FOLDS.csv MAIN.tex"""
import re
import sys
import warnings
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
warnings.filterwarnings("ignore")
df = pd.read_csv(sys.argv[1])
tex = open(sys.argv[2]).read()
tab = re.search(r"\\label\{tab:accuracy\}(.*?)\\end\{tabular\}", tex, re.S).group(1)
ROW = {"Degree histogram": "deg_hist", "LDP": "ldp", "NetLSD": "netlsd", "WL subtree, no labels": "wl",
       "WL subtree, labels": "wl_labels", r"$\tau(G)$ only": "tau", r"$f_{\mathrm{BS}}$": "bs",
       r"$f_{\mathrm{BS}}\oplus\tau$": "bs_tau", r"$f_{\mathrm{WL}\oplus\mathrm{BS}}$": "wl_bs_tau"}
NAME = {"IMDB-B": "IMDB-BINARY", "IMDB-M": "IMDB-MULTI", "REDDIT-B": "REDDIT-BINARY", "Mutag.": "Mutagenicity"}
header, mism, n = None, [], 0
for line in tab.splitlines():
    line = line.strip()
    if line.startswith("Method"):
        header = [NAME.get(c.strip().replace("\\_", "_"), c.strip().replace("\\_", "_")) for c in line.rstrip("\\").split("&")[1:]]
        continue
    cells = [c.strip() for c in line.rstrip("\\").split("&")]
    key = re.sub(r"~\\cite\{[^}]*\}|\$\^\\ast\$", "", cells[0]).strip()
    if key not in ROW or header is None:
        continue
    for ds, cell in zip(header, cells[1:]):
        m = re.search(r"([\d.]+)\{\\tiny\$\\pm\$([\d.]+)\}", cell)
        if not m:
            continue
        x = df[(df.dataset == ds) & (df.variant == ROW[key])].acc * 100
        if len(x) != 10:
            mism.append((key, ds, "folds", len(x))); continue
        mean, sd0, sd1 = x.mean(), x.std(ddof=0), x.std(ddof=1)
        n += 1
        if abs(round(mean, 1) - float(m.group(1))) > 0.051 or min(abs(round(sd0, 1) - float(m.group(2))), abs(round(sd1, 1) - float(m.group(2)))) > 0.051:
            mism.append((key, ds, cell, f"{mean:.2f}+-{sd0:.2f}/{sd1:.2f}"))
print(f"Table 2 cells compared: {n}; mismatches: {len(mism)}")
for r in mism: print("  ", r)

def holm(p):
    o = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for k, i in enumerate(o):
        run = max(run, (len(p) - k) * p[i]); adj[i] = min(1.0, run)
    return adj

COMP = [("bs_tau", "wl", None), ("bs_tau", "deg_hist", None), ("bs_tau", "ldp", None), ("bs_tau", "netlsd", None),
        ("bs", "bs_tau", None), ("tau", "bs_tau", None), ("wl_bs_tau", "wl", None),
        ("bs", "bs_r1", ["NCI1", "PROTEINS", "IMDB-BINARY"]), ("bs", "bs_real", ["NCI1", "PROTEINS", "IMDB-BINARY"])]
print("\nPaired tests (acc), Holm over datasets:  default scipy (as significance.py)  |  exact (zeros dropped)")
for A, B, only in COMP:
    ds_ = only or sorted(set(df[df.variant == A].dataset) & set(df[df.variant == B].dataset))
    rows = []
    for ds in ds_:
        x = df[(df.dataset == ds) & (df.variant == A)].sort_values("fold").acc.to_numpy()
        y = df[(df.dataset == ds) & (df.variant == B)].sort_values("fold").acc.to_numpy()
        d = x - y
        nz = d[~np.isclose(d, 0)]
        ties = len(np.unique(np.round(np.abs(nz), 12))) < len(nz)
        pd_ = 1.0 if np.allclose(d, 0) else wilcoxon(x, y).pvalue
        pe = 1.0 if len(nz) == 0 else wilcoxon(nz, method="exact").pvalue
        rows.append((ds, d.mean() * 100, pd_, pe, len(nz) < 10 or ties))
    for j, lab in ((2, "default"), (3, "exact")):
        adj = holm(np.array([r[j] for r in rows]))
        w = [r[0] for r, q in zip(rows, adj) if q < 0.05 and r[1] > 0]
        l = [r[0] for r, q in zip(rows, adj) if q < 0.05 and r[1] < 0]
        if j == 2:
            s = f"{A} vs {B}: higher {sum(r[1] > 0 for r in rows)}, lower {sum(r[1] < 0 for r in rows)} | default: wins {w} losses {l}"
        else:
            s += f" | exact: wins {w} losses {l}"
    print(s)
    print("     datasets with zeros or tied |d| (scipy default then uses the normal approximation):",
          sum(r[4] for r in rows), "of", len(rows), "; min p default/exact:",
          f"{min(r[2] for r in rows):.4f}/{min(r[3] for r in rows):.4f}")
