"""Every number of Supplementary Section S8 (Tables S5 and S6, 'Scales and attribution', 'Node labels').

    python s8/analyse.py --out work/s8/results --emb work/s8/embeddings [--exclude BZR_MD,COX2_MD,DHFR_MD,ER_MD]

The output is also written to OUT/analyse.txt.

Reads the tables written by s8/collect.py.  Per dataset, classifier and descriptor set the outer folds are
averaged (in %); a contrast is the difference between two descriptor sets, averaged over the three classifiers
for the exact Wilcoxon signed-rank test over datasets (zero differences dropped) and counted per
dataset-classifier pair for W/T/L (tie: |difference| <= 0.1 points). The family rows of Table S6 average related
datasets first (see family()) and count families.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

MD = "BZR_MD,COX2_MD,DHFR_MD,ER_MD"


def fmtp(p: float) -> str:
    return f"{p:.2g}" if p >= 1e-3 else f"{p:.1e}"


def wtl(d: pd.Series, tol: float = 0.1) -> str:
    d = d.round(9)
    return f"{(d > tol).sum()}/{(d.abs() <= tol).sum()}/{(d < -tol).sum()}"


def dataset_stats(emb: str, names) -> pd.DataFrame:
    rows = {}
    for ds in names:
        e = pd.read_csv(os.path.join(emb, f"Embedding-{ds}.csv"),
                        usecols=["gr-Dist-Degree-Nodes", "gr-Betti0", "gr-Betti1", "st-sp-diameter", "y"])
        m = e["gr-Dist-Degree-Nodes"] / 2
        rows[ds] = dict(graphs=len(e), diameter=e["st-sp-diameter"].mean(), cycle_rank=e["gr-Betti1"].mean(),
                        order=(m + e["gr-Betti0"] - e["gr-Betti1"]).mean(),
                        majority=e["y"].value_counts(normalize=True).iloc[0])
    return pd.DataFrame(rows).T


SCREENS = ("MCF-7", "MOLT-4", "NCI-H23", "OVCAR-8", "P388", "PC-3")


def family(ds: str, screens_apart: bool = False) -> str:
    """Families of related datasets (shared molecules or graphs, or one generator), each weighted once."""
    if ds.startswith("PTC_"):
        return "PTC"
    if ds in ("NCI1", "NCI109"):
        return "NCI1/NCI109"
    if ds.rstrip("H") in SCREENS:
        return ds.rstrip("H") if screens_apart else "anticancer screens"
    if ds.startswith("PROTEINS"):
        return "PROTEINS"
    if ds.startswith("IMDB-"):
        return "IMDB"
    if ds.startswith("SYNTHETIC"):
        return "SYNTHETIC"
    return ds


class Results:
    def __init__(self, folds: pd.DataFrame, datasets):
        F = folds[folds.dataset.isin(datasets)]
        self.P = F.groupby(["dataset", "model", "feature_set"])[["balanced_accuracy", "pr_auc_minority"]].mean() * 100

    def diff(self, alt, base, dsets=None, metric="balanced_accuracy"):
        d = (self.P[metric].xs(alt, level="feature_set") - self.P[metric].xs(base, level="feature_set")).dropna()
        return d if dsets is None else d[d.index.get_level_values("dataset").isin(dsets)]

    def contrast(self, alt, base, dsets=None, metric="balanced_accuracy"):
        d = self.diff(alt, base, dsets, metric)
        per_ds = d.groupby(level="dataset").mean()
        return dict(n=len(per_ds), mean=per_ds.mean(), median=d.median(), wtl=wtl(d),
                    p=wilcoxon(per_ds.values, method="exact").pvalue,
                    per_model={m: (g.mean(), wtl(g)) for m, g in d.groupby(level="model")})

    def level(self, fs, metric="balanced_accuracy", dsets=None):
        s = self.P[metric].xs(fs, level="feature_set")
        return (s if dsets is None else s[s.index.get_level_values("dataset").isin(dsets)]).mean()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="work/s8/results")
    ap.add_argument("--emb", default="work/s8/embeddings",
                    help="Embedding files; if absent, OUT/dataset_stats.csv (written by an earlier run) is used")
    ap.add_argument("--exclude", default=MD)
    a = ap.parse_args()
    excl = set(filter(None, a.exclude.split(",")))
    report = open(os.path.join(a.out, "analyse.txt"), "w", encoding="utf-8")

    def say(*args) -> None:                       # print and keep a copy in OUT/analyse.txt
        print(*args, flush=True)
        print(*args, file=report)

    A = pd.read_csv(os.path.join(a.out, "long_format_fold_results_A.csv"))
    E = pd.read_csv(os.path.join(a.out, "long_format_fold_results_ext.csv"))
    F = pd.concat([A, E], ignore_index=True)
    allds = sorted(F.dataset.unique())
    DS = [d for d in allds if d not in excl]
    stats_file = os.path.join(a.out, "dataset_stats.csv")
    if os.path.isdir(a.emb):                       # graphs, mean diameter, cycle rank and order, majority share
        S = dataset_stats(a.emb, allds)
        S.to_csv(stats_file, index_label="dataset")
    else:                                          # without the embeddings: the copy saved by an earlier run
        S = pd.read_csv(stats_file, index_col="dataset")
    IMB = [d for d in DS if S.loc[d, "majority"] >= 0.8 - 1e-12]
    R = Results(F, DS)

    say("== Data and protocol")
    big = [d for d in DS if S.loc[d, "graphs"] > 4000]
    folds = F[(F.dataset.isin(DS)) & (F.feature_set == "STRONG_BASE") & (F.model == "RF")]
    say(f"{len(DS)} datasets ({int(S.loc[DS, 'graphs'].sum()):,} graphs); {len(DS) - len(big)} with at most 4000 graphs, "
          f"{len(big)} larger; outer folds per descriptor set and classifier: {len(folds)}; imbalanced (majority >= 80%): "
          f"{len(IMB)} = {IMB}")
    if excl & set(allds):
        R41 = Results(F, allds)
        c = R41.contrast("STRONG_BASE_HY_HX", "STRONG_BASE")
        say(f"with the excluded datasets ({c['n']}): classical + block + inter-scale vs classical "
              f"{c['mean']:+.2f} points, p={fmtp(c['p'])}")

    say("\n== Table S5 (mean balanced accuracy and minority PR-AUC on the imbalanced datasets, %)")
    rows = [("Base", "BASE_ONLY", None), ("Classical", "STRONG_BASE", "BASE_ONLY"),
            ("Boundary-scale block alone", "HY_ONLY", "STRONG_BASE"), ("Classical + block", "STRONG_BASE_HY", "STRONG_BASE"),
            ("Classical + block + inter-scale", "STRONG_BASE_HY_HX", "STRONG_BASE"),
            ("  inter-scale over classical + block", "STRONG_BASE_HY_HX", "STRONG_BASE_HY"),
            ("Classical + block + inter-scale + ranks", "STRONG_BASE_HY_HX_RK", "STRONG_BASE_HY_HX"),
            ("LDP", "LDP", "STRONG_BASE"), ("NetLSD", "NETLSD", "STRONG_BASE"), ("Laplacian spectrum", "SF", "STRONG_BASE"),
            ("LDP + block + inter-scale", "LDP_HY_HX", "LDP"), ("NetLSD + block + inter-scale", "NETLSD_HY_HX", "NETLSD")]
    for name, fs, base in rows:
        head = f"{name:42s} BAcc {R.level(fs):6.2f}  PR-AUC {R.level(fs, 'pr_auc_minority', IMB):6.2f}"
        if base is None:
            say(head)
            continue
        c = R.contrast(fs, base)
        say(f"{head}  {c['mean']:+.2f} vs {base:18s} W/T/L {c['wtl']:9s} p={fmtp(c['p'])}")

    say("\n== Table S6 (classical + block + inter-scale vs classical)")
    H = [d for d in DS if d.endswith("H") and d[:-1] in DS]
    strata = [("All", DS), ("Imbalanced (majority >= 80%)", IMB), ("Balanced or moderate", [d for d in DS if d not in IMB]),
              ("Without PROTEINS_full", [d for d in DS if d != "PROTEINS_full"]),
              ("Without PROTEINS_full and the H variants", [d for d in DS if d != "PROTEINS_full" and d not in H])]
    for name, ds in strata:
        c = R.contrast("STRONG_BASE_HY_HX", "STRONG_BASE", ds)
        say(f"{name:42s} {c['n']:2d}  {c['mean']:+.2f} (median over pairs {c['median']:+.2f})  W/T/L {c['wtl']:9s} "
              f"p={fmtp(c['p'])}")
    per_ds = R.diff("STRONG_BASE_HY_HX", "STRONG_BASE").groupby(level="dataset").mean()
    for label, apart in (("Families of related datasets", False), ("Families, each screen with its H variant", True)):
        f = per_ds.groupby(per_ds.index.map(lambda d: family(d, apart))).mean()
        p = wilcoxon(f[f.round(9) != 0].values, method="exact").pvalue
        say(f"{label:42s} {len(f):2d}  {f.mean():+.2f} (median over families {f.median():+.2f})  "
            f"W/T/L {wtl(f):9s} p={fmtp(p)}")
    c = R.contrast("STRONG_BASE_HY_HX", "STRONG_BASE", IMB, "pr_auc_minority")
    say(f"{'Imbalanced, minority PR-AUC':42s} {c['n']:2d}  {c['mean']:+.2f}           p={fmtp(c['p'])}")
    c = R.contrast("STRONG_BASE_HY_HX", "STRONG_BASE")
    for m, label in (("GBC", "Gradient boosting"), ("RF", "Random forest"), ("SVC", "SVM")):
        say(f"{label:42s} {c['n']:2d}  {c['per_model'][m][0]:+.2f}  W/T/L {c['per_model'][m][1]}")

    say("\n== Scales and attribution")
    for fs in ("LEVEL_0", "LEVEL_1", "LEVEL_2", "LEVEL_3", "CUMUL_1", "CUMUL_2", "ALL_FEATURES"):
        c = R.contrast(fs, "BASE_ONLY")
        say(f"{fs:13s} vs base: {c['mean']:+.2f} points, W/T/L {c['wtl']}, p={fmtp(c['p'])}")
    lv = R.P["balanced_accuracy"][R.P.index.get_level_values("feature_set").str.startswith("LEVEL_")]
    best = lv.groupby(["dataset", "feature_set"]).mean().unstack().idxmax(axis=1).str[-1].astype(int) + 2
    for col in ("diameter", "cycle_rank", "order"):
        r = spearmanr(best, S.loc[best.index, col])
        say(f"best single scale vs mean {col:10s}: Spearman rho={r.statistic:+.2f}, p={fmtp(r.pvalue)}")
    say("best single scale (BS_s):", best.value_counts().sort_index().to_dict())

    path = os.path.join(a.out, "oof_feature_importance.csv")
    if os.path.exists(path):
        I = pd.read_csv(path)
        I = I[(I.feature_set == "STRONG_BASE_HY_HX") & I.dataset.isin(DS)]
        say("Shapley methods:", I.drop_duplicates(["dataset", "model"]).groupby(["model", "shap_method"]).size().to_dict())
        f = I.groupby(["dataset", "domain", "model", "feature", "family"]).shap_abs_mean.mean().reset_index()
        total = f.groupby(["dataset", "model"]).shap_abs_mean.transform("sum")
        f = f[total > 0]                              # e.g. SYNTHETIC, whose descriptors are all constant
        f["share"] = f.shap_abs_mean / total[total > 0]
        top = f.groupby(["model", "feature"]).share.mean().unstack(0) * 100
        top["mean"] = top.mean(axis=1)
        say("Largest Shapley shares (mean over datasets, %; sorted by the mean of the two models):")
        say(top.sort_values("mean", ascending=False).head(8).round(1).to_string())
        fam = f.groupby(["dataset", "domain", "model", "family"]).share.sum().reset_index()
        fam["group"] = np.where(fam.family.isin(["Hy", "hx"]), "boundary-scale + inter-scale", "classical")
        g = fam.groupby(["dataset", "domain", "model", "group"]).share.sum().reset_index()
        tab = g.groupby(["domain", "group", "model"]).share.mean().unstack("model") * 100
        n_dom = g.drop_duplicates("dataset").domain.value_counts().to_dict()
        say(f"Share by domain (%; datasets per domain {n_dom}):")
        say(tab.round(0).to_string())

    path = os.path.join(a.out, "long_format_fold_results_nl.csv")
    if os.path.exists(path):
        N = pd.read_csv(path)
        nl_ds = sorted(set(N.dataset) - excl)
        RN = Results(pd.concat([F, N], ignore_index=True), nl_ds)
        c = RN.contrast("STRONG_BASE_NL_HY_HX", "STRONG_BASE_NL")
        c0 = RN.contrast("STRONG_BASE_HY_HX", "STRONG_BASE")
        say(f"\n== Node labels ({len(nl_ds)} datasets: {', '.join(nl_ds)})")
        say(f"with labels: block + inter-scale add {c['mean']:+.2f} points (W/T/L {c['wtl']}, p={fmtp(c['p'])}); "
              f"without labels on the same datasets: {c0['mean']:+.2f} (W/T/L {c0['wtl']}, p={fmtp(c0['p'])})")


if __name__ == "__main__":
    main()
