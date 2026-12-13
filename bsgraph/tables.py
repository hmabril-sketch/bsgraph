"""Aggregate fold results into CSV and LaTeX rows for the paper's tables."""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd

from .variants import ABLATION_VARIANTS, MAIN_VARIANTS, PAPER_LABELS


def collect(results_dir: str) -> pd.DataFrame:
    rows = []
    for path in glob.glob(os.path.join(results_dir, "*", "*", "fold_*.json")):
        ds, var = path.split(os.sep)[-3:-1]
        with open(path) as f:
            r = json.load(f)
        rows.append({"dataset": ds, "variant": var, "fold": r["fold"], "acc": r["test_acc"], "bacc": r["test_bacc"],
                     "seconds_search": r["seconds_search"], "seconds_refit": r["seconds_refit"],
                     "clf": r["best_params"].get("clf"), "r": r["best_params"].get("r"),
                     "h": r["best_params"].get("h")})
    return pd.DataFrame(rows)


def summary(df: pd.DataFrame, metric: str = "acc") -> pd.DataFrame:
    g = df.groupby(["dataset", "variant"])
    out = g[metric].agg(["mean", "std", "count"]).reset_index()
    out["mean"] *= 100
    out["std"] *= 100
    return out


def latex_table(summ: pd.DataFrame, variants: list[str], datasets: list[str], n_folds: int = 10,
                bold_among: list[str] | None = None) -> str:
    cell = {}
    for _, r in summ.iterrows():
        cell[(r["dataset"], r["variant"])] = (r["mean"], r["std"], int(r["count"]))
    best = {}
    for d in datasets:
        cands = [(cell[(d, v)][0], v) for v in (bold_among or variants) if (d, v) in cell and cell[(d, v)][2] == n_folds]
        if cands:
            best[d] = max(cands)[1]
    lines = []
    for v in variants:
        cells = []
        for d in datasets:
            if (d, v) not in cell:
                cells.append("--")
                continue
            m, s, c = cell[(d, v)]
            txt = f"{m:.1f} $\\pm$ {s:.1f}"
            if c != n_folds:
                txt += f"$^{{({c})}}$"     # incomplete: number of folds done
            if best.get(d) == v:
                txt = f"\\textbf{{{txt}}}"
            cells.append(txt)
        lines.append(f"{PAPER_LABELS.get(v, v)} & " + " & ".join(cells) + " \\\\")
    return "\n".join(lines)


def periodicity_table(features_dir: str) -> pd.DataFrame:
    rows = []
    for path in glob.glob(os.path.join(features_dir, "*", "bs.json")):
        ds = path.split(os.sep)[-2]
        with open(path) as f:
            meta = json.load(f)["meta"]
        s0 = np.array([x if x is not None else np.nan for x in meta["s0"]], dtype=float)
        p = np.array([x if x is not None else np.nan for x in meta["period"]], dtype=float)
        rows.append({"dataset": ds, "graphs": len(s0), "no_repeat_within_cap": int(np.isnan(s0).sum()),
                     "s0_median": np.nanmedian(s0), "s0_max": np.nanmax(s0),
                     "period_median": np.nanmedian(p), "period_max": np.nanmax(p),
                     "zero_cycle_pct": 100 * float(np.mean(meta["zero"])),
                     # repetition detected at scale s0 + p: within the r_max scales of the embedding
                     "repeat_within_r_max_pct": 100 * float(np.mean(np.nan_to_num(s0 + p, nan=np.inf)
                                                                    <= meta.get("r_max", 8))),
                     "repeat_within_4_pct": 100 * float(np.mean(np.nan_to_num(s0 + p, nan=np.inf) <= 4)),
                     "bs_extraction_s": meta.get("seconds")})
    return pd.DataFrame(rows)


def runtime_table(features_dir: str, df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ds in sorted(df["dataset"].unique()):
        row = {"dataset": ds}
        for fam in ("bs", "wl"):
            p = os.path.join(features_dir, ds, f"{fam}.json")
            if os.path.exists(p):
                with open(p) as f:
                    row[f"{fam}_extraction_s"] = json.load(f)["meta"].get("seconds")
        for var in ("bs", "wl"):
            sub = df[(df.dataset == ds) & (df.variant == var)]
            if len(sub):
                row[f"{var}_select_train_s_per_fold"] = float((sub.seconds_search + sub.seconds_refit).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def write_all(results_dir: str, features_dir: str, out_dir: str, datasets: list[str] | None = None) -> list[str]:
    os.makedirs(out_dir, exist_ok=True)
    df = collect(results_dir)
    written = []
    if len(df):
        datasets = datasets or sorted(df["dataset"].unique())
        for metric in ("acc", "bacc"):
            s = summary(df, metric)
            s.to_csv(os.path.join(out_dir, f"summary_{metric}.csv"), index=False)
            for name, variants, bold in (("table3_main", MAIN_VARIANTS, [v for v in MAIN_VARIANTS if v != "wl_labels"]),
                                         ("table4_ablation", ABLATION_VARIANTS, None)):
                p = os.path.join(out_dir, f"{name}_{metric}.tex")
                with open(p, "w") as f:
                    f.write("% columns: " + " & ".join(datasets) + "\n")
                    f.write(latex_table(s, variants, datasets, bold_among=bold) + "\n")
                written.append(p)
        df.to_csv(os.path.join(out_dir, "all_folds.csv"), index=False)
        rt = runtime_table(features_dir, df)
        rt.to_csv(os.path.join(out_dir, "table5_runtime.csv"), index=False)
        written.append(os.path.join(out_dir, "table5_runtime.csv"))
    per = periodicity_table(features_dir)
    if len(per):
        per.to_csv(os.path.join(out_dir, "periodicity.csv"), index=False)
        written.append(os.path.join(out_dir, "periodicity.csv"))
    return written
