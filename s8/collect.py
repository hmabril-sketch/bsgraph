"""Gather the per-task files written by s8/evaluate.py into the tables read by s8/analyse.py.

    python s8/collect.py --out work/s8/results

Writes, in OUT, long_format_fold_results_A.csv (main study), long_format_fold_results_ext.csv (external
baselines), long_format_fold_results_nl.csv (node labels) and oof_feature_importance.csv (Shapley values), with
the columns of the original S8 pipeline, and prints how many folds each dataset has and how many are missing.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import MODELS, NL_DATASETS, SHAP_MODELS, SHAP_SET, STUDIES, protocol  # noqa: E402

DOMAIN = {**{d: "Molecular" for d in (
    "AIDS", "BZR", "BZR_MD", "COX2", "COX2_MD", "DHFR", "DHFR_MD", "ER_MD", "MCF-7", "MCF-7H", "MOLT-4", "MOLT-4H",
    "MUTAG", "Mutagenicity", "NCI1", "NCI109", "NCI-H23", "NCI-H23H", "OVCAR-8", "OVCAR-8H", "P388", "P388H",
    "PC-3", "PC-3H", "PTC_FM", "PTC_FR", "PTC_MM", "PTC_MR")},
    **{d: "Protein" for d in ("DD", "ENZYMES", "PROTEINS", "PROTEINS_full")},
    **{d: "Social" for d in ("IMDB-BINARY", "IMDB-MULTI", "REDDIT-BINARY")},
    **{d: "Neuroimaging" for d in ("KKI", "OHSU", "Peking_1")},
    **{d: "Synthetic" for d in ("SYNTHETIC", "SYNTHETICnew", "Synthie")}}
COLS = ["dataset", "model", "feature_set", "effective_bss_mode", "repeat", "fold", "k_outer", "n_train", "n_test",
        "fast_mode", "inner_metric", "accuracy", "balanced_accuracy", "macro_f1", "pr_auc_minority",
        "dummy_majority_acc", "num_features_used", "t_tune_cpu_s", "t_tune_wall_s", "t_fit_cpu_s",
        "pred_us_per_sample", "best_params"]
FILES = {"main": "long_format_fold_results_A.csv", "ext": "long_format_fold_results_ext.csv",
         "nl": "long_format_fold_results_nl.csv"}


def family(feature: str) -> str:
    return feature.split("-")[0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="work/s8/results")
    ap.add_argument("--emb", default="work/s8/embeddings", help="only used to count the expected folds")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.out, "folds", "*", "*", "*", "fold_*.json")))
    recs = [json.load(open(f)) for f in files if not f.endswith(".shap.json")]
    shap_recs = [json.load(open(f)) for f in files if f.endswith(".shap.json")]
    if not recs:
        sys.exit(f"no results under {a.out}/folds")
    df = pd.DataFrame([{k: r.get(k) for k in COLS} for r in recs])
    df["fast_mode"] = df["k_outer"] == 5          # large-dataset protocol, as in the original files
    for study, name in FILES.items():
        part = df[df.feature_set.isin(STUDIES[study])].sort_values(["dataset", "model", "feature_set", "fold"])
        part.to_csv(os.path.join(a.out, name), index=False)
        print(f"{name}: {len(part)} folds, {part.dataset.nunique()} datasets")
    rows = []
    separate = {(r["dataset"], r["model"], r["fold"]) for r in shap_recs}
    inline = [r for r in recs if r.get("shap") and (r["dataset"], r["model"], r["fold"]) not in separate]
    for r in shap_recs + inline:                                       # inline values: older runs
        for feat, v in r["shap"].items():
            rows.append(dict(dataset=r["dataset"], domain=DOMAIN.get(r["dataset"], "Other"), model=r["model"],
                             feature_set=r["feature_set"], repeat=0, fold=r["fold"], feature=feat, family=family(feat),
                             shap_abs_mean=v, shap_method=r["shap_method"]))
    explained = {(r["dataset"], r["model"], r["fold"]) for r in shap_recs} | \
        {(r["dataset"], r["model"], r["fold"]) for r in recs if r.get("shap")}
    failed = sorted((r["dataset"], r["model"], r["fold"]) for r in recs
                    if r["feature_set"] == SHAP_SET and r["model"] in SHAP_MODELS
                    and (r["dataset"], r["model"], r["fold"]) not in explained)
    mismatched = [(r["dataset"], r["model"], r["fold"]) for r in shap_recs if not r.get("refit_matches", True)]
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "oof_feature_importance.csv"), index=False)
    print(f"oof_feature_importance.csv: {len(rows)} rows"
          + (f"; folds without Shapley values: {len(failed)} {failed[:5]}" if failed else "")
          + (f"; refit differs from the evaluated model on {len(mismatched)} folds: {mismatched[:5]}" if mismatched else ""))
    # completeness
    if os.path.isdir(a.emb):
        missing = []
        for f in sorted(os.listdir(a.emb)):
            if not (f.startswith("Embedding-") and f.endswith(".csv")):
                continue
            ds = f[len("Embedding-"):-4]
            k = protocol(sum(1 for _ in open(os.path.join(a.emb, f))) - 1)["k_outer"]
            sets = STUDIES["main"] + STUDIES["ext"] + (STUDIES["nl"] if ds in NL_DATASETS else [])
            have = df[df.dataset == ds]
            n_missing = len(sets) * len(MODELS) * k - len(have)
            if n_missing:
                missing.append(f"{ds}: {n_missing}")
        print("all folds present" if not missing else "folds still missing: " + ", ".join(missing))


if __name__ == "__main__":
    main()
