"""Rebuild Tables 2 and 3 of the paper (and the balanced-accuracy versions) from work/tables/all_folds.csv.

all_folds.csv holds one row per (dataset, variant, outer fold) with the test accuracy, the balanced
accuracy, the search and refit times and the selected classifier, number of scales r and WL depth h.
It is written by `python -m bsgraph tables` from work/results/; this script lets the tables be
rebuilt from it alone, with the same functions.

    python scripts/tables_from_all_folds.py [--config configs/paper.yaml] [--out work/tables_rebuilt]
"""
from __future__ import annotations

import argparse
import os
import sys

import pandas as pd
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from bsgraph.tables import latex_table, summary  # noqa: E402
from bsgraph.variants import ABLATION_VARIANTS, MAIN_VARIANTS  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/paper.yaml")
    ap.add_argument("--folds", default="work/tables/all_folds.csv")
    ap.add_argument("--out", default="work/tables_rebuilt")
    a = ap.parse_args()
    with open(a.config) as f:
        datasets = [d["name"] for d in yaml.safe_load(f)["datasets"]]
    df = pd.read_csv(a.folds)
    os.makedirs(a.out, exist_ok=True)
    for metric in ("acc", "bacc"):
        s = summary(df, metric)
        s.to_csv(os.path.join(a.out, f"summary_{metric}.csv"), index=False)
        for name, variants, bold in (("table3_main", MAIN_VARIANTS, [v for v in MAIN_VARIANTS if v != "wl_labels"]),
                                     ("table4_ablation", ABLATION_VARIANTS, None)):
            with open(os.path.join(a.out, f"{name}_{metric}.tex"), "w") as f:
                f.write("% columns: " + " & ".join(datasets) + "\n")
                f.write(latex_table(s, variants, datasets, bold_among=bold) + "\n")
    print("written to", a.out)


if __name__ == "__main__":
    main()
