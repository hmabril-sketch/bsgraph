"""Extraction times of Supplementary Table S8: whole dataset, single-threaded, one machine.

    python scripts/time_extraction.py [--config configs/paper.yaml] [--datasets MUTAG,IMDB-BINARY,...]
                                      [--repeats 1] [--out work/tables/extraction_times.csv]

For each dataset it computes, from scratch and without the cache, the boundary-scale features with
k = r_max scales (8 in configs/paper.yaml) and the WL subtree features with h <= wl_h_max (5), with one
process (n_jobs = 1), and records the wall-clock seconds of compute_family. Run it on an otherwise idle
machine; the CSV also records the CPU model, Python and NumPy versions.

By default the sequence is followed up to s_cap = 64 scales, as in the pipeline, which needs it only for the
periodicity statistics of Supplementary Table S2. ``--s-cap 8`` stops at the last scale of the embedding (the
descriptors are identical). The light variant (degrees and strengths only) is timed with
``--s-cap 8 --spectral-max-dim 0 --no-rank``.
"""
from __future__ import annotations

import argparse
import csv
import os
import platform
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")              # one BLAS thread, as in Table S8

import numpy as np  # noqa: E402
import yaml  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bsgraph.data import load_dataset  # noqa: E402
from bsgraph.features import compute_family  # noqa: E402

DEFAULT = "MUTAG,IMDB-BINARY,NCI1,DD,REDDIT-BINARY"


def cpu_model() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/paper.yaml")
    ap.add_argument("--datasets", default=DEFAULT)
    ap.add_argument("--repeats", type=int, default=1, help="report the minimum over this many runs")
    ap.add_argument("--out", default="work/tables/extraction_times.csv")
    ap.add_argument("--families", default="bs,wl", help="comma-separated feature families to time")
    ap.add_argument("--spectral-max-dim", type=int, default=None,
                    help="override features.spectral_max_dim; 0 skips the singular values on every graph")
    ap.add_argument("--s-cap", type=int, default=None,
                    help="override features.s_cap (scales followed to detect the period); 8 = no periodicity statistics")
    ap.add_argument("--no-rank", action="store_true", help="leave the F2-rank out")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    fcfg = dict(cfg.get("features", {}))
    if a.spectral_max_dim is not None:
        fcfg["spectral_max_dim"] = a.spectral_max_dim
    if a.s_cap is not None:
        fcfg["s_cap"] = a.s_cap
    if a.no_rank:
        fcfg["rank"] = False
    specs = {d["name"]: d for d in cfg["datasets"]}
    rows = []
    for name in a.datasets.split(","):
        d = specs.get(name, {"name": name})
        ds = load_dataset(name, cfg["data_root"], d.get("format", cfg.get("format", "tu")))
        row = {"dataset": name, "graphs": len(ds)}
        for fam in a.families.split(","):
            best = np.inf
            for _ in range(a.repeats):
                t = time.perf_counter()
                compute_family(ds, fam, fcfg, n_jobs=1)
                best = min(best, time.perf_counter() - t)
            row[f"{fam}_extraction_s"] = round(best, 3)
        print(row, flush=True)
        rows.append(row)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) + ["cpu", "python", "numpy", "r_max", "wl_h_max", "spectral_max_dim",
                                                          "s_cap", "rank"])
        w.writeheader()
        for r in rows:
            w.writerow({**r, "cpu": cpu_model(), "python": platform.python_version(), "numpy": np.__version__,
                        "r_max": fcfg.get("r_max", 8), "wl_h_max": fcfg.get("wl_h_max", 5),
                        "spectral_max_dim": fcfg.get("spectral_max_dim", 2500), "s_cap": fcfg.get("s_cap", 64),
                        "rank": fcfg.get("rank", True)})
    print("written", a.out)


if __name__ == "__main__":
    main()
