"""One-command run for a personal computer (Windows, macOS or Linux; no bash, git or unzip needed).

    python scripts/run_local.py --jobs 8

1. Downloads the TU datasets and the public splits of Errica et al. if they are missing.
2. Runs every pending (dataset, variant) of the paper, skipping folds already in work/results/.
3. Writes the tables to work/tables/.

It can be stopped at any time (Ctrl+C) and relaunched; at most the folds in progress are lost.
"""
from __future__ import annotations

import argparse
import io
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TU_URL = "https://www.chrsmrrs.com/graphkerneldatasets/{}.zip"
SPLITS_URL = "https://github.com/diningphil/gnn-comparison/archive/refs/heads/master.zip"
ALL = ["MUTAG", "PTC_MR", "BZR", "COX2", "ENZYMES", "IMDB-BINARY", "IMDB-MULTI",
       "PROTEINS", "DD", "NCI1", "NCI109", "Mutagenicity", "REDDIT-BINARY"]
LARGE = ["PROTEINS", "DD", "NCI1", "NCI109", "Mutagenicity", "REDDIT-BINARY"]
MAIN = ["bs_tau", "wl", "ldp", "netlsd", "deg_hist", "tau", "bs", "wl_labels", "wl_bs_tau"]
ABL = ["bs_r1", "bs_real", "bs_rank", "bs_deg", "bs_spec"]


def say(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    os.makedirs(os.path.join(ROOT, "work"), exist_ok=True)
    with open(os.path.join(ROOT, "work", "progress.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def download(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=300) as r:
        return r.read()


def fetch(datasets: list[str]) -> None:
    tu = os.path.join(ROOT, "data", "TU")
    os.makedirs(tu, exist_ok=True)
    for ds in datasets:
        if not os.path.exists(os.path.join(tu, ds, f"{ds}_A.txt")):
            say(f"downloading {ds}")
            zipfile.ZipFile(io.BytesIO(download(TU_URL.format(ds)))).extractall(tu)
    target = os.path.join(ROOT, "external", "gnn-comparison", "data_splits")
    if not os.path.isdir(target):
        say("downloading public splits (Errica et al.)")
        z = zipfile.ZipFile(io.BytesIO(download(SPLITS_URL)))
        prefix = z.namelist()[0].split("/")[0] + "/data_splits/"
        for name in z.namelist():
            if name.startswith(prefix) and name.endswith(".json"):
                out = os.path.join(target, name[len(prefix):])
                os.makedirs(os.path.dirname(out), exist_ok=True)
                with z.open(name) as src, open(out, "wb") as dst:
                    shutil.copyfileobj(src, dst)


def write_config(jobs: int, trials: int | None) -> str:
    src = os.path.join(ROOT, "configs", "paper.yaml")
    dst = os.path.join(ROOT, "configs", "paper_local.yaml")
    with open(src, encoding="utf-8") as f:
        lines = f.readlines()
    out = []
    for line in lines:
        if line.startswith("n_jobs:"):
            line = f"n_jobs: {jobs}\n"
        if trials and line.strip().startswith("trials:"):
            line = f"  trials: {trials}\n"
        out.append(line)
    with open(dst, "w", encoding="utf-8") as f:
        f.writelines(out)
    return dst


def check_layout() -> None:
    """Fail early, with a clear message, if the folder structure is not the expected one."""
    pkg = os.path.join(ROOT, "bsgraph")
    missing = [p for p in (os.path.join(ROOT, "pyproject.toml"), os.path.join(pkg, "__init__.py"),
                           os.path.join(pkg, "__main__.py"), os.path.join(pkg, "cli.py")) if not os.path.isfile(p)]
    if missing:
        print("\nERROR: la estructura de carpetas no es la esperada.")
        print(f"Este script cree que la carpeta del proyecto es:\n    {ROOT}")
        print("y en ella faltan:")
        for p in missing:
            print(f"    {p}")
        print("\nLa carpeta del proyecto debe contener pyproject.toml, scripts\\, configs\\ y bsgraph\\,")
        print("y bsgraph\\ debe contener __init__.py, __main__.py, cli.py, ...")
        print("Si al descomprimir quedó una carpeta bsgraph dentro de otra, usad la de dentro.")
        sys.exit(1)


def write_environment() -> None:
    """work/ENVIRONMENT.txt: versions, CPU and RAM, for the Implementation paragraph of the paper."""
    import platform
    from importlib import metadata
    lines = [f"python {platform.python_version()}", f"platform {platform.platform()}",
             f"processor {platform.processor() or platform.machine()}", f"logical_cpus {os.cpu_count()}"]
    for pkg in ("numpy", "scipy", "scikit-learn", "networkx", "pandas", "optuna", "imbalanced-learn", "joblib"):
        try:
            lines.append(f"{pkg} {metadata.version(pkg)}")
        except metadata.PackageNotFoundError:
            lines.append(f"{pkg} not installed")
    os.makedirs(os.path.join(ROOT, "work"), exist_ok=True)
    with open(os.path.join(ROOT, "work", "ENVIRONMENT.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def run(args: list[str]) -> int:
    env = dict(os.environ)
    env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.call([sys.executable, "-m", "bsgraph"] + args, cwd=ROOT, env=env)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=max(1, min(10, (os.cpu_count() or 2) // 2)),
                    help="parallel folds (use the number of physical cores, at most 10)")
    ap.add_argument("--datasets", nargs="*", default=LARGE)
    ap.add_argument("--ablation-datasets", nargs="*", default=["PROTEINS", "NCI1"])
    ap.add_argument("--trials", type=int, help="override Optuna trials per fold (default: config, 100)")
    a = ap.parse_args()
    check_layout()
    if a.jobs > 10:
        say(f"--jobs {a.jobs} -> 10: folds are the unit of parallelism, more than 10 does not help")
        a.jobs = 10

    write_environment()
    fetch(sorted(set(a.datasets) | set(a.ablation_datasets)))
    cfg = os.path.relpath(write_config(a.jobs, a.trials), ROOT)
    say(f"start: {len(a.datasets)} datasets, {a.jobs} parallel jobs, config {cfg}")
    t0 = time.time()
    for ds in a.datasets:
        if run(["features", "--config", cfg, "--dataset", ds]) != 0:
            say(f"FEATURES FAILED {ds}")
            continue
        for v in MAIN:
            t = time.time()
            rc = run(["evaluate", "--config", cfg, "--dataset", ds, "--variant", v])
            say(f"{ds} {v}: {'done' if rc == 0 else 'FAILED'} in {(time.time() - t) / 60:.1f} min "
                f"(total {(time.time() - t0) / 3600:.1f} h)")
        say(f"DATASET DONE {ds}")
    for ds in a.ablation_datasets:
        for v in ABL:
            rc = run(["evaluate", "--config", cfg, "--dataset", ds, "--variant", v])
            say(f"{ds} {v}: {'done' if rc == 0 else 'FAILED'} (total {(time.time() - t0) / 3600:.1f} h)")
    run(["tables", "--config", cfg])
    say(f"ALL DONE in {(time.time() - t0) / 3600:.1f} h. Send me the folder work/ without work/features/.")


if __name__ == "__main__":
    main()
