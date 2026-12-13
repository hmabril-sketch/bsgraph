"""Command-line interface.

    python -m bsgraph features     --config configs/paper.yaml [--dataset NAME]
    python -m bsgraph evaluate     --config configs/paper.yaml [--dataset NAME] [--variant V] [--folds 0-9]
    python -m bsgraph sanity       --config configs/paper.yaml [--dataset NAME]
    python -m bsgraph expressivity --config configs/paper.yaml
    python -m bsgraph tables       --config configs/paper.yaml
    python -m bsgraph all          --config configs/paper.yaml
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import yaml

from . import expressivity as ex
from .data import load_dataset
from .features import get_block
from .protocol import load_splits, run_variant
from .sanity import index_correlation, invariance, label_blocks, majority_rate
from .tables import write_all
from .variants import VARIANTS, FeatureProvider


# ----------------------------------------------------------------------------- helpers
def load_config(path: str) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    base = os.path.dirname(os.path.abspath(path))
    root = os.path.abspath(os.path.join(base, cfg.get("base_dir", "..")))
    for k in ("data_root", "features_dir", "results_dir", "splits_dir", "tables_dir", "sanity_dir",
              "external_splits_dir"):
        if cfg.get(k) and not os.path.isabs(cfg[k]):
            cfg[k] = os.path.join(root, cfg[k])
    exp = cfg.get("expressivity") or {}
    if exp.get("brec") and not os.path.isabs(exp["brec"]):
        exp["brec"] = os.path.join(root, exp["brec"])
    return cfg


def parse_folds(s: str | None) -> list[int]:
    if not s:
        return list(range(10))
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = map(int, part.split("-"))
            out.extend(range(a, b + 1))
        else:
            out.append(int(part))
    return out


def datasets_of(cfg: dict, name: str | None) -> list[dict]:
    ds = cfg["datasets"]
    if name:
        ds = [d for d in ds if d["name"] == name]
        if not ds:
            sys.exit(f"dataset {name} not in config")
    return ds


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def families_for(variants: list[str]) -> list[str]:
    fams = []
    for v in variants:
        for f in VARIANTS[v]["families"]:
            if f not in fams:
                fams.append(f)
    return fams


def all_variants(cfg: dict, dname: str) -> list[str]:
    vs = list(cfg.get("variants", []))
    abl = cfg.get("ablations") or {}
    if dname in abl.get("datasets", []):
        vs += [v for v in abl.get("variants", []) if v not in vs]
    return vs


# ----------------------------------------------------------------------------- commands
def cmd_features(cfg, args):
    for d in datasets_of(cfg, args.dataset):
        ds = load_dataset(d["name"], cfg["data_root"], d.get("format", cfg.get("format", "tu")))
        fams = args.families.split(",") if args.families else families_for(all_variants(cfg, d["name"]))
        for fam in fams:
            if fam == "wl_labels" and not ds.has_node_labels:
                log(f"{ds.name}: no node labels, skipping wl_labels")
                continue
            b = get_block(ds, fam, cfg.get("features", {}), cfg["features_dir"], n_jobs=cfg.get("n_jobs", 1),
                          recompute=args.recompute)
            log(f"{ds.name}: {fam} {b.X.shape} ({b.meta.get('seconds', 0):.1f}s)")


def _prepare(cfg, d):
    ds = load_dataset(d["name"], cfg["data_root"], d.get("format", cfg.get("format", "tu")))
    ext = cfg.get("external_splits_dir")
    public = os.path.join(ext, d["splits"]) if (ext and d.get("splits")) else None
    if d.get("splits") and not (public and os.path.exists(public)):
        log(f"WARNING {ds.name}: public splits {public} not found; generating our own")
    splits, origin = load_splits(public, ds.y, os.path.join(cfg["splits_dir"], f"{ds.name}_splits.json"),
                                 seed=cfg.get("seed", 42))
    return ds, splits, origin


def cmd_evaluate(cfg, args):
    ev = dict(cfg.get("evaluation", {}))
    ev["seed"] = cfg.get("seed", 42)
    if args.trials:
        ev["trials"] = args.trials
    for d in datasets_of(cfg, args.dataset):
        ds, splits, origin = _prepare(cfg, d)
        ev_ds = dict(ev, **(d.get("evaluation") or {}))
        variants = args.variant.split(",") if args.variant else all_variants(cfg, ds.name)
        for v in variants:
            fams = VARIANTS[v]["families"]
            if "wl_labels" in fams and not ds.has_node_labels:
                log(f"{ds.name}: no node labels, skipping {v}")
                continue
            blocks = {f: get_block(ds, f, cfg.get("features", {}), cfg["features_dir"], n_jobs=cfg.get("n_jobs", 1))
                      for f in fams}
            prov = FeatureProvider(v, blocks)
            out_dir = os.path.join(cfg["results_dir"], ds.name, v)
            res = run_variant(prov, ds.y, splits, parse_folds(args.folds), ev_ds, out_dir,
                              n_jobs=cfg.get("n_jobs", 1), overwrite=args.overwrite,
                              extra={"dataset": ds.name, "variant": v, "splits": origin})
            accs = [r["test_acc"] for r in res]
            sd = np.std(accs, ddof=1) if len(accs) > 1 else 0.0
            log(f"{ds.name} {v}: acc {100 * np.mean(accs):.2f} ± {100 * sd:.2f} over {len(accs)} folds")


def cmd_sanity(cfg, args):
    os.makedirs(cfg["sanity_dir"], exist_ok=True)
    ev = dict(cfg.get("evaluation", {}))
    ev.update({"seed": cfg.get("seed", 42), "trials": args.perm_trials})
    for d in datasets_of(cfg, args.dataset):
        ds, splits, origin = _prepare(cfg, d)
        rep = {"dataset": ds.name, "source": ds.source, "splits": origin, "label_blocks": label_blocks(ds)}
        corr = {}
        for fam in ("bs", "tau"):
            b = get_block(ds, fam, cfg.get("features", {}), cfg["features_dir"], n_jobs=cfg.get("n_jobs", 1))
            corr[fam] = index_correlation(b.X, b.names)
        rep["index_correlation"] = corr
        rep["invariance"] = invariance(ds, ["bs", "tau"], cfg.get("features", {}), n_sample=args.inv_sample)
        rng = np.random.default_rng(cfg.get("seed", 42))
        y_perm = rng.permutation(ds.y)
        blocks = {f: get_block(ds, f, cfg.get("features", {}), cfg["features_dir"]) for f in VARIANTS[args.perm_variant]["families"]}
        res = run_variant(FeatureProvider(args.perm_variant, blocks), y_perm, splits, list(range(10)), ev,
                          os.path.join(cfg["sanity_dir"], ds.name, f"perm_{args.perm_variant}"),
                          n_jobs=cfg.get("n_jobs", 1), overwrite=True)
        accs = np.array([r["test_acc"] for r in res])
        maj = majority_rate(ds.y)
        rep["label_permutation"] = {"variant": args.perm_variant, "trials": args.perm_trials,
                                    "acc_mean": float(accs.mean()), "acc_std": float(accs.std()),
                                    "majority_rate": maj, "chance_uniform": 1 / len(set(ds.y.tolist())),
                                    "ok": bool(accs.mean() <= maj + 2 * accs.std() / np.sqrt(len(accs)) + 0.02)}
        rep["ok"] = (rep["label_permutation"]["ok"] and all(v["ok"] for v in rep["invariance"].values())
                     and max(c["max_abs_spearman"] for c in corr.values()) < 0.9)
        with open(os.path.join(cfg["sanity_dir"], f"{ds.name}.json"), "w") as f:
            json.dump(rep, f, indent=1, default=str)
        lp = rep["label_permutation"]
        log(f"{ds.name}: label runs={rep['label_blocks']['n_runs']} | max|rho| bs={corr['bs']['max_abs_spearman']:.2f} "
            f"tau={corr['tau']['max_abs_spearman']:.2f} | invariance "
            f"{'OK' if all(v['ok'] for v in rep['invariance'].values()) else 'FAIL'} | permuted labels "
            f"{100 * lp['acc_mean']:.1f}% (majority {100 * maj:.1f}%) -> {'OK' if rep['ok'] else 'CHECK'}")


def _fmt(rep: dict) -> str:
    parts = []
    for t, v in rep.items():
        txt = f"{t}={v['distinguished']}/{v['evaluated']}"
        if v.get("beyond_2fwl"):
            txt += f" [{len(v['beyond_2fwl'])} beyond 2-FWL: {v['beyond_2fwl']}]"
        parts.append(txt)
    return ", ".join(parts)


def cmd_expressivity(cfg, args):
    e = cfg.get("expressivity") or {}
    tests = (args.tests or ",".join(e.get("tests", ["1wl", "2fwl", "triangles", "bs", "bs_deg", "bs_rank"]))).split(",")
    r = int(e.get("r", 6))
    fmax = int(args.fwl_max_n or e.get("fwl_max_n", 64))
    out_dir = cfg.get("tables_dir", "tables")
    os.makedirs(out_dir, exist_ok=True)
    report = {}
    log("built-in pairs")
    for name, pairs in ex.builtin_pairs().items():
        report[name] = ex.evaluate_pairs(pairs, tests, r=r, fwl_max_n=fmax)
        log(f"  {name}: " + _fmt(report[name]))
    brec = args.brec or e.get("brec")
    if brec and os.path.exists(brec):
        parts, rel = ex.load_brec(brec)
        for name, pairs in parts.items():
            report[f"brec_{name}"] = ex.evaluate_pairs(pairs, tests, r=r, fwl_max_n=fmax)
            log(f"  BREC {name}: " + _fmt(report[f"brec_{name}"]))
        rel_tests = [t for t in tests if t != "2fwl"]
        report["brec_reliability"] = ex.evaluate_pairs(rel, rel_tests, r=r, fwl_max_n=fmax)
        log("  BREC reliability (must be 0): " + ", ".join(f"{t}={v['distinguished']}"
                                                          for t, v in report["brec_reliability"].items()))
    elif brec:
        log(f"BREC file {brec} not found; skipped")
    with open(os.path.join(out_dir, "expressivity.json"), "w") as f:
        json.dump(report, f, indent=1)
    log(f"written {os.path.join(out_dir, 'expressivity.json')}")


def cmd_tables(cfg, args):
    names = [d["name"] for d in cfg["datasets"]]
    for p in write_all(cfg["results_dir"], cfg["features_dir"], cfg["tables_dir"], datasets=names):
        log(f"written {p}")


def cmd_all(cfg, args):
    cmd_features(cfg, args)
    cmd_sanity(cfg, args)
    cmd_evaluate(cfg, args)
    cmd_expressivity(cfg, args)
    cmd_tables(cfg, args)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="bsgraph", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["features", "evaluate", "sanity", "expressivity", "tables", "all"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--dataset")
    ap.add_argument("--variant", help="comma-separated variant keys (default: all in config)")
    ap.add_argument("--families", help="features: comma-separated families")
    ap.add_argument("--folds", help="e.g. 0-9 or 0,3,5")
    ap.add_argument("--trials", type=int, help="override Optuna trials per fold")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--recompute", action="store_true", help="features: ignore cache")
    ap.add_argument("--perm-variant", default="bs_tau")
    ap.add_argument("--perm-trials", type=int, default=20)
    ap.add_argument("--inv-sample", type=int, default=100)
    ap.add_argument("--brec")
    ap.add_argument("--tests")
    ap.add_argument("--fwl-max-n", type=int)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    {"features": cmd_features, "evaluate": cmd_evaluate, "sanity": cmd_sanity, "expressivity": cmd_expressivity,
     "tables": cmd_tables, "all": cmd_all}[args.command](cfg, args)
