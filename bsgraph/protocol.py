"""Splits and nested evaluation (Errica et al., 2020).

Outer loop: stratified 10-fold CV (public splits where available).
Inner loop: model selection with Optuna (TPE) on the hold-out given by the
split file (``model_selection[0]``: ``train`` / ``validation``). The test fold
is never used for any decision. The selected configuration is retrained on the
whole outer training fold with ``n_refits`` seeds and evaluated once on the
test fold.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import optuna
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from .models import classifiers_for, make_pipeline, suggest
from .variants import FeatureProvider

optuna.logging.set_verbosity(optuna.logging.WARNING)


# ----------------------------------------------------------------------------- splits
def make_splits(y: np.ndarray, n_folds: int = 10, val_size: float = 0.1, seed: int = 42) -> list[dict]:
    """Errica-format splits: [{"test": [...], "model_selection": [{"train": [...], "validation": [...]}]}]."""
    out = []
    outer = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (tr, te) in enumerate(outer.split(np.zeros(len(y)), y)):
        inner = StratifiedShuffleSplit(n_splits=1, test_size=val_size, random_state=seed + k)
        itr, iva = next(inner.split(np.zeros(len(tr)), y[tr]))
        out.append({"test": te.tolist(),
                    "model_selection": [{"train": tr[itr].tolist(), "validation": tr[iva].tolist()}]})
    return out


def validate_splits(splits: list[dict], n: int) -> None:
    tests = [set(s["test"]) for s in splits]
    union = set().union(*tests)
    if union != set(range(n)):
        raise ValueError(f"test folds do not cover 0..{n - 1} (dataset size mismatch or wrong graph order?)")
    if sum(len(t) for t in tests) != n:
        raise ValueError("test folds overlap")
    for s, te in zip(splits, tests):
        ms = s["model_selection"][0]
        tr, va = set(ms["train"]), set(ms["validation"])
        if tr & te or va & te or tr & va:
            raise ValueError("train/validation/test overlap inside a fold")
        if tr | va | te != set(range(n)):
            raise ValueError("a fold does not use every graph exactly once")


def load_splits(path: str | None, y: np.ndarray, out_path: str, seed: int = 42) -> tuple[list[dict], str]:
    """Load public splits if ``path`` exists; otherwise generate and save them to ``out_path``."""
    if path and os.path.exists(path):
        with open(path) as f:
            splits = json.load(f)
        origin = f"public:{path}"
    elif os.path.exists(out_path):
        with open(out_path) as f:
            splits = json.load(f)
        origin = f"generated:{out_path}"
    else:
        splits = make_splits(y, seed=seed)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(splits, f)
        origin = f"generated:{out_path}"
    validate_splits(splits, len(y))
    return splits, origin


# ----------------------------------------------------------------------------- evaluation
def _score(metric: str, y_true, y_pred) -> float:
    return balanced_accuracy_score(y_true, y_pred) if metric == "balanced_accuracy" else accuracy_score(y_true, y_pred)


def evaluate_fold(provider: FeatureProvider, y: np.ndarray, split: dict, fold: int, cfg: dict) -> dict:
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    trials = int(cfg.get("trials", 100))
    metric = cfg.get("selection_metric", "accuracy")
    n_refits = int(cfg.get("n_refits", 3))
    seed = int(cfg.get("seed", 42))
    smote = bool(cfg.get("smote", False))
    kind = provider.kind
    clfs = classifiers_for(kind, cfg.get("classifiers"))
    test = np.asarray(split["test"])
    itr = np.asarray(split["model_selection"][0]["train"])
    iva = np.asarray(split["model_selection"][0]["validation"])
    train = np.concatenate([itr, iva])

    def params_from(trial) -> dict:
        p = suggest(trial, kind, clfs)
        if provider.spec.get("select_r"):
            p["r"] = trial.suggest_int("r", 1, provider.r_max())
        if provider.spec.get("select_h"):
            p["h"] = trial.suggest_int("h", 1, provider.h_max())
        return p

    def objective(trial):
        p = params_from(trial)
        X, n_dense = provider.build(p.get("r"), p.get("h"))
        est = make_pipeline(p, kind, n_dense, seed=seed, smote=smote)
        try:
            est.fit(X[itr], y[itr])
            return _score(metric, y[iva], est.predict(X[iva]))
        except (ValueError, np.linalg.LinAlgError) as e:  # e.g. SMOTE with tiny classes
            trial.set_user_attr("error", str(e))
            return 0.0

    t0 = time.perf_counter()
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed + fold))
    study.optimize(objective, n_trials=trials, catch=())
    t_search = time.perf_counter() - t0

    best = dict(study.best_trial.params)
    best.setdefault("clf", clfs[0])
    X, n_dense = provider.build(best.get("r"), best.get("h"))
    t1 = time.perf_counter()
    accs, baccs = [], []
    for k in range(n_refits):
        est = make_pipeline(best, kind, n_dense, seed=seed + k, smote=smote)
        est.fit(X[train], y[train])
        pred = est.predict(X[test])
        accs.append(accuracy_score(y[test], pred))
        baccs.append(balanced_accuracy_score(y[test], pred))
    t_refit = time.perf_counter() - t1
    return {"fold": fold, "best_params": best, "inner_score": study.best_value, "selection_metric": metric,
            "test_acc": float(np.mean(accs)), "test_acc_runs": accs, "test_bacc": float(np.mean(baccs)),
            "n_trials": trials, "seconds_search": t_search, "seconds_refit": t_refit,
            "n_train": int(train.size), "n_test": int(test.size)}


def run_variant(provider: FeatureProvider, y: np.ndarray, splits: list[dict], folds: list[int], cfg: dict,
                out_dir: str | None, n_jobs: int = 1, overwrite: bool = False, extra: dict | None = None) -> list[dict]:
    from joblib import Parallel, delayed

    todo = []
    results = []
    for k in folds:
        path = None if out_dir is None else os.path.join(out_dir, f"fold_{k}.json")
        if path and os.path.exists(path) and not overwrite:
            with open(path) as f:
                results.append(json.load(f))
        else:
            todo.append((k, path))
    paths = dict(todo)
    # results are written as soon as each fold finishes, so an interrupted run loses at most the folds in flight
    gen = Parallel(n_jobs=n_jobs, return_as="generator_unordered")(
        delayed(evaluate_fold)(provider, y, splits[k], k, cfg) for k, _ in todo)
    for res in gen:
        if extra:
            res.update(extra)
        path = paths[res["fold"]]
        if path:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(res, f, indent=1, default=str)
            os.replace(tmp, path)
        results.append(res)
    return sorted(results, key=lambda r: r["fold"])
