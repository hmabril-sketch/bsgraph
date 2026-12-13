"""Nested evaluation of Supplementary Section S8.

    python s8/evaluate.py --emb work/s8/embeddings --out work/s8/results [--study main,ext,nl]
                          [--datasets A,B] [--n-jobs 16] [--limit N] [--no-shap] [--sequential]

Phase 1 runs every task (dataset, descriptor set, classifier, outer fold) and writes it to
``OUT/folds/DATASET/SET/MODEL/fold_K.json``; finished tasks are skipped, so the run can be stopped and resumed.
While a task runs, ``fold_K.json.started`` marks it.  If a worker process dies (a crash inside a library, or the
operating system killing it), the tasks that were running are rerun, each in its own process, to find the one
that crashed; the run then resumes.  A task that crashes twice on its own is skipped and listed in
``OUT/failed_tasks.txt`` (log in ``OUT/crash_logs``); the next run of the command tries it again.  A Python error
inside a task is written to ``fold_K.error.txt`` and the run goes on.
Phase 2 computes the Shapley values of descriptor set STRONG_BASE_HY_HX (random forest and gradient boosting)
for every finished fold: it refits the selected model, which is deterministic, and explains the test fold, each
fold in its own process (``fold_K.shap.json``; log in ``OUT/shap_logs``), so that a crash loses only that fold.
``python s8/collect.py`` then writes the per-fold tables used by ``s8/analyse.py``.

Protocol (Section S8): stratified nested cross-validation with seed 42; datasets with at most 4000 graphs use
10 outer and 5 inner folds and 25 Optuna (TPE) trials; larger ones 5 outer and 3 inner folds, 12 trials,
inner training capped at 2500 graphs and the final fit of SVM and gradient boosting at 6000.  Median
imputation, removal of constant features and standardisation are fitted inside each training split.  The
inner objective is accuracy.  Shapley values: mean absolute value of every descriptor over the outer test fold
(interventional TreeSHAP with 100 training graphs as background; permutation estimates for multiclass
gradient boosting).
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")                     # one thread per task; parallelism is over tasks

import argparse
import glob
import json
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

SEED = 42
BASE = ["gr-Cliques", "gr-Dist-Degree-Nodes", "gr-Betti0", "gr-Betti1", "gr-Norm-Frob"]
ST = ["st-deg-mean", "st-deg-std", "st-deg-skew", "st-deg-max-norm", "st-deg-entropy", "st-density",
      "st-deg-hist-0", "st-deg-hist-1", "st-deg-hist-2", "st-deg-hist-3", "st-clust-mean", "st-clust-std",
      "st-clust-max", "st-transitivity", "st-triangles-total", "st-triangles-per-edge", "st-assortativity",
      "st-lcc-frac", "st-cc-size-std", "st-cc-edge-frac", "st-sp-diameter", "st-sp-avg-path", "st-sp-global-eff",
      "st-nlap-lambda2", "st-nlap-lambdamax", "st-nlap-mean", "st-nlap-std", "st-nlap-energy"]
HY_NAMES = ["Hy-Dist-Degree-Nodes", "Hy-Betti0", "Hy-Betti1", "Hy-Norm-Nuc", "Hy-Dist-Strengh-Nodes", "Hy-Norm-Frob"]
LEVEL = {i: [f"{h} - {i}" for h in HY_NAMES] for i in range(4)}
HY = sum((LEVEL[i] for i in range(4)), [])
HX = [f"hx-chi-act-{i}" for i in range(4)] + [f"hx-drank-{s}" for s in ("base0", "01", "12", "23")] + \
     ["hx-nilp-step", "hx-rank-stab-step", "hx-nuc-ratio-01", "hx-nuc-ratio-12", "hx-nuc-ratio-23", "hx-dens-ratio-03"]
RK = [f"rk-{m}-{p}" for m in ("A", "L0") for p in (2, 3, 5, 7)]
LDP = [f"ldp-{i}" for i in range(50)]
NETLSD = [f"netlsd-{i}" for i in range(50)]
SF = [f"sf-{i}" for i in range(30)]
CLASSICAL = BASE + ST

SETS = {
    "BASE_ONLY": BASE, "STRONG_BASE": CLASSICAL, "HY_ONLY": HY, "STRONG_BASE_HY": CLASSICAL + HY,
    "STRONG_BASE_HY_HX": CLASSICAL + HY + HX, "STRONG_BASE_HY_HX_RK": CLASSICAL + HY + HX + RK,
    **{f"LEVEL_{i}": BASE + LEVEL[i] for i in range(4)},
    "CUMUL_1": BASE + LEVEL[0] + LEVEL[1], "CUMUL_2": BASE + LEVEL[0] + LEVEL[1] + LEVEL[2], "ALL_FEATURES": BASE + HY,
    "LDP": LDP, "NETLSD": NETLSD, "SF": SF, "LDP_HY_HX": LDP + HY + HX, "NETLSD_HY_HX": NETLSD + HY + HX,
    "STRONG_BASE_NL": None, "STRONG_BASE_NL_HY_HX": None,     # classical (+ block + inter-scale) + label columns
}
STUDIES = {
    "main": ["BASE_ONLY", "STRONG_BASE", "HY_ONLY", "STRONG_BASE_HY", "STRONG_BASE_HY_HX", "STRONG_BASE_HY_HX_RK",
             "LEVEL_0", "LEVEL_1", "LEVEL_2", "LEVEL_3", "CUMUL_1", "CUMUL_2", "ALL_FEATURES"],
    "ext": ["LDP", "NETLSD", "SF", "LDP_HY_HX", "NETLSD_HY_HX"],
    "nl": ["STRONG_BASE_NL", "STRONG_BASE_NL_HY_HX"],
}
NL_DATASETS = ["BZR", "COX2", "DHFR", "ENZYMES", "MCF-7", "MOLT-4", "MUTAG", "Mutagenicity", "NCI1", "NCI109", "PROTEINS"]
MODELS = ["RF", "GBC", "SVC"]
SHAP_SET, SHAP_MODELS, SHAP_BACKGROUND, SHAP_MAX = "STRONG_BASE_HY_HX", ("RF", "GBC"), 100, 100000


def columns(set_name: str, df: pd.DataFrame) -> list[str]:
    if set_name.startswith("STRONG_BASE_NL"):
        nl = [c for c in df.columns if c.startswith("nl-")]
        return CLASSICAL + nl + (HY + HX if set_name.endswith("HY_HX") else [])
    return SETS[set_name]


def protocol(n_graphs: int) -> dict:
    if n_graphs <= 4000:
        return dict(k_outer=10, k_inner=5, trials=25, inner_cap=None, final_cap=None)
    return dict(k_outer=5, k_inner=3, trials=12, inner_cap=2500, final_cap=6000)


def make_model(name: str, p: dict):
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.svm import SVC
    if name == "RF":
        return RandomForestClassifier(n_estimators=p["n_estimators"], max_depth=p["max_depth"],
                                      min_samples_split=p["min_samples_split"], random_state=SEED, n_jobs=1)
    if name == "GBC":
        return GradientBoostingClassifier(n_estimators=p["n_estimators"], learning_rate=p["learning_rate"],
                                          max_depth=p["max_depth"], random_state=SEED)
    return SVC(C=p["C"], kernel=p["kernel"], gamma=p.get("gamma", "scale"), random_state=SEED)


def suggest(trial, name: str) -> dict:
    if name == "RF":
        return dict(n_estimators=trial.suggest_int("n_estimators", 50, 200, step=50),
                    max_depth=trial.suggest_int("max_depth", 2, 30),
                    min_samples_split=trial.suggest_int("min_samples_split", 2, 10))
    if name == "GBC":
        return dict(n_estimators=trial.suggest_int("n_estimators", 50, 150, step=50),
                    learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                    max_depth=trial.suggest_int("max_depth", 3, 8))
    p = dict(C=trial.suggest_float("C", 0.01, 100.0, log=True), kernel=trial.suggest_categorical("kernel", ["linear", "rbf"]))
    if p["kernel"] == "rbf":
        p["gamma"] = trial.suggest_categorical("gamma", ["scale", "auto"])
    return p


from sklearn.base import BaseEstimator, TransformerMixin  # noqa: E402


class DropConstant(TransformerMixin, BaseEstimator):
    """Removes the features that are constant on the training data (as VarianceThreshold(0)).  If none varies
    (SYNTHETIC: all its graphs have the same structure), it keeps the first one, so the classifier predicts a
    constant, as in the original pipeline (balanced accuracy 0.5), instead of raising an error."""

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        varying = X.max(axis=0) > X.min(axis=0)
        self.n_varying_ = int(varying.sum())
        self.support_ = varying if self.n_varying_ else np.arange(X.shape[1]) == 0
        return self

    def transform(self, X):
        return np.asarray(X, dtype=np.float64)[:, self.support_]

    def get_support(self):
        return self.support_


def pipeline(model):
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("const", DropConstant()),
                     ("scale", StandardScaler()), ("clf", model)])


def capped(idx: np.ndarray, cap: int | None) -> np.ndarray:
    """At most `cap` training graphs, drawn uniformly without replacement (as in the original pipeline)."""
    if cap is None or len(idx) <= cap:
        return idx
    return np.random.default_rng(SEED).choice(idx, cap, replace=False)


def minority_scores(pipe, X, minority):
    """Score of the minority class: class probability for the tree ensembles, decision value for the SVM."""
    clf = pipe.named_steps["clf"]
    k = int(np.flatnonzero(clf.classes_ == minority)[0])
    if type(clf).__name__ != "SVC":
        return pipe.predict_proba(X)[:, k]
    d = pipe.decision_function(X)
    if d.ndim == 1:
        return d if k == 1 else -d
    return d[:, k]


def shap_means(pipe, Xte: np.ndarray, Xtr: np.ndarray, cols: list[str], model: str, fold: int) -> tuple[dict, str]:
    """Mean absolute Shapley value of every descriptor over the test fold (0 for descriptors dropped as constant).

    Interventional TreeSHAP with 100 training graphs as background (this reproduces the original values);
    for multiclass gradient boosting, which TreeSHAP does not support, permutation (Monte Carlo) estimates with
    the same background.  Multiclass values are averaged over the classes.
    """
    import shap
    pre, clf = pipe[:-1], pipe.named_steps["clf"]
    kept = np.asarray(cols)[~np.isnan(pipe.named_steps["impute"].statistics_)]      # all-NaN columns are dropped
    kept = kept[pipe.named_steps["const"].get_support()]
    T, B = pre.transform(Xte), pre.transform(Xtr)
    B = B[np.random.default_rng(SEED + fold).choice(len(B), min(SHAP_BACKGROUND, len(B)), replace=False)]
    if len(T) > SHAP_MAX:
        T = T[np.sort(np.random.default_rng(SEED).choice(len(T), SHAP_MAX, replace=False))]
    if model == "GBC" and len(clf.classes_) > 2:
        S = shap.PermutationExplainer(clf.predict_proba, B, seed=SEED)(T, silent=True).values
        method = "mc_shapley_fallback"
    else:
        S = shap.TreeExplainer(clf, data=B, feature_perturbation="interventional").shap_values(
            T, check_additivity=False)
        method = "TreeSHAP"
    S = np.abs(np.asarray(S))
    if S.ndim == 3:                                   # (n, features, classes) or (classes, n, features)
        S = S.mean(axis=2) if S.shape[1] == len(kept) else S.mean(axis=0)
    out = dict.fromkeys(cols, 0.0)
    out.update({c: float(v) for c, v in zip(kept, S.mean(axis=0))})
    return out, method


def task_data(emb_dir: str, dataset: str, set_name: str, fold: int):
    df = pd.read_csv(os.path.join(emb_dir, f"Embedding-{dataset}.csv"))
    y = df["y"].to_numpy()
    cols = columns(set_name, df)
    X = df[cols].to_numpy(np.float64)
    pr = protocol(len(df))
    tr, te = list(StratifiedKFold(pr["k_outer"], shuffle=True, random_state=SEED).split(X, y))[fold]
    return X, y, cols, pr, tr, te


def fold_path(out_dir: str, dataset: str, set_name: str, model: str, fold: int, suffix: str = ".json") -> str:
    return os.path.join(out_dir, "folds", dataset, set_name, model, f"fold_{fold}{suffix}")


def run_task(emb_dir: str, out_dir: str, dataset: str, set_name: str, model: str, fold: int,
             trials: int | None = None) -> str:
    import optuna
    from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, f1_score
    from sklearn.model_selection import cross_val_score
    warnings.filterwarnings("ignore")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    path = fold_path(out_dir, dataset, set_name, model, fold)
    if os.path.exists(path):
        return "skip"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".started", "w") as fh:          # left behind if the process dies: shows what was running
        fh.write(time.strftime("%Y-%m-%d %H:%M:%S"))
    X, y, cols, pr, tr, te = task_data(emb_dir, dataset, set_name, fold)
    tune = capped(tr, pr["inner_cap"])
    inner = StratifiedKFold(pr["k_inner"], shuffle=True, random_state=SEED + fold)

    def objective(trial):
        p = suggest(trial, model)
        return float(cross_val_score(pipeline(make_model(model, p)), X[tune], y[tune], cv=inner,
                                     scoring="accuracy", error_score=0.0).mean())

    t0, c0 = time.perf_counter(), time.process_time()
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=trials or pr["trials"])
    t_tune, t_tune_cpu = time.perf_counter() - t0, time.process_time() - c0
    best = dict(study.best_params)
    fit_idx = capped(tr, pr["final_cap"]) if model in ("SVC", "GBC") else tr
    c0 = time.process_time()
    pipe = pipeline(make_model(model, best)).fit(X[fit_idx], y[fit_idx])
    t_fit = time.process_time() - c0
    p0 = time.perf_counter()
    pred = pipe.predict(X[te])
    pred_us = (time.perf_counter() - p0) / len(te) * 1e6
    labels, counts = np.unique(y[tr], return_counts=True)
    minority = labels[np.argmin(counts)]
    majority = labels[np.argmax(counts)]
    try:
        pr_auc = float(average_precision_score(y[te] == minority, minority_scores(pipe, X[te], minority)))
    except Exception:
        pr_auc = float("nan")
    rec = dict(dataset=dataset, model=model, feature_set=set_name, effective_bss_mode=set_name, repeat=0, fold=fold,
               k_outer=pr["k_outer"], n_train=int(len(tr)), n_test=int(len(te)), fast_mode=pr["inner_cap"] is not None, inner_metric="accuracy",
               accuracy=float(accuracy_score(y[te], pred)), balanced_accuracy=float(balanced_accuracy_score(y[te], pred)),
               macro_f1=float(f1_score(y[te], pred, average="macro")), pr_auc_minority=pr_auc,
               dummy_majority_acc=float((y[te] == majority).mean()),
               num_features_used=len(cols), t_tune_cpu_s=t_tune_cpu, t_tune_wall_s=t_tune, t_fit_cpu_s=t_fit,
               pred_us_per_sample=pred_us, best_params=json.dumps(best),
               num_features_nonconstant=pipe.named_steps["const"].n_varying_)
    with open(path + ".tmp", "w") as fh:
        json.dump(rec, fh)
    os.replace(path + ".tmp", path)
    try:
        os.remove(path + ".started")
    except FileNotFoundError:
        pass
    return f"{dataset} {set_name} {model} {fold}: bacc {rec['balanced_accuracy']:.3f} ({t_tune:.0f}+{t_fit:.0f} s)"


def shap_task(emb_dir: str, out_dir: str, dataset: str, model: str, fold: int) -> None:
    """Shapley values of one fold: refit the selected model (deterministic) and explain the test fold."""
    from sklearn.metrics import balanced_accuracy_score
    warnings.filterwarnings("ignore")
    rec = json.load(open(fold_path(out_dir, dataset, SHAP_SET, model, fold)))
    X, y, cols, pr, tr, te = task_data(emb_dir, dataset, SHAP_SET, fold)
    fit_idx = capped(tr, pr["final_cap"]) if model in ("SVC", "GBC") else tr
    t0 = time.perf_counter()
    pipe = pipeline(make_model(model, json.loads(rec["best_params"]))).fit(X[fit_idx], y[fit_idx])
    same = abs(balanced_accuracy_score(y[te], pipe.predict(X[te])) - rec["balanced_accuracy"]) < 1e-12
    values, method = shap_means(pipe, X[te], X[tr], cols, model, fold)
    out = dict(dataset=dataset, model=model, feature_set=SHAP_SET, fold=fold, shap=values, shap_method=method,
               refit_matches=bool(same), seconds=time.perf_counter() - t0)
    path = fold_path(out_dir, dataset, SHAP_SET, model, fold, ".shap.json")
    with open(path + ".tmp", "w") as fh:
        json.dump(out, fh)
    os.replace(path + ".tmp", path)
    print(f"{dataset} {model} {fold}: {method}, {out['seconds']:.0f} s, refit matches: {same}", flush=True)


def shap_phase(emb_dir: str, out_dir: str, n_jobs: int, datasets: list[str] | None) -> int:
    """Shapley values of every finished fold of SHAP_SET, each in its own process (a crash loses only that fold)."""
    import subprocess
    from concurrent.futures import ThreadPoolExecutor, as_completed
    todo = []
    for model in SHAP_MODELS:
        for f in glob.glob(os.path.join(out_dir, "folds", "*", SHAP_SET, model, "fold_*.json")):
            if f.endswith(".shap.json") or os.path.exists(f[:-5] + ".shap.json"):
                continue
            r = json.load(open(f))
            if (datasets and r["dataset"] not in datasets) or r.get("shap"):       # inline values of older runs
                continue
            todo.append((r["n_test"] * (3 if model == "RF" else 1), r["dataset"], model, r["fold"]))
    todo = [t[1:] for t in sorted(todo, reverse=True)]
    print(f"Shapley values: {len(todo)} folds to explain with {n_jobs} processes", flush=True)
    if not todo:
        return 0
    logs = os.path.join(out_dir, "shap_logs")
    os.makedirs(logs, exist_ok=True)

    def one(t):
        ds, model, fold = t
        log = os.path.join(logs, f"{ds}_{model}_fold{fold}.log")
        with open(log, "w") as fh:
            rc = subprocess.run([sys.executable, "-X", "faulthandler", os.path.abspath(__file__), "--shap-one",
                                 emb_dir, out_dir, ds, model, str(fold)], stdout=fh, stderr=subprocess.STDOUT).returncode
        return t, rc, log

    failed, done, t0 = [], 0, time.time()
    with ThreadPoolExecutor(n_jobs) as ex:
        for fut in as_completed([ex.submit(one, t) for t in todo]):
            t, rc, log = fut.result()
            done += 1
            if rc != 0:
                failed.append(t)
                print(f"FAILED {' '.join(map(str, t))} (exit code {rc}); see {log}", flush=True)
            if done % 10 == 0 or done == len(todo):
                print(f"[{time.strftime('%H:%M:%S')}] Shapley values {done}/{len(todo)}, {(time.time() - t0) / 3600:.2f} h",
                      flush=True)
    print("Shapley values: all done" if not failed else f"Shapley values: {len(failed)} folds failed: {failed}",
          flush=True)
    return len(failed)


def safe_run_task(emb_dir: str, out_dir: str, dataset: str, set_name: str, model: str, fold: int,
                  trials: int | None = None) -> str:
    """run_task, but a Python error is written to fold_K.error.txt instead of stopping the run."""
    try:
        return run_task(emb_dir, out_dir, dataset, set_name, model, fold, trials=trials)
    except Exception:
        import traceback
        path = fold_path(out_dir, dataset, set_name, model, fold)
        if os.path.exists(path):                       # finished after all (e.g. a duplicate run after a crash)
            return f"{dataset} {set_name} {model} {fold}: finished"
        with open(fold_path(out_dir, dataset, set_name, model, fold, ".error.txt"), "w") as fh:
            fh.write(traceback.format_exc())
        if os.path.exists(path + ".started"):
            os.remove(path + ".started")
        return f"ERROR {dataset} {set_name} {model} {fold} (see fold_{fold}.error.txt)"


def started_tasks(out_dir: str) -> list[tuple]:
    """Tasks with a .started mark and no result: those running when a worker died (or stale marks)."""
    out = []
    for f in glob.glob(os.path.join(out_dir, "folds", "*", "*", "*", "fold_*.json.started")):
        if os.path.exists(f[:-len(".started")]):
            os.remove(f)
            continue
        model_dir = os.path.dirname(f)
        set_dir = os.path.dirname(model_dir)
        fold = int(os.path.basename(f)[len("fold_"):-len(".json.started")])
        out.append((os.path.basename(os.path.dirname(set_dir)), os.path.basename(set_dir), os.path.basename(model_dir), fold))
    return sorted(out)


def run_isolated(emb_dir: str, out_dir: str, todo: list[tuple], n_jobs: int, trials: int | None) -> list[tuple]:
    """Run each task in its own process (up to n_jobs at a time); return those whose process died."""
    import subprocess
    from concurrent.futures import ThreadPoolExecutor
    logs = os.path.join(out_dir, "crash_logs")
    os.makedirs(logs, exist_ok=True)

    def one(t):
        log = os.path.join(logs, "{}_{}_{}_fold{}.log".format(*t))
        cmd = [sys.executable, "-X", "faulthandler", os.path.abspath(__file__), "--one", emb_dir, out_dir,
               *map(str, t)] + ([str(trials)] if trials else [])
        with open(log, "w") as fh:
            rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
        return t, rc, log

    died = []
    with ThreadPoolExecutor(max(1, min(n_jobs, len(todo)))) as ex:
        for t, rc, log in ex.map(one, todo):
            ok = os.path.exists(fold_path(out_dir, *t))
            print(f"    {' '.join(map(str, t))}: " + ("finished" if ok else f"process died (exit code {rc}); see {log}"),
                  flush=True)
            if not ok:
                path = fold_path(out_dir, *t)
                if os.path.exists(path + ".started"):
                    os.remove(path + ".started")
                if not os.path.exists(fold_path(out_dir, *t, ".error.txt")):
                    died.append(t)
    return died


def hm(seconds: float) -> str:
    return f"{seconds / 3600:.1f} h" if seconds >= 3600 else f"{seconds / 60:.0f} min"


def predicted_seconds(out_dir: str, T: list[tuple], cost: dict) -> dict:
    """Expected time of every task, from the finished ones: same dataset, set and model if any fold is done;
    otherwise same dataset and model, scaled by the cost model; otherwise the classifier's time per unit of cost."""
    done = {}
    for f in glob.glob(os.path.join(out_dir, "folds", "*", "*", "*", "fold_*.json")):
        if f.endswith(".shap.json"):
            continue
        try:
            r = json.load(open(f))
            done[(r["dataset"], r["feature_set"], r["model"], r["fold"])] = r["t_tune_wall_s"] + r["t_fit_cpu_s"]
        except Exception:
            continue
    by_set, by_dm, by_m = {}, {}, {}
    for t, sec in done.items():
        if t not in cost:
            continue
        by_set.setdefault(t[:3], []).append(sec)
        by_dm.setdefault((t[0], t[2]), []).append((sec, cost[t]))
        by_m.setdefault(t[2], []).append((sec, cost[t]))
    ratio = lambda v: sum(a for a, _ in v) / max(sum(c for _, c in v), 1e-12)
    default = ratio(sum(by_m.values(), [])) if by_m else None
    out = {}
    for t in T:
        if t in done:
            out[t] = done[t]
        elif t[:3] in by_set:
            out[t] = float(np.mean(by_set[t[:3]]))
        elif (t[0], t[2]) in by_dm:
            out[t] = ratio(by_dm[(t[0], t[2])]) * cost[t]
        elif t[2] in by_m:
            out[t] = ratio(by_m[t[2]]) * cost[t]
        else:
            out[t] = (default or 1e-6) * cost[t]
    return out


def tasks(emb_dir: str, studies: list[str], datasets: list[str] | None, with_cost: bool = False):
    """All (dataset, set, model, fold) tasks, the most expensive first so that the slowest ones do not end last."""
    out = []
    for f in sorted(os.listdir(emb_dir)):
        if not (f.startswith("Embedding-") and f.endswith(".csv")):
            continue
        ds = f[len("Embedding-"):-4]
        if datasets and ds not in datasets:
            continue
        head = pd.read_csv(os.path.join(emb_dir, f), nrows=0).columns
        y = pd.read_csv(os.path.join(emb_dir, f), usecols=["y"])["y"]
        n, n_classes = len(y), y.nunique()
        k = protocol(n)["k_outer"]
        for st in studies:
            if st == "nl" and ds not in NL_DATASETS:
                continue
            for s in STUDIES[st]:
                width = len(columns(s, pd.DataFrame(columns=head))) ** 0.5
                for m in MODELS:
                    pr = protocol(n)
                    n_tune = min(0.9 * n, pr["inner_cap"] or n) * (pr["k_inner"] - 1) / pr["k_inner"]
                    factor = {"RF": 1.0, "GBC": 3.0 * (n_classes if n_classes > 2 else 1), "SVC": 0.5}[m]
                    cost = (pr["trials"] * pr["k_inner"] * n_tune + 0.9 * n) * factor * width
                    out.extend((cost, ds, s, m, fold) for fold in range(k))
    out.sort(key=lambda t: -t[0])
    if with_cost:
        return [t[1:] for t in out], {t[1:]: t[0] for t in out}
    return [t[1:] for t in out]


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--shap-one":                # internal: one fold, own process
        emb, out, ds, model, fold = sys.argv[2:7]
        shap_task(emb, out, ds, model, int(fold))
        return
    if len(sys.argv) > 1 and sys.argv[1] == "--one":                     # internal: one task, own process
        emb, out, ds, set_name, model, fold = sys.argv[2:8]
        trials = int(sys.argv[8]) if len(sys.argv) > 8 else None
        print(safe_run_task(emb, out, ds, set_name, model, int(fold), trials=trials), flush=True)
        return
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--emb", default="work/s8/embeddings")
    ap.add_argument("--out", default="work/s8/results")
    ap.add_argument("--study", default="main,ext,nl")
    ap.add_argument("--datasets", default=None)
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="run at most this many tasks (for testing)")
    ap.add_argument("--trials", type=int, default=None, help="override the number of Optuna trials (for testing)")
    ap.add_argument("--no-shap", action="store_true", help="skip the Shapley values (second phase)")
    ap.add_argument("--sequential", action="store_true", help="run the tasks one by one in this process (debugging)")
    ap.add_argument("--max-restarts", type=int, default=100, help="stop after this many worker crashes")
    a = ap.parse_args()
    from joblib import Parallel, delayed
    datasets = a.datasets.split(",") if a.datasets else None
    T, cost = tasks(a.emb, a.study.split(","), datasets, with_cost=True)
    stale = started_tasks(a.out)                       # marks left by a run that was stopped or crashed
    for t in stale:
        os.remove(fold_path(a.out, *t) + ".started")
    for f in glob.glob(os.path.join(a.out, "folds", "*", "*", "*", "fold_*.error.txt")):
        os.remove(f)                                   # errors of earlier runs: those tasks are tried again
    todo = [t for t in T if not os.path.exists(fold_path(a.out, *t))]
    n_done = len(T) - len(todo)
    if a.limit is not None:
        todo = todo[:a.limit]
    pred = predicted_seconds(a.out, T, cost)
    print(f"{len(T)} tasks, {n_done} already done; running {len(todo)} with {a.n_jobs} processes; "
          f"expected time from the finished tasks: about {hm(sum(pred[t] for t in todo) / a.n_jobs)}", flush=True)
    t0, done, done_pred = time.time(), 0, 0.0
    errors, failed, crashes = [], [], 0
    left = list(todo)
    while left:
        runs = ((safe_run_task(a.emb, a.out, *t, trials=a.trials) for t in left) if a.sequential else
                Parallel(n_jobs=a.n_jobs, return_as="generator_unordered", batch_size=1)(
                    delayed(safe_run_task)(a.emb, a.out, *t, trials=a.trials) for t in left))
        try:
            for msg in runs:
                done += 1
                if msg.startswith("ERROR"):
                    errors.append(msg)
                    print(msg, flush=True)
                key = tuple(msg.split(":")[0].split()) if not msg.startswith(("ERROR", "skip")) else None
                if key:
                    key = (*key[:3], int(key[3]))
                    done_pred += pred.get(key, 0.0)
                if done % 25 == 0 or done == len(todo):
                    el = time.time() - t0
                    rest = sum(pred[t] for t in left if not os.path.exists(fold_path(a.out, *t)))
                    speed = done_pred / el if done_pred > 0 else a.n_jobs
                    print(f"[{time.strftime('%H:%M:%S')}] {done}/{len(todo)} tasks, {el / 3600:.2f} h, "
                          f"about {hm(rest / speed)} left | last: {msg}", flush=True)
            break
        except Exception as e:                         # a worker process died
            crashes += 1
            running = started_tasks(a.out)
            print(f"\n[{time.strftime('%H:%M:%S')}] WORKER DIED ({crashes}): {type(e).__name__}: {str(e)[:200]}\n"
                  f"Rerunning the {len(running)} tasks that were running, each in its own process:", flush=True)
            died = run_isolated(a.emb, a.out, running, a.n_jobs, a.trials)
            if died:
                print("Second attempt for the tasks whose process died:", flush=True)
                died = run_isolated(a.emb, a.out, died, a.n_jobs, a.trials)
            failed += died
            if failed:
                with open(os.path.join(a.out, "failed_tasks.txt"), "w") as fh:
                    fh.write("".join(f"{' '.join(map(str, t))}\n" for t in failed))
            done += len(running) - len(died)
            left = [t for t in left if not os.path.exists(fold_path(a.out, *t)) and t not in failed
                    and not os.path.exists(fold_path(a.out, *t, ".error.txt"))]
            if crashes >= a.max_restarts:
                print(f"STOPPED after {crashes} worker crashes; run the same command again to continue.", flush=True)
                sys.exit(1)
            print(f"Resuming with {len(left)} tasks.\n", flush=True)
    if errors or failed:
        print(f"\nFinished with {len(errors)} tasks with a Python error (fold_K.error.txt) and {len(failed)} that "
              f"crashed on their own (failed_tasks.txt):", flush=True)
        for m in errors:
            print("   ", m, flush=True)
        for t in failed:
            print("    crashed:", " ".join(map(str, t)), flush=True)
        print("Run the same command again to retry them.", flush=True)
    if not a.no_shap and SHAP_SET in STUDIES["main"] and "main" in a.study.split(","):
        sys.exit(1 if shap_phase(a.emb, a.out, a.n_jobs, datasets) else 0)


if __name__ == "__main__":
    main()
