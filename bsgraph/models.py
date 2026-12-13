"""Classifiers, search spaces and pipelines.

Every preprocessing step that learns something (imputation, scaling, SMOTE) is
inside the pipeline, so it is fitted on the training part only.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier


class BlockStandardizer(BaseEstimator, TransformerMixin):
    """Impute + standardise the first ``n_dense`` columns of a CSR matrix, scale them by ``weight``,
    and leave the remaining (WL) columns untouched."""

    def __init__(self, n_dense: int = 0, weight: float = 1.0):
        self.n_dense = n_dense
        self.weight = weight

    def fit(self, X, y=None):
        D = X[:, :self.n_dense].toarray()
        self.imp_ = SimpleImputer(strategy="median", keep_empty_features=True).fit(D)
        self.sc_ = StandardScaler().fit(self.imp_.transform(D))
        return self

    def transform(self, X):
        D = self.sc_.transform(self.imp_.transform(X[:, :self.n_dense].toarray())) * self.weight
        return sp.hstack([sp.csr_matrix(D), X[:, self.n_dense:]]).tocsr()


def suggest(trial, kind: str, classifiers: list[str]) -> dict:
    """Sample a configuration with Optuna (conditional search space)."""
    p: dict = {"clf": trial.suggest_categorical("clf", classifiers)}
    c = p["clf"]
    if c == "dt":
        p["dt_max_depth"] = trial.suggest_int("dt_max_depth", 2, 32, log=True)
        p["dt_min_samples_leaf"] = trial.suggest_int("dt_min_samples_leaf", 1, 20)
        p["dt_criterion"] = trial.suggest_categorical("dt_criterion", ["gini", "entropy"])
    elif c == "rf":
        p["rf_n_estimators"] = trial.suggest_int("rf_n_estimators", 100, 500, step=50)
        p["rf_max_depth"] = trial.suggest_categorical("rf_max_depth", [None, 4, 8, 16, 32])
        p["rf_max_features"] = trial.suggest_categorical("rf_max_features", ["sqrt", "log2", 0.5])
        p["rf_min_samples_leaf"] = trial.suggest_int("rf_min_samples_leaf", 1, 10)
    elif c == "gb":
        p["gb_learning_rate"] = trial.suggest_float("gb_learning_rate", 1e-3, 0.3, log=True)
        p["gb_max_iter"] = trial.suggest_int("gb_max_iter", 100, 500, step=50)
        p["gb_max_leaf_nodes"] = trial.suggest_int("gb_max_leaf_nodes", 8, 64, log=True)
        p["gb_l2"] = trial.suggest_float("gb_l2", 1e-6, 1.0, log=True)
    elif c == "svm_lin":
        p["svmlin_C"] = trial.suggest_float("svmlin_C", 1e-3, 1e3, log=True)
    elif c == "svm_rbf":
        p["svmrbf_C"] = trial.suggest_float("svmrbf_C", 1e-2, 1e3, log=True)
        p["svmrbf_gamma"] = trial.suggest_float("svmrbf_gamma", 1e-4, 1.0, log=True)
    elif c == "mlp":
        p["mlp_width"] = trial.suggest_int("mlp_width", 32, 256, log=True)
        p["mlp_layers"] = trial.suggest_int("mlp_layers", 1, 2)
        p["mlp_alpha"] = trial.suggest_float("mlp_alpha", 1e-6, 1e-1, log=True)
        p["mlp_lr"] = trial.suggest_float("mlp_lr", 1e-4, 1e-2, log=True)
    if kind == "hybrid":
        p["hyb_weight"] = trial.suggest_float("hyb_weight", 0.1, 10.0, log=True)
    return p


def make_classifier(p: dict, seed: int):
    c = p["clf"]
    if c == "dt":
        return DecisionTreeClassifier(max_depth=p["dt_max_depth"], min_samples_leaf=p["dt_min_samples_leaf"],
                                      criterion=p["dt_criterion"], random_state=seed)
    if c == "rf":
        return RandomForestClassifier(n_estimators=p["rf_n_estimators"], max_depth=p["rf_max_depth"],
                                      max_features=p["rf_max_features"], min_samples_leaf=p["rf_min_samples_leaf"],
                                      random_state=seed, n_jobs=1)
    if c == "gb":
        return HistGradientBoostingClassifier(learning_rate=p["gb_learning_rate"], max_iter=p["gb_max_iter"],
                                              max_leaf_nodes=p["gb_max_leaf_nodes"], l2_regularization=p["gb_l2"],
                                              random_state=seed)
    if c == "svm_lin":
        return LinearSVC(C=p["svmlin_C"], dual="auto", max_iter=20000, random_state=seed)
    if c == "svm_rbf":
        return SVC(kernel="rbf", C=p["svmrbf_C"], gamma=p["svmrbf_gamma"], random_state=seed)
    if c == "mlp":
        return MLPClassifier(hidden_layer_sizes=(p["mlp_width"],) * p["mlp_layers"], alpha=p["mlp_alpha"],
                             learning_rate_init=p["mlp_lr"], max_iter=500, early_stopping=True,
                             random_state=seed)
    raise ValueError(c)


def make_pipeline(p: dict, kind: str, n_dense: int | None, seed: int, smote: bool = False):
    clf = make_classifier(p, seed)
    if kind == "dense":
        steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                 ("scale", StandardScaler())]
    elif kind == "sparse":
        steps = []
    elif kind == "hybrid":
        steps = [("block", BlockStandardizer(n_dense=n_dense, weight=p.get("hyb_weight", 1.0)))]
    else:
        raise ValueError(kind)
    if smote:
        from imblearn.over_sampling import SMOTE
        from imblearn.pipeline import Pipeline as ImbPipeline
        return ImbPipeline(steps + [("smote", SMOTE(random_state=seed)), ("clf", clf)])
    return Pipeline(steps + [("clf", clf)]) if steps else Pipeline([("clf", clf)])


def classifiers_for(kind: str, allowed: list[str] | None) -> list[str]:
    base = list({"dense": ["dt", "rf", "gb", "svm_lin", "svm_rbf", "mlp"]}.get(kind, ["svm_lin", "svm_rbf"]))
    if allowed:
        base = [c for c in base if c in allowed]
    if not base:
        raise ValueError(f"no classifier left for kind={kind}")
    return base
