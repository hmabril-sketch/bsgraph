# Section S8: strong classical baseline on TU benchmarks

This folder recomputes Supplementary Section S8 (Tables S5 and S6, and the paragraphs "Scales and
attribution" and "Node labels"). It replaces the separate pipeline with which the section was first
computed, whose code was not kept; the descriptors and the protocol were rebuilt from its outputs and
checked against them (see "Fidelity" below).

## Steps

```bash
python s8/features.py --data data/TU --out work/s8/embeddings --n-jobs 16      # 41 datasets, downloads missing ones
python s8/evaluate.py --emb work/s8/embeddings --out work/s8/results --n-jobs 16
python s8/collect.py  --out work/s8/results --emb work/s8/embeddings
python s8/analyse.py  --out work/s8/results --emb work/s8/embeddings       # also saved as results/analyse.txt
```

* `features.py` writes `Embedding-NAME.csv` for each of the 41 datasets (graph number, the descriptors and the
  class) and appends the extraction time of each dataset to `extraction_times.csv`.
* `evaluate.py` runs every task (dataset, descriptor set, classifier, outer fold): 13 descriptor sets on the 41
  datasets (main study), 5 sets with the external baselines, and 2 sets with node and edge labels on the 11
  labelled datasets, each with random forest, gradient boosting and SVM; about 18,600 tasks. Each task is
  written to `results/folds/DATASET/SET/MODEL/fold_K.json` and skipped if it exists, so an interrupted run
  resumes where it stopped. If a worker process dies (a crash inside a library, or the operating system killing
  it), the tasks that were running are rerun, each in its own process, and the run goes on; a task that crashes
  twice on its own is listed in `results/failed_tasks.txt` (log in `results/crash_logs/`) and retried by the
  next run of the command. A Python error inside a task is written to `fold_K.error.txt` and does not stop the
  run. Every progress line estimates the time left from the times of the finished tasks.
  A second phase then computes the Shapley values of every fold of `STRONG_BASE_HY_HX` (random forest and
  gradient boosting): it refits the selected model, which is deterministic (`refit_matches` in the output
  checks it), and explains the test fold, each fold in its own process, so that a crash loses only that fold
  (`fold_K.shap.json`, log in `results/shap_logs/`). `--study main,ext,nl`, `--datasets` and `--limit` select
  part of the run, `--no-shap` skips the second phase, `--sequential` runs the tasks in one process for
  debugging, and `--trials 3` makes a quick smoke test (not for the paper).
* `collect.py` gathers the task files into `long_format_fold_results_A.csv` (main study),
  `long_format_fold_results_ext.csv`, `long_format_fold_results_nl.csv` and `oof_feature_importance.csv`, with
  the columns of the original pipeline, and reports missing folds.
* `analyse.py` prints every number of Section S8. The four `_MD` datasets are computed but left out of the
  analysis (`--exclude`), as in the paper: all their graphs are complete. It also saves the dataset statistics
  it needs (number of graphs, mean diameter, cycle rank and order, majority share) in `dataset_stats.csv`, which
  it reads when the embeddings are not available.
* `check_features.py --ref DIR` compares the descriptors with Embedding files of the original pipeline.

Each task uses one thread (the scripts set `OMP_NUM_THREADS=1` and the like); parallelism is over tasks.

## Results of the paper

`results/s8/` holds the outputs of the run reported in the paper (Intel Core Ultra 9 285K, Windows; versions
in `versions.txt`): the per-fold tables written by `collect.py` (`collect.txt` is its report: all 18,600 folds
present), `oof_feature_importance.csv`, `shap_folds.csv` (Shapley method and time of each of the 670 explained
folds; the refitted model matched the evaluated one on all of them), `nonconstant_features.csv` (features left
after removing the constant ones, per fold), the extraction times, `dataset_stats.csv` and `analyse.txt`.

```bash
python s8/analyse.py --out results/s8 --emb none     # rewrites results/s8/analyse.txt from the shipped files
```

## Protocol

As stated in Section S8: stratified nested cross-validation with seed 42; 10 outer and 5 inner folds and 25
Optuna (TPE) trials for datasets with at most 4000 graphs, 5 outer and 3 inner folds and 12 trials for the
larger ones, whose inner training is capped at 2500 graphs and whose final fit of SVM and gradient boosting is
capped at 6000. Median imputation, removal of constant features and standardisation are fitted inside each
training split; the inner objective is accuracy. Further details, recovered from the original results:

| Item | Value |
| --- | --- |
| Outer folds | `StratifiedKFold(k, shuffle=True, random_state=42)` |
| Inner folds | `StratifiedKFold(k, shuffle=True, random_state=42 + outer fold)` |
| Caps | `numpy.random.default_rng(42).choice(training indices, cap, replace=False)` |
| Sampler | `TPESampler(seed=42)`, a new study per task |
| Random forest | `n_estimators` 50–200 (step 50), `max_depth` 2–30, `min_samples_split` 2–10; `random_state=42` |
| Gradient boosting | `n_estimators` 50–150 (step 50), `learning_rate` 0.01–0.3 (log), `max_depth` 3–8; `random_state=42` |
| SVM | `C` 0.01–100 (log), `kernel` linear or RBF, `gamma` scale or auto (RBF only) |
| PR-AUC | average precision of the minority class of the outer training fold (class probability; SVM decision value) |
| Shapley values | descriptor set `STRONG_BASE_HY_HX`, random forest and gradient boosting, every outer test fold: interventional TreeSHAP with 100 training graphs as background (`default_rng(42 + fold)`), mean absolute value over the test graphs and over classes; for multiclass gradient boosting (ENZYMES, IMDB-MULTI, Synthie) permutation (Monte Carlo) estimates with the same background |

Descriptor sets: `BASE_ONLY` (5), `STRONG_BASE` (classical, 33), `HY_ONLY` (block, 24), `STRONG_BASE_HY` (57),
`STRONG_BASE_HY_HX` (71), `STRONG_BASE_HY_HX_RK` (79), `LEVEL_0`–`LEVEL_3` (base + one scale, 11),
`CUMUL_1`, `CUMUL_2` (base + the first two or three scales), `ALL_FEATURES` (base + four scales, 29); `LDP`,
`NETLSD` (50 each), `SF` (30), `LDP_HY_HX`, `NETLSD_HY_HX` (88); `STRONG_BASE_NL`, `STRONG_BASE_NL_HY_HX`
(classical, or classical + block + inter-scale, plus node-label frequencies, their entropy and edge-label
frequencies).

## Fidelity to the original pipeline

* **Descriptors.** On samples of 30 graphs (plus the largest) of the 38 datasets whose original Embedding files
  survive, every column agrees to 1e-6 except on graphs with more than about 1500 vertices (one graph of DD and
  one of PROTEINS in the samples), where the original estimated the shortest-path statistics from sampled
  sources and replaced the Laplacian energy by the standard deviation of the spectrum; both are exact here.
  Above 31, the two last LDP bin edges are not determined by the original outputs ([31, 127) and [127, ∞)
  here).
* **Protocol.** The first ten Optuna trials of each classifier reproduce exactly hyperparameter values that
  appear in the original results. With Optuna 3.6, which the original pipeline appears to have used, the
  selected hyperparameters and the test scores of the original folds are reproduced in most cases checked:
  random forest on MUTAG and BZR with every kind of descriptor set (classical, block, inter-scale, ranks,
  scales, LDP, NetLSD, spectrum, labels) and on ENZYMES, SVM and gradient boosting on MUTAG, and SVM on NCI109
  with the capped inner training; the Shapley values of the random forest coincide to 1e-16 (MUTAG, ENZYMES). The
  remaining differences come from floating-point ties between equivalent splits, which gradient boosting
  resolves differently across library versions, and from the subsample of the capped final fit of the
  largest datasets, which could not be recovered.
* **Analysis.** Run on the per-fold results of the original pipeline, `analyse.py` reproduces every number
  of Section S8 as first published (Tables S5 and S6, scales, Spearman correlations, Shapley shares, node
  labels).
* **Optuna version.** Optuna 4 and 5 propose different trials than Optuna 3 after the ten random start-up
  trials, so a run with them selects other hyperparameters in some folds; the protocol is otherwise the same.
* **Running time of the SVM.** On the 15 datasets with more than 4000 graphs the original pipeline tuned the
  SVM in 1 to 3 s per outer fold (at most 2.8 s over 1220 folds). Here a fold takes several minutes, almost all
  of it in one of the ten random start-up trials, the same in every task (linear kernel, C = 62.45), which
  converges slowly on these imbalanced data. The original therefore seems to have limited the SVM on the large
  datasets (for instance, its number of iterations) in a way that its outputs do not record; these scripts
  follow the protocol as described in the paper, without such a limit.
