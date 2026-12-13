# bsgraph: boundary-scale graph embeddings and leakage-free evaluation

Code, configuration and results for the paper

> **Boundary-scale graph embeddings and the Weisfeiler–Leman hierarchy.**
> Submitted to *Pattern Recognition Letters* (2026).

The boundary-scale model maps a graph with vertex–edge incidence matrix `M` to the sequence of
hypergraphs with incidence matrices `BS_s = (M Mᵀ)^(s−1) M` over 𝔽₂, s ≥ 1. This repository computes
learning-free embeddings from these matrices (𝔽₂-rank, degree, size and strength statistics, nuclear
norm), the baselines of the paper, a nested model-selection protocol on public splits, checks against
positional leakage, the expressivity tests of Table 1, the tables of Section 7 and the supplementary
tables. Section S8 (strong classical baseline on 41 TU benchmarks) has its own scripts in `s8/`. The folder
`verification/` contains an independent implementation that checks Tables 1 and 2.

## Installation

Python ≥ 3.10.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"
python -m pytest -q            # 79 tests, ~20 s
```

Dependencies: numpy, scipy, scikit-learn, networkx, pandas, optuna, imbalanced-learn, joblib, pyyaml; `shap` for
Section S8 (`pip install -e ".[s8]"`).
The paper used Python 3.15, NumPy 2.5, SciPy 1.18, NetworkX 3.7, scikit-learn 1.9, Optuna 5.1 and, for Section S8,
SHAP 0.54 on one desktop computer (Intel Core Ultra 9 285K, 64 GB RAM, Windows).

## Data

```bash
bash scripts/fetch_data.sh        # TU benchmarks, public splits of Errica et al., BREC
```

This places the TU datasets in `data/TU/NAME/NAME_*.txt`, the repository `gnn-comparison` (only its
split files are read) in `external/`, and `brec_v3.npy` in `external/BREC/`. On Windows, or without
bash, `python scripts/run_local.py --jobs 8` downloads the data and runs everything.

## Usage

Everything is controlled by `configs/paper.yaml` (datasets, variants, Optuna budget, paths).

```bash
python -m bsgraph features     --config configs/paper.yaml     # embeddings, cached in work/features
python -m bsgraph sanity       --config configs/paper.yaml     # leakage checks (Section 6)
python -m bsgraph evaluate     --config configs/paper.yaml     # nested protocol, 10 outer folds
python -m bsgraph expressivity --config configs/paper.yaml     # Table 1 (see below)
python -m bsgraph tables       --config configs/paper.yaml     # Table 2 and Tables S4, S7, S8 (LaTeX and CSV)
python -m bsgraph all          --config configs/paper.yaml     # all of the above
python -m bsgraph evaluate     --config configs/svm_only.yaml  # f_BS and f_BS+tau with SVMs only
python -m bsgraph tables       --config configs/svm_only.yaml  # -> work/tables_svm/all_folds.csv
```

Useful options: `--dataset NCI1`, `--variant bs,bs_tau`, `--folds 0-4`, `--trials 20`, `--overwrite`.
Results are stored per outer fold (`work/results/DATASET/VARIANT/fold_k.json`), so an interrupted run
resumes where it stopped. `scripts/run_queue_by_dataset.sh` runs the queue dataset by dataset.

## Results shipped with the repository

| Folder | Content |
| --- | --- |
| `work/tables/` | Final tables of the paper: `table3_main_*.tex` (Table 2), `table4_ablation_*.tex` (Supplementary Table S7), `table5_runtime.csv` (Supplementary Table S8; the file names keep the numbering of an earlier draft), `summary_acc.csv`, `summary_bacc.csv` and `all_folds.csv` (one row per dataset, variant and outer fold: accuracy, balanced accuracy, times, selected classifier, number of scales r and WL depth h) |
| `work/tables_svm/` | `all_folds.csv` of the SVM-only check (`configs/svm_only.yaml`; variants `bs` and `bs_tau` with linear and RBF SVMs only) |
| `work/splits/` | Stratified splits generated with seed 42 for the six datasets without public splits |
| `work/sanity/` | Leakage checks of the 13 datasets (class blocks, correlation with file position, invariance under reordering, permuted labels) |
| `work/tables/periodicity.csv` | Periodicity statistics of the 13 datasets (Supplementary Table S2). The columns `repeat_within_r_max_pct` and `repeat_within_4_pct` (share of graphs whose sequence repeats within the 8 scales of the embedding, s0 + p <= 8, and within 4) were added after the run with the same code (`bsgraph/tables.py`); they do not depend on the machine |
| `work/tables/extraction_times*.csv` | Single-threaded extraction times (Supplementary Table S8): `_cap8`, following the sequence up to scale 8; `_light`, degrees and strengths only; without suffix, up to 64 scales |
| `work/tables/significance.txt` | Output of `python scripts/significance.py` |
| `results/expressivity_brec/` | Separations of the 400 BREC pairs by each boundary-scale descriptor (degree and strength multisets, spectrum, 𝔽₂-rank), with the two scripts that compute and confirm them |
| `reference/expressivity.json` | Output of `python -m bsgraph expressivity --fwl-max-n 200` |
| `results/s8/` | Section S8: per-fold results of the 18,600 tasks, Shapley values and `analyse.txt` with every number of the section (see `s8/README.md`) |

The tables can be rebuilt from `all_folds.csv` alone, and the paired tests of Section 7 recomputed:

```bash
python scripts/tables_from_all_folds.py      # writes work/tables_rebuilt/; identical to work/tables/
python scripts/significance.py               # Wilcoxon over folds, Holm across datasets
```

## Where each result of the paper comes from

"S" marks the supplementary material.

| Paper | Source |
| --- | --- |
| Prop. 2 and the paragraph after it; Table S2 (periodicity) | `python -m bsgraph features` stores the pre-period and period of each graph; `work/tables/periodicity.csv` (eight workers) |
| Table 1, rows C₆ vs. 2C₃, random cubic, Shrikhande vs. rook, CFI(K₄) and CFI(K₃,₃), CSL: columns 1-WL, 2-FWL, triangles, 𝔽₂-rank, degrees | `python -m bsgraph expressivity`; `reference/expressivity.json` |
| Table 1, the same rows and the EXP row (600 pairs of Abboud et al.), every column including the spectrum | `verification/check_table1.py` (independent implementation; spectra decided exactly); output `verification/table1_check.log` |
| Table 1, BREC rows (degree and strength multisets, spectrum, rank, all) | `python results/expressivity_brec/verify_prl_claims.py BREC/brec_v3.npy`; output `verify_prl_claims.json`: 211, 272, 74 and 278 pairs. Reproduced independently by `verification/verify_brec.py`. `verify_prl_claims2.py BREC/brec_v3.npy` locates the scale at which the ranks of the four pairs beyond 2-FWL differ and confirms every spectral separation with exact integer traces (Section S5) |
| Table 1, column 2-FWL on BREC (270 pairs) | `python -m bsgraph expressivity --fwl-max-n 200`; also `reference/expressivity.json` |
| Section 5, f_BS keeps every BREC separation of Table 1 and separates 292 pairs with eight scales (Supplementary Section S5) | `python verification/check_fbs_brec.py brec_v3.npy results/expressivity_brec/verify_prl_claims.json` (`brec_v3.npy` from `BREC_data_all.zip` of the BREC repository); output `verification/fbs_brec.log`, `fbs_brec.json` |
| Supplementary Section S5, certified nuclear norms (1,850 pair-scales, $s\le8$) | `python verification/certify_nuclear_norms.py --brec-dir BREC/customize/Data/raw --max-scale 8 --out-dir verification/nuclear_norm_certificates` (python-flint); output `summary.json`, `pair_scale_certificates.csv` |
| Supplementary Section S5, pairs separated with k = 1, ..., 8 scales | `python verification/brec_scales.py BREC/brec_v3.npy`; output `verification/brec_scales.json` |
| Table 2 (accuracy) | `python -m bsgraph evaluate` and `tables`; `work/tables/table3_main_acc.tex` |
| Section 7, paired tests (one significant win and one loss against 1-WL; 7, 5 and 5 against degree histograms, LDP and NetLSD; ablations; SVM-only check) | `python scripts/significance.py` |
| Table S7 (ablations on the 13 datasets, Section S9) | `work/tables/table4_ablation_acc.tex`; tests with `python scripts/significance.py` |
| SVM-only check of f_BS and f_BS⊕τ (Section S9) | `configs/svm_only.yaml`; `work/tables_svm/all_folds.csv`; tests with `python scripts/significance.py` |
| Table S8, selection and training | `work/tables/table5_runtime.csv` |
| Table S8, extraction (BS and WL) | `python scripts/time_extraction.py --families bs,wl --s-cap 8` on an otherwise idle machine (the script uses one BLAS thread); `work/tables/extraction_times_cap8.csv` |
| Table S8, light variant (degrees and strengths only) | `python scripts/time_extraction.py --families bs --s-cap 8 --spectral-max-dim 0 --no-rank`; `work/tables/extraction_times_light.csv` |
| Section S9, extraction following the sequence up to 64 scales (285.6 s on DD, 990.8 s on REDDIT-BINARY) | `python scripts/time_extraction.py --families bs,wl` (default `s_cap` 64); `work/tables/extraction_times.csv` |
| Table S1 (benchmarks, class blocks) | `work/sanity/*.json` (`label_blocks`) and the TU files |
| Table S3 (sanity checks) | `python -m bsgraph sanity`; `work/sanity/*.json` |
| Table S4 (balanced accuracy on BZR and COX2) | `work/tables/table3_main_bacc.tex`, `summary_bacc.csv` |
| Section S8: Tables S5 and S6, "Scales and attribution", "Node labels" | `s8/` (see `s8/README.md`): `features.py`, `evaluate.py`, `collect.py`, then `analyse.py`; outputs in `results/s8/`, and `python s8/analyse.py --out results/s8 --emb none` recomputes `analyse.txt` from them |

## Implementation notes

* **Local indices.** The TU loader converts global node identifiers into local indices `0..n−1` of each
  graph and checks it. Sizing a matrix with a global identifier leaks the position of the graph in the
  file, and several TU files store graphs in class blocks.
* **Periodicity.** The sequence is iterated until a matrix repeats (hash of its bits) or up to `s_cap`
  scales; later scales are copied from the cycle, so every graph gives a vector of the same length. The
  embedding needs only `r_max` scales; `s_cap = 64` follows the sequence further only for the statistics of
  Table S2, and `s_cap = r_max` gives the same descriptors (`scripts/time_extraction.py --s-cap 8`).
* **𝔽₂-rank** by Gaussian elimination on bit-packed rows (not over ℤ or ℝ).
* **Nuclear norm** from the eigenvalues of the Gram matrix of the smaller side. If `min(n, m)` exceeds
  `spectral_max_dim`, it is left as NaN and imputed inside the pipeline.
* **Protocol.** Optuna (TPE) selects the classifier, its hyperparameters, the number of scales and, for WL
  variants, the number of iterations on an internal hold-out of each training fold only; the selected
  configuration is refitted with `n_refits` seeds and evaluated once on the test fold. Imputation and
  scaling are fitted on training data only.
* **GIN** is not run: the paper quotes Errica et al. on the datasets where their splits are used.
* **Reproducibility across machines.** With the same package versions, a rerun on another machine may change a
  few folds, because floating-point differences can steer the Optuna search. An earlier run of this code on two
  other computers reproduced NCI1, NCI109 and Mutagenicity fold by fold, gave mean accuracies up to 3.9 points
  apart on the other datasets, and changed the outcome of 5 of the 195 paired tests of `significance.py`.

## Citation and licence

Please cite the paper above (see `CITATION.cff`). The code is released under the MIT licence (see
`LICENSE`). The TU benchmarks, the splits of Errica et al. (GPL-3.0 repository, only its split files are
read) and BREC (MIT) are downloaded from their sources and not redistributed here.
