# Independent verification of Tables 1 and 2

The scripts in this folder are written from the definitions in the paper. They share no code with
`bsgraph` and depend only on numpy, scipy and networkx. Run them with `python3 -I`.

| Script | What it checks | Output |
| --- | --- | --- |
| `check_table1.py . GRAPHSAT.txt` | Table 1, rows C₆ vs. 2C₃, random cubic, Shrikhande vs. rook, CFI(K₄) and CFI(K₃,₃), CSL and EXP, every column. The pairs are built with the same networkx calls as `bsgraph/expressivity.py` (NetworkX 3.7). EXP is `Data/EXP/GRAPHSAT.txt` of github.com/ralphabb/GNN-RNI, where graphs 2i and 2i+1 form pair i. About 20 s | `table1_check.log` |
| `verify_brec.py brec_v3.npy OUT` | Table 1, BREC rows: all 400 pairs and the 400 reliability pairs, with 1-WL, exact 2-FWL and every boundary-scale descriptor for s ≤ 6. About 35 s on two cores | `OUT/brec_pairs.jsonl` |
| `summarize.py OUT/brec_pairs.jsonl` | The BREC rows of Table 1, by category | `brec_summary.txt` |
| `certify_rank_pairs.py brec_v3.npy OUT.json` | The four pairs beyond 2-FWL separated by the 𝔽₂-rank (124, 343, 398, 399): the scale at which the ranks differ, and exact proofs that degrees and strengths coincide, and spectra too except for the strongly regular pair 124, which the spectrum also separates (at s = 2) | `rank_pairs_certificate.json` |
| `export_certificates.py OUT` | Spectral certificates (the smallest k with tr((BS_s BS_sᵀ)^k) different), ranks per scale and separations per pair, as CSV files | CSV files in `OUT` |
| `check_table2.py ../work/tables/all_folds.csv main.tex` | The 114 cells of Table 2 against the manuscript, and the paired tests of Section 7 (Wilcoxon over the ten folds, Holm across datasets) | `table2_check.log` |

`bsinv.py` is the library behind these scripts. It provides:
- BS_s over 𝔽₂.
- The exact 𝔽₂-rank.
- Exact degree, size and strength multisets.
- Exact 1-WL, 2-FWL and 3-FWL.
- The CFI construction.
- Exact spectral decisions:
  - A power sum tr(G^k) that differs modulo a prime below 2²⁰ proves a separation.
  - Equal spectra are proved by `certify_equal_spectra`. It uses enough primes that their product exceeds the Gershgorin bound 2·n·Rⁿ, then applies Newton's identities.

Results:
- Every count of Table 1 is reproduced.
- Every cell of Table 2 is reproduced.
- The conclusions of the paired tests are the same as in `scripts/significance.py`.

Three further scripts concern the embedding `f_BS` used for classification:

| Script | What it checks | Output |
| --- | --- | --- |
| `check_fbs_brec.py brec_v3.npy [verify_prl_claims.json]` | The BREC pairs separated by the fixed-length embedding, for s ≤ 6 and with the eight scales of model selection (Supplementary Section S5) | `fbs_brec.json`, `fbs_brec.log` |
| `certify_nuclear_norms.py --brec-dir BREC/customize/Data/raw --max-scale 8 --out-dir nuclear_norm_certificates` | Certified intervals (python-flint) for the nuclear norms of every pair and scale whose spectra differ (Supplementary Section S5) | `nuclear_norm_certificates/` |
| `brec_scales.py brec_v3.npy` | Pairs separated by f_BS with k = 1, ..., 8 scales, for each group of descriptors and in total (Supplementary Section S5) | `brec_scales.json`, `brec_scales.log` |
