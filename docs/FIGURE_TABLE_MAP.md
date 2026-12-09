# Which code and which file produced each figure and table

## Main-text figures

The seven numbered figures were matched against the images embedded in the
submitted manuscript file. Figures 5 and 6 are byte-identical to the PNG files
released here, because the manuscript builder inserted exactly these PNGs.
Figures 1–4 were inserted into Word at submission and re-encoded by it, so they
match in content but not byte for byte; the match was confirmed by comparing
the rendered images (mean absolute greyscale difference ≤ 0.003 on a 256×256
rendering, against ≥ 0.04 for the nearest alternative).

| Figure | File in this repository | Produced by | Match |
|---|---|---|---|
| Figure 1 — data-set composition | `figures/fig01_overview.png` | `build/build_01.py` → `01_dataset.ipynb` | content |
| Figure 2 — model family and representation benchmark | `figures/fig02_benchmark.png` (upper, R²log) and `figures/fig02_benchmark_gmfe.png` (lower, GMFE) | `build/build_02.py` → `02_predict.ipynb` | content |
| Figure 3 — scaffold out-of-fold parity | `figures/fig02_parity.png` | `build/build_02.py` | content (pixel-identical rendering) |
| Figure 4 — representative well-predicted profiles | `figures/fig02_best_cases.png` | `build/build_02.py` | content |
| Figure 5 — restricted AUClast and Cmax, direct vs profile-based | `figures/revision/fig05_parameter_recovery_restricted.{png,pdf}` | `figures/revision/make_revised_main_figures.py`, from `revision/Restricted_AUClast/` | **byte-identical (PNG)** |
| Figure 6 — compound-level data efficiency | `figures/revision/fig06_data_efficiency_revised.{png,pdf}` | `figures/revision/make_revised_main_figures.py`, from `revision/Data_Efficiency_907/` | **byte-identical (PNG)** |
| Figure 7 — magnitude–shape decomposition and factorized reconstruction | `figures/fig03_factorization.png`; panel A values in `results/table03_decomposition.csv`, panel B values in `results/table03_factorization.csv` | `build/build_03.py` → `03_factorize.ipynb` | **numbers only** — the printed figure was restyled for publication (different colours and panel labels) and is not reproduced by the repository code as drawn |

The table-of-contents graphic is a hand-drawn schematic. It is not produced by
any code here and is not included.

Figures in `figures/` that are not main-text figures
(`fig02_accuracy_dist`, `fig02_examples`, `fig03_template_demo`, `fig04_shap`,
`fig05_tool`, `fig07_mmp_series`, `fig08_multitask`, `fig09_dataefficiency`,
`fig10_when_curve`) belong to the original submission's supporting analyses and
are released as produced.

## Supporting Information figures

All six regenerate with `python figures/revision/make_si_figures.py`:
the eight PNG files come out **byte-identical** to the released ones; the eight PDF files differ only in the PDF `CreationDate` timestamp they embed (5–7 bytes each) and are identical once that field is normalized.

| Figure | File | Reads |
|---|---|---|
| Figure S1 — rank agreement | `figures/revision/figS1_rank_agreement.{png,pdf}` | `revision/C1_Ranking_907/c1_ranking_percompound.csv`, `c1_spearman_metrics.csv` |
| Figure S2 — quartile recovery | `figS2_quartile_recovery` | `revision/C1_Ranking_907/c1_quartile_recovery.csv` |
| Figure S3 — terminal sampling adequacy | `figS3_terminal_sampling_adequacy` | `revision/C4_HalfLife/c4_cohort_flow.csv`, `c4_terminal_points_distribution.csv` |
| Figure S4 — half-life by duration and horizon | `figS4_halflife_duration_horizon` | `revision/C4_HalfLife/c4_group_halflife_metrics.csv`, `c4_observation_duration_groups.csv`, `c4_paired_24h_48h_metrics.csv` |
| Figure S5 — grid-resolution sensitivity | `figS5_grid_resolution_sensitivity` | `revision/C5_Grid_Sensitivity/c5_grid_metrics.csv`, `c5_grid_relative_change.csv` |
| Figure S6 — half-life coverage by grid | `figS6_halflife_coverage_grid` | `revision/C5_Grid_Sensitivity/c5_grid_halflife_coverage.csv` |

## Supporting Information tables

The Supporting Information itself is typeset by code that is not part of this
release; what is released is the result file each table is built from.

| Table | Source file(s) in this repository |
|---|---|
| S1 | upstream `profiles.csv` (not redistributed), `data/profiles_clean.parquet`, `results/table01_exclusion_log_full.csv`, `results/point_oof_scaffold.parquet` |
| S2 | `results/table01_extraction_quality_preQC.csv`, `results/table01_extraction_quality.csv` |
| S3 | Supplementary Data `Digitized_Profiles` (not redistributed), `data/profiles_clean.parquet`, `results/point_oof_scaffold.parquet` |
| S4 | `results/table02_models.csv` |
| S5 | `results/table02_representations.csv` |
| S6 | `results/best_params.json` |
| S7 | `revision/C6/C6_fold_metrics.csv`, `C6_pooled_metrics.csv` |
| S8 | `revision/C4_HalfLife/c4_halflife_analysis.py` (endpoint definitions) and the restricted-endpoint analysis report, which is not released |
| S9 | `revision/Restricted_AUClast/restricted_auclast_metrics.csv`, `restricted_auclast_bootstrap_results.csv` |
| S10 | `revision/Restricted_AUClast/restricted_auclast_cohort.csv`, `restricted_auclast_observed.csv` |
| S11 | `revision/Restricted_AUClast/restricted_auclast_fold_summary.csv` |
| S12 | `revision/Data_Efficiency_907/learning_curve_summary.csv` |
| S13 | `revision/Data_Efficiency_907/learning_curve_raw.csv` |
| S14 | `results/table03_decomposition.csv`, `results/table03_variance_partition.csv` |
| S15 | `results/table06_ablation.csv` |
| S16 | `results/table03_factorization.csv` |
| S17 | `results/table03_pca.csv` |
| S18 | `results/table06_generalization.csv` (and an internal result registry, not released) |
| S19 | `results/table06_lowconc_sensitivity.csv` |
| S20 | `revision/C1_Ranking_907/c1_spearman_metrics.csv`, `c1_spearman_bootstrap.csv` |
| S21 | `revision/C1_Ranking_907/c1_quartile_recovery.csv` |
| S22 | `revision/C4_HalfLife/c4_terminal_sampling_summary.csv`, `c4_cohort_flow.csv` |
| S23 | `revision/C4_HalfLife/c4_group_halflife_metrics.csv`, `c4_observation_duration_groups.csv` |
| S24 | `revision/C4_HalfLife/c4_paired_24h_48h_metrics.csv`, `c4_paired_bootstrap.csv` |
| S25 | `revision/C5_Grid_Sensitivity/c5_grid_metrics.csv`, `c5_grid_relative_change.csv` |
| S26 | `revision/C5_Grid_Sensitivity/c5_grid_halflife_coverage.csv`, `c5_grid_halflife_common_valid.csv` |
| S27 | `results/table05_recovery.csv` and the Supporting Information of the initial submission, which is not released |
| S28 | the Supporting Information of the initial submission, not released |
| S29 | `results/table05_recovery.csv`, `revision/C4_HalfLife/c4_group_halflife_metrics.csv` |
| S30 | `revision/Restricted_AUClast/restricted_auclast_bootstrap_results.csv`, `revision/C1_Ranking_907/c1_spearman_bootstrap.csv`, `revision/C4_HalfLife/c4_paired_bootstrap.csv` |
| S31 | `results/table06_package_versions.csv` |
| S32 | compiled from the Supplementary Data inventory; no single source file |

`scripts/reproduce_key_metrics.py` recomputes the numbers behind Tables S9,
S12, S20, S24, S25 and S26 from the stored per-compound predictions and checks
them against these files.
