# Reproducibility

There are two quite different things a reader may want to do, and this
repository separates them deliberately.

* **Prediction-level reproduction** — recompute the reported metrics, tables
  and figures from the stored out-of-fold predictions. Needs nothing but a
  checkout and a few seconds of CPU. Everything in this tier has been run, with
  one exception noted below: `C6_verification.py` contains a single **optional**
  check that opens the Supplementary Data workbook, which is not redistributed,
  and that check cannot pass from a plain checkout.
* **Full retraining** — refit the models and regenerate the predictions
  themselves. Needs the upstream source files and, for the learning curve,
  hours of CPU. **This tier has not been re-executed for the release**, and
  nothing here should be read as a claim that it was.

---

## Tier 1 — prediction-level reproduction (run; one optional check cannot run)

```bash
conda env create -f environment.yml && conda activate human-oral-pk
# or: pip install -r requirements.txt

python scripts/reproduce_key_metrics.py      # 112 checks against the stored tables
python revision/C6/C6_verification.py        # re-derives the target and the folds
python figures/revision/make_revised_main_figures.py   # manuscript Figures 5 and 6
python figures/revision/make_si_figures.py             # SI Figures S1-S6
```

What was observed when these were run from a clean copy on 2026-12-09:

| Command | Result |
|---|---|
| `scripts/reproduce_key_metrics.py` | 112 checks, **112 passed** (tolerance 1e-6). Covers the restricted-endpoint GMFEs, the five learning-curve fractions, the ranking correlations, the half-life horizon comparison and the prediction-grid sensitivity. |
| `revision/C6/C6_verification.py` | 28 checks, **27 passed, 1 reported as failed**. That one is **optional**: it opens `submit/Lee_Kim_JMC_Supplementary_Data.xlsx` to compare the released workbook against the parquet, and the workbook is not redistributed, so the script records `FileNotFoundError`. It is expected to report a failure on any plain checkout and does not indicate a problem with the released data. The other 27 pass, including the re-derivation of the dose-normalized target from `profiles_clean.parquet` and the reconstruction of the scaffold folds from SMILES with `utils.scaffold_folds`. |
| the two figure scripts | all eight figures regenerated: the eight PNG files come out **byte-identical** to the released ones; the eight PDF files differ only in the PDF `CreationDate` timestamp they embed (5–7 bytes each) and are identical once that field is normalized. |

## Tier 2 — re-running the analyses from the stored models

These refit nothing. They reload the five pointwise boosters in
`revision/Restricted_AUClast/models/` and recompute everything downstream.
They need the upstream `profiles.csv` (and, for two of them, `nca_linear.csv`);
see `data/upstream/README.md`.

| Script | Needs | Trains |
|---|---|---|
| `revision/C1_Ranking_907/c1_ranking_907.py` | `profiles.csv` | nothing |
| `revision/C4_HalfLife/c4_halflife_analysis.py` | `profiles.csv`, `nca_linear.csv` | nothing |
| `revision/C5_Grid_Sensitivity/c5_grid_sensitivity.py` | `profiles.csv` | nothing |
| `revision/C6/C6B_time_window_checks.py` | `profiles.csv`, `nca_linear.csv` | nothing |

**Not run for this release.** They were not re-executed, so the repository does
not assert that they reproduce their stored outputs bit for bit.

## Tier 3 — full retraining (not run)

| Script | Models fitted | Notes |
|---|---|---|
| `revision/Restricted_AUClast/restricted_auclast_verification.py` | **15** — 5 scaffold folds × {direct AUCrest, direct Cmaxrest, pointwise} | Overwrites `revision/Restricted_AUClast/models/`, which ships with exactly those **15 boosters** (`pointwise_fold0…4.txt`, `direct_AUCrest_fold0…4.txt`, `direct_Cmaxrest_fold0…4.txt`). Everything else in Tier 2 reloads those files, so retraining here propagates. |
| `revision/Data_Efficiency_907/data_efficiency_907.py` | **120** — 4 subsampled fractions {10, 20, 35, 60 %} × 5 folds × 2 seeds × 3 models | The 100 % condition reuses the stored boosters instead of refitting, so the learning curve costs 120 fits and not 150. |
| `run_pipeline.py` | the original pipeline | Regenerates the ten notebooks from `build/` and executes them in order. **It takes no arguments and starts immediately.** It fails at `01_dataset.ipynb` without `mmpk_graph_extract.xlsx`, which is not redistributed. |

Total across the revision analyses: **135 model fits**. None of them was
re-executed for this release, and no claim of an independently verified full
retraining is made anywhere in this repository.

### Why bit-level agreement is not promised

The final LightGBM configuration **does not set a random state** (see
`results/best_params.json`). That was the configuration used for the reported
results and it has been left exactly as it was rather than "fixed" after the
fact. Subsampling (`subsample = 0.878`) and column sampling
(`colsample_bytree = 0.624`) therefore draw from LightGBM's own default stream.
Fold assignments are *stored* in `data/compound_meta.parquet` rather than
recomputed at run time, so the splits are fixed; the fits are not guaranteed to
be.

Every confidence interval in the paper is conditional on the stored models and
stored predictions. None of them propagates variability from refitting, from
hyperparameter selection or from fold assignment.

---

## The settings that fix the analysis

### Environment

Recorded for the run that produced the reported results
(`results/manifest.json`, `results/table06_package_versions.csv`):

```
python 3.11.3    numpy 1.26.3     pandas 2.2.3      scipy 1.16.3
sklearn 1.8.0    lightgbm 4.6.0   xgboost 1.7.3     matplotlib 3.7.1
rdkit 2025.03.2  optuna 4.7.0     torch 2.7.0+cu126 transformers 4.38.0
platform: Linux-5.15.0-139-generic-x86_64-with-glibc2.31
```

The versions of `pyarrow`, `shap`, `jupyter` and `nbconvert` were **not**
recorded and are left unpinned rather than guessed. `nca/run_nca.R` needs R
with the `pkr` package; **the R and `pkr` versions were not recorded either.**

### Seeds

| Where | Value |
|---|---|
| Global | `config.SEED = 42`; each `build/build_NN.py` calls `np.random.seed(C.SEED)` at the top |
| Random folds | `KFold(shuffle=True, random_state=42)` in `utils.random_folds` |
| Scaffold folds | deterministic given SMILES (`utils.scaffold_folds`); the assignment is stored in `compound_meta.parquet` and re-derivable — `C6_verification.py` checks this |
| Learning-curve subsets | `np.random.RandomState(100 * seed + fold)` with `seed ∈ {0, 1}` and `fold ∈ {0…4}`; one `rng.choice` draw is shared by all three models of a condition, so they see the identical training set. The realized subsets are released in `revision/Data_Efficiency_907/learning_curve_subsets.csv` (**16,328 rows**; columns `frac`, `seed`, `fold`, `train_compound_id`). |
| Bootstrap | `np.random.RandomState(42)`, 3,000 compound-level paired replicates everywhere except the magnitude–shape difference, which used 2,000 (`build/build_03.py`) |
| LightGBM | **no random state**, by design — see above |

### LightGBM hyperparameters

From `results/best_params.json`. Selected **once**, in `build/build_02.py`, by
Optuna (TPE sampler, 30 trials, seed 42) minimizing RMSLE on a single held-out
validation fold of an independent random compound-level split of all 907
compounds (`utils.random_folds(..., n_splits = 5, seed = SEED + 1)`, fold 0
held out). The result is then held fixed for every model in the study. **No
nested hyperparameter optimization was performed inside the outer scaffold
folds**, and because the inner split is random over the whole compound set, the
compounds used for selection overlap the outer scaffold test folds; see
"Known limitations" in `README.md`.

```
n_estimators       450
learning_rate      0.035282409892941805
num_leaves         63
min_child_samples  60
subsample          0.8782896129257934
colsample_bytree   0.6236519796735124
reg_lambda         0.0875713883557944
representation     ECFP + physicochemical descriptors
```

`min_child_samples = 60` matters: see "Known limitations" in `README.md` for
what it does to the direct-regression models at the smallest training fraction.

### Bootstrap procedure

Compound-level paired resampling: a replicate draws compounds with replacement
and recomputes both routes on the same resampled set, so the two routes are
never compared across different compound sets. Confidence intervals are
percentile (2.5, 97.5). The reported p value is the empirical two-sided tail
measure `2 × min(P(diff ≤ 0), P(diff ≥ 0))`; with 3,000 replicates its smallest
non-zero value is about 2/3,000, which is why the Supporting Information writes
`< 0.001` rather than an exact figure.

---

## Order of execution

```
upstream profiles.csv, nca_*.csv, mmpk_graph_extract.xlsx
        │
        ▼
run_pipeline.py ─ build/build_01…10.py ─ 01…10.ipynb
        │                                   │
        ▼                                   ▼
data/*.parquet, chemberta_emb.npz      results/*, figures/fig*.png
        │
        ▼
revision/Restricted_AUClast/restricted_auclast_verification.py   [trains 15]
        │   writes models/, cohort, observed, oof, metrics, bootstrap
        ├──────────────┬──────────────┬──────────────┐
        ▼              ▼              ▼              ▼
  Data_Efficiency  C1_Ranking    C4_HalfLife    C6/C6_verification
   [trains 120]                       │          (independent)
        │                             ▼
        └──────────────────▶  C5_Grid_Sensitivity
                                      │
                                      ▼
                     figures/revision/make_revised_main_figures.py
                     figures/revision/make_si_figures.py
```

`C5_Grid_Sensitivity` reads outputs of both `Restricted_AUClast` and
`C4_HalfLife`, so it must come after both. `C6_verification.py` depends only on
`results/` and `data/` and can be run at any point.

## Input and output map

Every script states its inputs and outputs in its own docstring. In summary:

| Script | Reads | Writes |
|---|---|---|
| `revision/Restricted_AUClast/restricted_auclast_verification.py` | `data/compound_meta.parquet`, `data/profiles_clean.parquet`, upstream `profiles.csv`, `results/best_params.json` | `restricted_auclast_{cohort,observed,oof,metrics,fold_summary,bootstrap_results,predicted_profiles,checks}.csv`, `models/*.txt` |
| `revision/Data_Efficiency_907/data_efficiency_907.py` | the above outputs and models, `data/*.parquet`, `results/table09_learningcurve.csv`, upstream `profiles.csv` | `learning_curve_{subsets,raw,summary,pooled_metrics,relative_benefit,degradation,original_comparison,oof_predictions,checks}.csv`, `learning_curve_907.{png,pdf}` |
| `revision/C1_Ranking_907/c1_ranking_907.py` | `Restricted_AUClast` outputs, `compound_meta.parquet`, upstream `profiles.csv` | `c1_{spearman_metrics,spearman_bootstrap,spearman_fold_metrics,quartile_recovery,ranking_percompound,dose_diagnostics,tie_diagnostics,ranking_checks}.csv`, `fig_c1_*.{png,pdf}` |
| `revision/C4_HalfLife/c4_halflife_analysis.py` | `Restricted_AUClast` outputs and models, `compound_meta.parquet`, upstream `profiles.csv` and `nca_linear.csv`, `results/table05_recovery*.csv` | `c4_*.csv`, `fig_c4_*.{png,pdf}` |
| `revision/C5_Grid_Sensitivity/c5_grid_sensitivity.py` | `Restricted_AUClast` and `C4_HalfLife` outputs and models, `compound_meta.parquet`, upstream `profiles.csv` | `c5_*.csv`, `fig_c5_*.{png,pdf}` |
| `revision/C6/C6_verification.py` | `results/point_oof_scaffold.parquet`, `data/*.parquet`, `results/table02_models.csv`, `results/manifest.json` | `C6_{pooled_metrics,fold_metrics,checks}.csv` |
| `revision/C6/C6B_time_window_checks.py` | upstream `profiles.csv` and `nca_linear.csv`, `data/*.parquet`, `results/point_oof_scaffold.parquet` | stdout audit |
| `figures/revision/make_revised_main_figures.py` | `Restricted_AUClast` and `Data_Efficiency_907` summary tables | `figures/revision/regenerated/fig0{5,6}_*.{png,pdf}` |
| `figures/revision/make_si_figures.py` | `C1`, `C4`, `C5` summary tables | `figures/revision/regenerated/figS{1..6}_*.{png,pdf}` |
| `scripts/reproduce_key_metrics.py` | the stored per-compound predictions under `revision/` | `results/reproduce_key_metrics_checks.csv` |

## A note on `results/manifest.json`

It records the original frozen pipeline run with a SHA-256 for every artifact.
Three figures — `figures/fig02_benchmark.png`, `fig02_benchmark_gmfe.png` and
`fig02_parity.png` — were regenerated after that run and no longer match their
stored checksums; the remaining 63 of the 66 inventoried artifacts do. The
figures distributed here are the current ones. Its headline numbers also
predate the endpoint revision, so where it disagrees with the paper, the paper
and its Supporting Information are authoritative.
