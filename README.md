# Prediction of human oral concentration–time profiles from molecular structure

Analysis code, derived data and result tables for:

> Jeongyeon Lee and Dongsup Kim. **Prediction of Empirical Human Oral
> Concentration–Time Profiles from Molecular Structure Enables Data-Efficient
> Parameter Recovery.** Department of Bio and Brain Engineering, Korea Advanced
> Institute of Science and Technology, Daejeon, Republic of Korea.

Repository: <https://github.com/jylee-420/human-oral-pk-prediction>

---

## Research overview

How much of a human oral concentration–time profile can be recovered when the
only compound-specific inputs are molecular structure, the administered oral
dose and a query time?

A gradient-boosting model on ECFP fingerprints plus physicochemical descriptors
predicts dose-normalized concentration at irregular sampling times for **907
compounds** under compound-level scaffold validation. Summary pharmacokinetic
parameters — restricted AUClast, Cmax, Tmax and terminal half-life — are then
**recovered from the predicted profile** and compared against **regressing the
same endpoint directly** from the same features, under the same folds, with the
same learner.

The comparison is run three ways: at full data, as a function of how many
training compounds are available, and across the resolution of the prediction
grid.

Under the evaluated fixed LightGBM configuration, profile-based recovery
yielded lower mean GMFE for restricted AUClast and Cmax at all examined
training fractions. The largest relative differences were observed at the
smallest training fraction, where the direct-regression models produced
constant predictions.

The revised direct-versus-profile comparison covers **restricted AUClast and
Cmax only**. Tmax and terminal half-life were re-evaluated in the same
observation window under endpoint-specific estimation rules, but **no new
direct-regression comparator was trained for the revised endpoints**, so only
the profile-based route is reported for them.

The study is empirical and descriptive. It does not fit a compartmental or
physiologically based pharmacokinetic model, and it makes no mechanistic claim
about absorption, distribution, metabolism or excretion.

## Manuscript status

**The manuscript is under revision at the *Journal of Chemical Information and
Modeling*. It is not accepted and not published.** No DOI exists for it yet,
and none is invented here. The citation in `CITATION.cff` deliberately carries
no volume, pages or DOI; please check the journal for the final citation.

Numbers in this repository match the revised manuscript and its Supporting
Information. Where a stored artifact predates the revision — in particular the
headline block of `results/manifest.json`, which still carries the unrestricted
endpoints of the initial submission — **the paper and its Supporting
Information are authoritative**.

## Dataset description

| | |
|---|---|
| Compounds | **907**, after excluding 56 with a ≥ 5-fold discrepancy against source metadata and 4 with insufficient grid coverage, from 967 candidates |
| Observations | **12,862** digitized source rows for those 907; **11,599** in the primary scaffold out-of-fold evaluation pool (0 < t ≤ 72 h, C > 0, after a relative low-concentration floor) |
| Origin | concentration–time points **digitized by the authors from figures in previously published literature**, unit-harmonized to ng/mL and quality controlled |
| Reference PK parameters | recomputed from the digitized profiles with `pkr::NCA()` (`nca/run_nca.R`) |
| Validation | compound-level 5-fold cross-validation, Bemis–Murcko scaffold folds (numbered 0–4), stored in `data/compound_meta.parquet` |

The layer sizes are not interchangeable and several of them appear in the paper.
`docs/DATA_PROVENANCE.md` gives the full flow; the most common trap is that
`data/profiles_clean.parquet` holds **911** compounds and 12,548 rows, not 907.

## Repository structure

```
config.py utils.py models.py _nb.py run_pipeline.py
                        the original modules, at the repository root because the
                        analysis code imports them as top-level modules
build/build_01..10.py   source of truth for the ten notebooks, plus
                        build/_nb.py (11 files). This is analysis source, not
                        packaging output; see the note in .gitignore
01_dataset.ipynb …      the executed notebooks, in order
10_when_curve.ipynb
revision/               the analyses added during peer review
  Restricted_AUClast/     restricted AUClast and Cmax: direct vs profile-based
    models/               15 trained LightGBM boosters: 5 pointwise fold
                          models + 10 direct models (2 endpoints x 5 folds)
  Data_Efficiency_907/    learning curves over training-set size
  C1_Ranking_907/         rank ordering and quartile recovery
  C4_HalfLife/            terminal half-life and observation horizon
  C5_Grid_Sensitivity/    sensitivity to prediction-grid resolution
  C6/                     independent recomputation of the pointwise metrics
data/                   analysis-ready derived data  (see data/README.md)
  upstream/               where the non-redistributed source files go
results/                result tables, out-of-fold predictions, manifest
figures/                figures of the original submission
  revision/               the revised main figures, SI figures and their scripts
nca/run_nca.R           the pkr::NCA() extraction
scripts/                helper scripts written for this release
configs/                optional path overrides
docs/                   provenance, reproducibility, figure map, change log
```

There is no `src/` package. The original code imports `config`, `utils` and
`models` as top-level modules from the study root, and moving them would mean
editing every script; the layout of the original run is preserved instead.

## Installation

```bash
git clone <this repository>
cd human-oral-pk-prediction

conda env create -f environment.yml && conda activate human-oral-pk
# or, in an existing Python 3.11 environment:
pip install -r requirements.txt
```

Recorded versions for the run that produced the reported results: Python
3.11.3, numpy 1.26.3, pandas 2.2.3, scipy 1.16.3, scikit-learn 1.8.0, LightGBM
4.6.0, XGBoost 1.7.3, matplotlib 3.7.1, RDKit 2025.03.2, Optuna 4.7.0, PyTorch
2.7.0+cu126, transformers 4.38.0, on Linux with glibc 2.31. The versions of
`pyarrow`, `shap`, `jupyter` and `nbconvert` were **not** recorded and are left
unpinned rather than guessed.

`nca/run_nca.R` additionally needs R with the `pkr` package. **The R and `pkr`
versions used were not recorded.**

No GPU is needed for anything described under "Quick start" or "Figure and
table reproduction".

## Data access and preparation

Everything needed for the prediction-level reproduction is in the checkout.
Two further layers are not:

* **The upstream source files** (`profiles.csv`, `nca_linear.csv`,
  `nca_log.csv`, `mmpk_graph_extract.xlsx`) are not redistributed.
  `data/upstream/README.md` explains what each one is, how to point `config.py`
  at a copy, and how to rebuild `profiles.csv` from the Supplementary Data with
  `scripts/make_upstream_profiles.py`.
* **The Supplementary Data of the paper** — a workbook and a 53-table
  machine-readable CSV archive — is distributed by the journal, not here.
  **At the time this repository was prepared the manuscript was still under
  review, so no public URL for it exists yet.**

## Quick start

```bash
# recompute the headline numbers from the stored predictions  (seconds)
python scripts/reproduce_key_metrics.py

# re-derive the pointwise target and the scaffold folds, and check the metrics
python revision/C6/C6_verification.py
```

## Full reproduction workflow

`docs/REPRODUCIBILITY.md` is the detailed version. In brief there are three
tiers, and they are not equally verified:

| Tier | What it does | Needs | State |
|---|---|---|---|
| 1 | recompute metrics, tables and figures from stored predictions | nothing but the checkout | **run**; every check passed except one optional check in `C6_verification.py` that needs the Supplementary Data workbook, which is not redistributed |
| 2 | re-run the review analyses from the stored boosters, fitting nothing | the upstream `profiles.csv` (and `nca_linear.csv` for two scripts) | **not re-run for this release** |
| 3 | refit the models — 135 fits across the revision analyses — or re-execute the original pipeline | the upstream source files, hours of CPU | **not re-run for this release** |

Nothing in this repository should be read as a claim that tier 2 or tier 3 was
executed and reproduced. The order of execution, the input/output map of every
script, the seeds, the hyperparameters and the bootstrap settings are all in
`docs/REPRODUCIBILITY.md`.

## Figure and table reproduction

```bash
python figures/revision/make_revised_main_figures.py   # manuscript Figures 5, 6
python figures/revision/make_si_figures.py             # SI Figures S1-S6
```

Both write to `figures/revision/regenerated/`, leaving the released versions in
place. Re-run from a clean copy on 2026-12-09 they reproduced all eight
figures: the eight PNG files come out **byte-identical** to the released ones; the eight PDF files differ only in the PDF `CreationDate` timestamp they embed (5–7 bytes each) and are identical once that field is normalized.

`docs/FIGURE_TABLE_MAP.md` maps every main-text figure, every Supporting
Information figure and all 32 Supporting Information tables to the file and the
script behind them, and marks the ones whose source is not released.

## Expected results

Running `scripts/reproduce_key_metrics.py` on a clean checkout should print
`112 checks, 112 passed`. The numbers it reproduces include:

**Pointwise profile prediction, scaffold out-of-fold, 907 compounds / 11,599
observations** (from `revision/C6/C6_verification.py`):

| | |
|---|---|
| R²log, concentration log10 scale | 0.6331 |
| R²log, dose-normalized scale | 0.3446 |
| GMFE | 4.299 |
| RMSLE (natural log) | 1.928 |
| within 2-fold | 32.92 % |

The two R²log values are computed against different denominators. They are not
a variance decomposition and should not be added, differenced or interpreted as
shares.

**Restricted endpoints, all 907 compounds, direct regression vs profile-based
recovery** (GMFE, lower is better; 95 % CI from 3,000 compound-level paired
bootstrap replicates):

| Endpoint | Direct | Profile-based | Ratio |
|---|---|---|---|
| Restricted AUClast | 4.4805 | **3.7086** | 1.208 [1.141, 1.281] |
| Cmax(0–T_end) | 3.6989 | **3.4182** | 1.082 [1.025, 1.145] |

**Data efficiency** — at a 10 % training fraction (72.6 compounds per fold on
average) direct GMFE is 11.125 against 4.981 for restricted AUClast and 10.362
against 4.618 for Cmax, that is 2.23-fold and 2.24-fold higher. Read that
figure together with limitation 2 below: at this fraction the direct models are
degenerate. These two endpoints are the only ones for which a direct-regression
comparator was trained under the revised definitions.

## Known limitations

These are limitations of the study and of this repository. They are stated
here, not only in the paper, because they change how the released numbers
should be read.

**1. The LightGBM hyperparameters were selected once, outside the scaffold
cross-validation, and then held fixed.** In `build/build_02.py` the
configuration is chosen by Optuna (TPE, 30 trials, seed 42) on the pointwise
task, minimizing RMSLE on a **single held-out validation fold of an
independent random compound-level split of all 907 compounds**
(`utils.random_folds(..., seed = SEED + 1)`, fold 0 held out). The selected
configuration is then applied unchanged to every model in the study, including
the direct-regression models.

Two consequences follow, and neither is corrected anywhere in this work.

* **No nested hyperparameter optimization was performed inside the outer
  scaffold folds.** Because the inner split is a random split over the whole
  compound set, the compounds used to select the configuration overlap the
  outer scaffold test folds. Reported out-of-fold performance is therefore not
  free of hyperparameter-selection influence.
* Holding the configuration constant equalizes the *configuration*; it does not
  equalize *effective model complexity* across two learning tasks with
  different sample sizes, different targets and different label structures. The
  comparison is between two routes **under one fixed configuration**, not
  between two routes each at its own optimum. `min_child_samples = 60` in
  particular is a mild constraint on ~9,000 pointwise training rows and a
  severe one on a few hundred compound-level labels.

The hyperparameters and the results were not changed to address this, and no
new tuning was run for the public release.

**2. At the 10 % training fraction the direct-regression models emit a constant
prediction.** This is not an artifact of reporting; it is in the released
predictions. In **all 20 runs** at that fraction (2 endpoints × 5 scaffold
folds × 2 subsampling seeds) every held-out compound receives the same
predicted value, to within floating-point noise (standard deviation ≤ 7 × 10⁻¹³).
With about 73 training compounds per fold and `min_child_samples = 60`, no
split can give both children 60 samples, so each tree collapses to a single
leaf and the model returns the training mean. The profile-based route never
does this at any fraction, and by the 20 % fraction the direct models vary
again (114–161 distinct values per run). The 2.23-fold and 2.24-fold gaps at
10 % therefore compare a working model against a degenerate one, and should be
read as a statement about this configuration at that sample size rather than as
a general property of direct endpoint regression.
`scripts/reproduce_key_metrics.py --blocks F` prints the counts.

**3. The two routes do not see the same number of supervision labels.** At full
data the direct model is fitted on roughly 726 compound-level labels per fold,
while the pointwise model is fitted on roughly 9,279 observation-level rows —
about 12.8 labels per compound. The design equalizes the compounds, the folds,
the features and the learner; it does not and cannot equalize the amount of
supervision. No experiment in this work isolates how much of the observed
difference this accounts for, so it is a plausible contributor and **not a
demonstrated cause**.

**4. The two routes are trained on differently normalized targets.** The
pointwise model predicts dose-normalized log10(C/Dose); the direct models
predict log10 of the endpoint itself, with log dose supplied as a feature. Dose
normalization removes a source of variance from the pointwise target before
fitting, and the shared feature matrix does not remove that difference. As with
limitation 3, its contribution to the measured gap was not quantified here.

**5. There is an information asymmetry in the observation horizon.** Each
endpoint is defined on a compound-specific window ending at T_end, the last
positive observation at or before 72 h. The profile route is handed that window
at prediction time: its predicted curve is integrated on a grid that runs to
each compound's own T_end. The direct models never receive T_end, t_last,
sampling duration, sampling frequency or any other observed quantity as a
feature — they must infer the effect of the window from structure and dose
alone. The endpoint definition therefore gives the profile route information the
direct route does not receive. How much of the measured gap this explains was
not quantified, so it is stated as an asymmetry in the design rather than as a
measured cause.

**6. There is no independent external validation.** Every number comes from
cross-validation within one literature-derived data set. There is no held-out
external cohort, no prospective test set and no validation against profiles
from a different extraction pipeline. Scaffold folds reduce analogue leakage
between folds; they do not establish generalization beyond this corpus, whose
compounds, doses, formulations and sampling designs reflect what was publishable
as a figure in the source literature.

**7. The data-efficiency result is conditional, and should be quoted that way.**
It holds for this cohort, these scaffold folds, these features, this learner,
this one fixed hyperparameter configuration, these endpoint definitions and
these two subsampling seeds. The defensible statement is the one in the
overview: under the evaluated fixed configuration, profile-based recovery gave
a lower mean GMFE at all examined training fractions, and the largest relative
differences were at the smallest fraction, where the direct models were
degenerate. Limitations 1 to 5 describe design asymmetries whose individual
contributions were not measured. Nothing here establishes that the relative
advantage grows monotonically as training data are removed, or that
profile-based recovery is inherently data-efficient.

Two further practical limitations:

* **Bit-level agreement on retraining was not verified.** The final LightGBM
  configuration sets no random state, which is how the reported results were
  produced and has deliberately been left alone. Fold assignments are stored
  rather than recomputed, so the splits are fixed; the fits are not guaranteed
  to be. Every confidence interval is conditional on the stored models and
  predictions and propagates no variability from refitting, hyperparameter
  selection or fold assignment.
* **Data construction does not run as checked out.** `build/build_01.py` and
  parts of `build/build_06.py` need `mmpk_graph_extract.xlsx`, which is not
  redistributed and cannot be rebuilt from the Supplementary Data.

## Citation

See `CITATION.cff`. Please cite the paper. If you use this repository directly,
cite it in addition to the paper.

## Licence and third-party data conditions

**No licence has been applied yet. Please read `LICENSE_PENDING.md` before
using anything here.** Until the authors and their institution settle it, all
rights are reserved. Two candidate texts are prepared under
`docs/license_candidates/`: MIT for the source code, CC BY 4.0 for the data,
result tables and figures.

Whatever is chosen, it covers the curated and derived tables distributed here.
It does not and cannot extend to the original publications the concentration–
time observations were digitized from. The source reference and PMID of every
compound are reported in the Supplementary Data accompanying the paper. No
source-publication PDF is included in this repository, and no third-party
source code is vendored in it.

## Contact

Correspondence about the code and data: **Dongsup Kim**, Department of Bio and
Brain Engineering, KAIST — kds@kaist.ac.kr.
