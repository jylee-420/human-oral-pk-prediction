# What was changed when this repository was assembled

The working principle was to release the original implementations and to change
as little as possible. This file lists every deviation, so that nothing in the
repository has to be taken on trust.

## Verified byte-identical to the originals

* **33 of the 36 code files** — `utils.py`, `models.py`, `_nb.py`,
  `run_pipeline.py`, the ten `build/build_NN.py`, the ten executed notebooks,
  the eight analysis scripts under `revision/`, and `nca/run_nca.R`.
* **164 of 164 data, result and figure files** under `data/`, `results/`,
  `figures/` and `revision/`.

Checked with `cmp` against the authors' working tree on 2026-12-09.

## Changed: `config.py` (one edit)

The original read the two upstream source directories as fixed paths outside
the study folder:

```python
DATA_RAW  = REPO / "data"
PKR_DIR   = REPO / "pkr_extract"
```

Those directories are not redistributed, and in a cloned repository they would
point outside the checkout. They are now read through a helper that accepts an
environment-variable override and resolves a relative value against the
repository root:

```python
DATA_RAW  = _source_dir("MMPK_DATA_RAW", REPO / "data")
PKR_DIR   = _source_dir("MMPK_PKR_DIR",  REPO / "pkr_extract")
```

**With neither variable set the resolved paths are exactly the originals**, so
no behaviour changes for anyone who reproduces the original directory layout.
Nothing else in `config.py` was touched: the seed, the fold count, the time
grid, the QC thresholds and the featurization settings are unchanged.

## Changed: three path statements in the two figure scripts

`figures/revision/make_revised_main_figures.py` (the original file was named
`make_revised_figures.py`) and `figures/revision/make_si_figures.py` both began
with a hard-coded absolute path into the authors' machine. In each file the
three statements that set the input root and the output directory were
replaced with paths relative to the script. Output now goes to
`figures/revision/regenerated/` so that the released figures stay in place for
comparison. No plotting code, no number and no caption was changed.

These were the **only two absolute paths anywhere in the released code**.

Both scripts were re-run from a clean copy of this repository on 2026-12-09 and
reproduced all eight figures (Figures 5 and 6 of the manuscript, Figures S1–S6
of the Supporting Information) **byte-identical** to the released versions.

## Added: two new helper scripts

Neither is part of the analysis that produced the paper, and no reported number
depends on either.

| File | What it does | Verification state |
|---|---|---|
| `scripts/reproduce_key_metrics.py` | Recomputes the headline endpoint-level numbers from the stored out-of-fold predictions and compares each against the summary table the original script wrote. | Run on 2026-12-09: **112 checks, 112 passed** at a tolerance of 1e-6. |
| `scripts/make_upstream_profiles.py` | Rebuilds the upstream `profiles.csv` for the 907 released compounds from the Supplementary Data. | Verified against the original file: 12,862 rows, identical IDs and doses, TIME to 1.6e-30, CONC to 3.6e-12, FORM identical after stripping blanks. It covers 907 of 967 candidate compounds; the remaining 857 rows are not released. |

The metric definitions in `reproduce_key_metrics.py` are copied from the
original implementations (`utils.gmfe`, `revision/C6/C6_verification.py`) so
that the comparison is meaningful.

## Added: packaging and documentation

`README.md`, `CITATION.cff`, `requirements.txt`, `environment.yml`,
`.gitignore`, `LICENSE_PENDING.md`, `configs/paths.env.example`, the two
`data/README.md` files and everything under `docs/` were written for this
release. `environment.yml` in particular is new: no environment file was used
for the original run, and it pins the versions that were recorded afterwards.

## Left out on purpose

| Not released | Why |
|---|---|
| The fixed-interval AUC(0–24 h) / Cmax(0–24 h) comparison on 613 compounds | Superseded during review by the restricted-endpoint comparison on all 907 compounds, which is what the paper reports. Its code, result tables and trained models are all excluded. |
| The cross-document consolidation scripts (`final_consolidation*.py`, `final_targeted_correction.py`) | They check numbers across manuscript drafts rather than computing a scientific result, and they read internal document files that are not released. |
| The Korean-language analysis reports (`*_report.md`) that sit beside each `revision/` script | Internal working documents written during peer review. The scientific content they describe is in the paper, the Supporting Information and the result tables released here. |
| Manuscript, Supporting Information and response-letter typesetting code | Document preparation, not analysis. |
| Reviewer correspondence and the response to reviewers | Not public material. |
| Trained model binaries for the original pipeline | `/models/` is created empty on import and repopulated by `run_pipeline.py`. The one exception is `revision/Restricted_AUClast/models/`, which **is** released because `revision/Data_Efficiency_907/data_efficiency_907.py` reloads those five fold boosters for the full-data point of the learning curve rather than refitting them. |
| Source-publication PDFs, virtual environments, caches, the authors' git history | Not redistributable, not useful, or both. |
