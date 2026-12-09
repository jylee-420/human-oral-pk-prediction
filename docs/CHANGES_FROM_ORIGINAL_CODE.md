# What was changed when this repository was assembled

The working principle was to release the original implementations and to change
as little as possible. This file lists every deviation, so that nothing in the
repository has to be taken on trust.

## Accounting for all 211 files

| | Count |
|---|---:|
| Byte-identical to the authors' working tree | **182** |
| Modified for the release (every one listed below) | **11** |
| Written for the release (README, docs, packaging, two helper scripts) | **16** |
| Licence candidate texts | **2** |

Checked with `cmp` on 2026-12-09. The byte-identical set includes
`utils.py`, `models.py`, `_nb.py`, `run_pipeline.py`, all eleven files under
`build/`, the ten executed notebooks, five of the eight analysis scripts under
`revision/`, `nca/run_nca.R`, all 15 trained boosters, and every data, result
and figure file not named below. **No modification below changes a prediction,
a metric or any other reported value**; each is a packaging, path or
documentation change.

## Modified 1: `config.py` (one edit)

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

## Modified 2 and 3: three path statements in each figure script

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
of the Supporting Information): the eight PNG files come out **byte-identical** to the released ones; the eight PDF files differ only in the PDF `CreationDate` timestamp they embed (5–7 bytes each) and are identical once that field is normalized.

## Modified 4 to 9: references to an unreleased internal analysis

An earlier, superseded comparison on a fixed 0–24 h interval over a
613-compound subcohort is not part of the published work and is not released
(see "Left out on purpose" below). Six files still referred to it. The
references were removed; **no scientific value, prediction or reported number
changes**, and nothing downstream reads any of them.

| File | What was removed |
|---|---|
| `revision/Restricted_AUClast/restricted_auclast_verification.py` | the block that read the other analysis's cohort table, printed the overlap, and wrote an `in_task02A_cohort` column; and the line that printed that analysis's GMFEs as a reference. Replaced by a comment recording the removal. |
| `revision/Restricted_AUClast/restricted_auclast_cohort.csv` | the `in_task02A_cohort` column. 907 rows, 12 → 11 columns; the remaining 11 columns are identical value for value. No released script reads the removed column. |
| `revision/C1_Ranking_907/c1_ranking_907.py`, `revision/C4_HalfLife/c4_halflife_analysis.py` | the unreleased folder was dropped from the list of sibling folders whose modification times each script audits, and a `if not d.exists(): continue` guard was added so the audit cannot crash on a folder that is absent. |
| `revision/C1_Ranking_907/c1_ranking_checks.csv`, `revision/C4_HalfLife/c4_halflife_checks.csv` | the one audit row per file that named that folder. 69 → 68 and 58 → 57 rows; every other row is unchanged. |

## Modified 10 and 11, and four of the files above: reviewer attributions in docstrings

The header docstrings of the five analysis scripts under `revision/` named the
peer-review comment each analysis answered ("Task 03 / Reviewer Comment 1",
"Reviewer 4 asks two things", and so on). Reviewer correspondence is not public
material, so those attributions were rewritten as neutral statements of the
question the analysis addresses — for example "Question asked by Reviewer 1:
given that …" became "Question addressed: given that …". The scientific
question, and every line of code, is unchanged.

This affected `revision/C1_Ranking_907/c1_ranking_907.py`,
`revision/C4_HalfLife/c4_halflife_analysis.py` (both already listed above),
`revision/C5_Grid_Sensitivity/c5_grid_sensitivity.py` and
`revision/C6/C6_verification.py`. One in-line comment in the C5 script was
reworded for the same reason.

The folder names `C1_Ranking_907`, `C4_HalfLife`, `C5_Grid_Sensitivity` and
`C6` are the project's own internal labels for these analyses. They were kept
because the scripts resolve each other's outputs through those paths.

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

`.gitignore` carries one rule that exists only because of how this repository
is published: an explicit `!build/` exception. A stock Python `.gitignore`
template ignores `build/` as packaging output, and here `build/` holds the
eleven scripts that are the source of truth for the notebooks. If such a
template is ever added to this repository or to a directory above it, those
files would silently stop being tracked.

## Left out on purpose

| Not released | Why |
|---|---|
| The fixed-interval AUC(0–24 h) / Cmax(0–24 h) comparison on a 613-compound subcohort | Superseded during review by the restricted-endpoint comparison on all 907 compounds, which is what the paper reports. Its code, result tables and trained models are excluded, and so are the six references to it listed above. |
| The cross-document consolidation scripts (`final_consolidation*.py`, `final_targeted_correction.py`) | They check numbers across manuscript drafts rather than computing a scientific result, and they read internal document files that are not released. |
| The Korean-language analysis reports (`*_report.md`) that sit beside each `revision/` script | Internal working documents written during peer review. The scientific content they describe is in the paper, the Supporting Information and the result tables released here. |
| Manuscript, Supporting Information and response-letter typesetting code | Document preparation, not analysis. |
| Reviewer correspondence and the response to reviewers | Not public material. |
| Trained model binaries for the original pipeline | `/models/` is created empty on import and repopulated by `run_pipeline.py`. The one exception is `revision/Restricted_AUClast/models/`, which **is** released because `revision/Data_Efficiency_907/data_efficiency_907.py` reloads those five fold boosters for the full-data point of the learning curve rather than refitting them. |
| Source-publication PDFs, virtual environments, caches, the authors' git history | Not redistributable, not useful, or both. |
