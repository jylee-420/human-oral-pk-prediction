# Data provenance and the layers of the data set

Several row counts appear in the paper and in these files and they are **not**
interchangeable. This table is transcribed from the project's verified dataset
flow record; the "status" column is the verification state recorded there.

| Stage | Compounds | Observations | Where | Definition |
|---|---:|---:|---|---|
| Candidate compound–profile pairs after full-text review | 967 | 13,719 | upstream `profiles.csv` (not redistributed) | every digitized row in the shared extraction table |
| — excluded: recalculated Cmax or type-matched AUC ≥ 5-fold from the source metadata | 56 | | `results/table01_excluded.csv` | `QC_DISCREPANCY_FOLD = 5.0` (`config.py`), `build/build_01.py` |
| — excluded: fewer than four interpolable nodes on the 0.25–24 h 12-point grid | 4 | | `results/table01_exclusion_log_full.csv` | `QC_MIN_GRID_COVER = 4` (`config.py`), `build/build_01.py` |
| **Final retained compounds** | **907** | | `data/compound_meta.parquet` | 967 − 56 − 4 = 907 |
| Digitized source rows for the retained compounds | 907 | 12,862 | Supplementary Data, `Digitized_Profiles` | all raw rows of the 907, no time or concentration filter |
| Rows with an unambiguous ng/mL conversion recorded in the released table | 901 | 12,782 | Supplementary Data, `Conversion_Status == 'converted'` | the remaining 80 rows keep the original unit and carry `Concentration_ng_mL = NaN` |
| After the relative low-concentration (BLQ) floor, before the coverage exclusion | **911** | **12,548** | `data/profiles_clean.parquet` | `CONC ≥ 0.001 × compound Cmax`, applied to the 911 that survived the 5-fold rule; the 4 coverage exclusions are still present |
| After the BLQ floor, restricted to the final 907 | 907 | 12,499 | `profiles_clean.parquet` joined to `compound_meta` | the correct "cleaned observations for the 907 cohort" count |
| Pointwise analysis pool before low-concentration filtering | 907 | 11,686 | upstream `profiles.csv` | 0 < t ≤ 72 h and `CONC > 0` applied to the raw rows of the 907 |
| **Primary scaffold out-of-fold evaluation pool** | **907** | **11,599** | `results/point_oof_scaffold.parquet` | `build/build_02.py`: `CONC > 0 & TIME > 0 & TIME ≤ 72 & ID in cohort`; training and evaluation use the same rows |

The single most common mistake is to read `data/profiles_clean.parquet` and
report 911 compounds or 12,548 rows as the cohort. Join against
`data/compound_meta.parquet` first.

## Where the observations come from

Every concentration–time observation was **digitized by the authors from
figures in previously published literature**, then unit-harmonized to ng/mL and
quality controlled. The source reference and PMID of each compound are reported
in the Supplementary Data accompanying the paper, together with the original
and the harmonized concentration for every point.

No copy of a source publication is included in this repository, and no licence
granted by the authors over the curated tables extends to those publications.

## Reference pharmacokinetic parameters

`nca/run_nca.R` recomputed AUC, Cmax, Tmax and terminal half-life from the
digitized profiles with `pkr::NCA()`, using the same engine and settings as the
tool the original extraction was performed with (`adm = "Extravascular"`,
`uTime = "h"`, `uConc = "ug/L"`, `uDose = "mg"`; ng/mL ≡ µg/L, so AUC comes out
in ng·h/mL).

The script was run twice, as `Rscript nca/run_nca.R Linear` and
`... Log`, producing `nca_linear.csv` and `nca_log.csv`. **The `Linear` output
is the observed reference used throughout the paper**, which describes the
observed curves as integrated with the linear trapezoidal rule over their full
range; the linear-up / logarithmic-down rule mentioned in the initial
submission applied only to predicted curves. No released script reads
`nca_log.csv`. The restricted-endpoint analyses in `revision/` apply the plain
linear trapezoidal rule on both the observed and the predicted side.

## Endpoint definitions changed during review

The initial submission reported unrestricted noncompartmental endpoints. The
analyses under `revision/` evaluate **restricted** endpoints: AUClast and Cmax
over 0 to T_end, where T_end is each compound's last positive sampling time at
or before 72 h. Where a number in `results/manifest.json` differs from a
published one, the paper and its Supporting Information are authoritative; see
`docs/CHANGES_FROM_ORIGINAL_CODE.md`.
