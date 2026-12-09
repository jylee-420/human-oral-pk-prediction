# `data/upstream/` — source files that are not redistributed

`config.py` points at four files that lived outside the study folder in the
original run and are **not included in this repository**:

| `config.py` constant | Original path | Contents |
|---|---|---|
| `PROFILES_CSV` | `../pkr_extract/profiles.csv` | Unit-harmonized digitized profile observations: `ID, TIME, CONC, DOSE, FORM`. 13,719 rows over 967 candidate compounds. |
| `NCA_LINEAR` | `../pkr_extract/nca_linear.csv` | Per-compound output of `nca/run_nca.R Linear`, that is `pkr::NCA(..., fit = "Linear")`. **This is the observed reference used throughout the paper**, and the paper describes it as integrating the observed curves with the linear trapezoidal rule over their full range. 967 rows. |
| `NCA_LOG` | `../pkr_extract/nca_log.csv` | The same run with `fit = "Log"`, kept for comparison. **No released script reads it**; `config.NCA_LOG` is defined but unused by the analyses in this repository. |
| `META_XLSX` | `../data/mmpk_graph_extract.xlsx` | The curation spreadsheet: one row per candidate compound with SMILES, molecular weight, dose and the literature-reported PK parameters. |

## Where to put them

Set either or both environment variables and `config.py` will look there
instead. A relative value is resolved against the repository root, so it works
from any working directory:

```bash
export MMPK_PKR_DIR=data/upstream     # profiles.csv, nca_linear.csv, nca_log.csv
export MMPK_DATA_RAW=data/upstream    # mmpk_graph_extract.xlsx
```

`configs/paths.env.example` holds the same two lines. With neither variable
set, the paths are exactly the ones used for the reported results.

## How to obtain them

### `profiles.csv` — rebuildable from the Supplementary Data

```bash
python scripts/make_upstream_profiles.py \
    --supplementary /path/to/Lee_Kim_JCIM_Machine_Readable_Data \
    --out data/upstream/profiles.csv
```

Verified against the original file on 2026-12-09: 12,862 rows, identical IDs
and doses, `TIME` to 1.6e-30, `CONC` to 3.6e-12 (CSV round-trip), `FORM`
identical after stripping trailing blanks.

It is **not** the whole original file. 857 rows over 60 candidate compounds
were removed by the compound-level exclusion criteria and are not released, so
they cannot be rebuilt. Every downstream script filters to the 907-compound
cohort in `data/compound_meta.parquet` and is unaffected, with one exception:
`revision/C6/C6B_time_window_checks.py` compares the raw source layer against
the cleaned layer and will report 12,862 raw rows rather than 13,719.

### `nca_linear.csv` and `nca_log.csv` — recomputable with R

`nca/run_nca.R` is the script that produced them, released unmodified. It reads
`pkr_extract/profiles.csv` relative to the working directory, as it did when it
was run, and needs R with the `pkr` package:

```bash
mkdir -p pkr_extract && cp data/upstream/profiles.csv pkr_extract/
Rscript nca/run_nca.R Linear     # -> pkr_extract/nca_linear.csv  (the one used)
Rscript nca/run_nca.R Log        # -> pkr_extract/nca_log.csv     (unused)
```

The script passes the engine settings of the extraction tool the original
digitization was done with: `adm = "Extravascular"`, `uTime = "h"`,
`uConc = "ug/L"`, `uDose = "mg"`. Note that the linear-up / logarithmic-down
rule mentioned in the initial submission applied **only to predicted curves**;
observed curves were integrated with the linear trapezoidal rule over their
full range, and the restricted-endpoint analyses in `revision/` apply the plain
linear trapezoidal rule on both the observed and the predicted side.

The R version used for the original run was not recorded, and neither was the
`pkr` version. Recomputed values have **not** been compared against the stored
ones for this release, so treat a rebuild as a re-derivation and not as a
verified reproduction.

### `mmpk_graph_extract.xlsx` — not reconstructible

Most of its content is published in the `Profile_Metadata` table of the
Supplementary Data, but not under the column names `build/build_01.py` reads,
and not for the 60 candidate compounds that were excluded. The data-construction
stage therefore does not run as checked out; see
`docs/REPRODUCIBILITY.md` for exactly which scripts that affects.

Anything you place in this directory is ignored by git (`.gitignore`), so a
local copy will not be committed by accident.
