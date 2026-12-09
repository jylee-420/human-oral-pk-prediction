# `data/` — what is here and what has to be fetched

## Bundled in this repository

These four files are the analysis-ready derived layer. Everything downstream of
data construction reads them, and they are enough to re-run every analysis
under `revision/` and to recompute every reported metric.

| File | Rows / shape | What it is |
|---|---|---|
| `compound_meta.parquet` | 907 rows | One row per compound in the final cohort: SMILES, physicochemical descriptors, oral dose, reference noncompartmental parameters, and the **stored random and scaffold fold assignments** (`fold_random`, `fold_scaffold`, numbered 0–4). |
| `profiles_clean.parquet` | 12,548 rows, **911** compounds | The QC-passed long-format point table (`ID, TIME, CONC, …`). See the warning below. |
| `grid_profiles.parquet` | 907 × 12 | Each compound interpolated onto the common 12-node log-spaced time grid over 0.25–24 h, in log10 ng/mL, with no extrapolation outside its own observed window. |
| `chemberta_emb.npz` | 907 × d | Cached ChemBERTa embeddings, so that the representation comparison can be re-run without a GPU or a model download. |

### Warning: `profiles_clean.parquet` is not the 907-compound table

It still carries four compounds (IDs 461, 729, 779, 896; 49 rows) that the
compound-level criteria removed afterwards. **Join against
`compound_meta.parquet` rather than taking the point table at face value.**
Restricted to the cohort it has 12,499 rows; after the modelling filter
(0 < t ≤ 72 h, C > 0) and the relative low-concentration filter it becomes the
11,599-observation evaluation pool in `results/point_oof_scaffold.parquet`.

The full set of layer sizes is in `docs/DATA_PROVENANCE.md`; they are not
interchangeable, and several of them appear in the paper.

## Not bundled: the upstream source files

See `data/upstream/README.md`. In short: the four files that
`config.DATA_RAW` and `config.PKR_DIR` point at are not redistributed here.
The digitized observations for the released cohort are published with the paper
as Supplementary Data, and `scripts/make_upstream_profiles.py` rebuilds
`profiles.csv` from them.

## Not bundled: the Supplementary Data of the paper

The paper ships a Supplementary Data workbook and a machine-readable CSV
archive with 53 tables, including the full digitized source extraction, the
compound metadata, the pointwise out-of-fold predictions, the predicted
concentration grids, the learning-curve subset assignments and every analysis
table. They are not duplicated here.

**At the time this repository was prepared, the manuscript was still under
review, so no public URL for the Supplementary Data exists yet.** Once the
paper appears, download the Supplementary Data from the journal's article page
and unpack the CSV archive wherever you like; the two files
`Digitized_Profiles.csv` and `Profile_Metadata.csv` are the ones the helper
scripts in `scripts/` ask for.

## Licence

No licence has been applied to this repository yet; see `LICENSE_PENDING.md`.
Whatever the authors choose for the data files, it cannot extend to the
original publications the concentration–time observations were digitized from.
