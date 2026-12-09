"""
config.py — Central configuration for the STUDY: structure -> full human oral
concentration-time curve.

One paper, one deliverable: from a molecule's structure and dose, predict the
whole human oral concentration-time profile as a UNIVERSAL SHAPE scaled by ONE
predicted EXPOSURE SCALAR, with calibrated uncertainty and a mechanistic
applicability domain.

This is a clean rebuild. It reads the SAME corrected source data as the earlier
`final/` folder (the four unit-error compounds were fixed at source there), but
re-derives every artifact independently under `study/`. `final/` is untouched.
"""
import os as _os
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
ROOT      = Path(__file__).resolve().parent          # .../study
REPO      = ROOT.parent                              # .../mmpk
# --- public-release modification (2026-12-09) -------------------------------
# The two upstream source directories sat outside the study folder in the
# original run (../data and ../pkr_extract) and are not redistributed with this
# repository.  They can now be pointed anywhere with the environment variables
# MMPK_DATA_RAW and MMPK_PKR_DIR; see data/upstream/README.md.  When neither is
# set the paths are exactly the ones used for the reported results.
def _source_dir(var: str, default: Path) -> Path:
    """Upstream source directory, overridable by an environment variable.

    A relative override is resolved against this file's directory, so that it
    works no matter where a script is launched from.
    """
    v = _os.environ.get(var)
    if not v:
        return default
    p = Path(v).expanduser()
    return p if p.is_absolute() else (ROOT / p).resolve()


DATA_RAW  = _source_dir("MMPK_DATA_RAW", REPO / "data")        # original mmpk source data (corrected)
PKR_DIR   = _source_dir("MMPK_PKR_DIR",  REPO / "pkr_extract") # pkrshiny (pkr::NCA) outputs (corrected)
DATA      = ROOT / "data"                            # cleaned/derived data (study-local)
FIGURES   = ROOT / "figures"
RESULTS   = ROOT / "results"
MODELS    = ROOT / "models"
for _p in (DATA, FIGURES, RESULTS, MODELS):
    _p.mkdir(parents=True, exist_ok=True)

# --- source files (corrected, shared) ---------------------------------------
META_XLSX    = DATA_RAW / "mmpk_graph_extract.xlsx"  # one row / compound: SMILES, MW, dose, literature PK params
PROFILES_CSV = PKR_DIR / "profiles.csv"              # unit-unified (ng/mL) digitized profiles: ID,TIME,CONC,DOSE,FORM
NCA_LINEAR   = PKR_DIR / "nca_linear.csv"            # pkr::NCA (Linear-up/log-down) per compound
NCA_LOG      = PKR_DIR / "nca_log.csv"               # pkr::NCA (Log) per compound

# --- derived artifacts produced by 01, consumed downstream ------------------
PROFILES_CLEAN = DATA / "profiles_clean.parquet"     # QC'd long-format points (kept compounds)
GRID_WIDE      = DATA / "grid_profiles.parquet"      # compounds x common grid (log10 ng/mL)
COMPOUND_META  = DATA / "compound_meta.parquet"      # one row / compound: SMILES, descriptors, NCA params, splits

# ----------------------------------------------------------------------------
# Reproducibility
# ----------------------------------------------------------------------------
SEED   = 42
N_FOLD = 5                                            # compound-level cross-validation

# ----------------------------------------------------------------------------
# Common analysis time grid (hours) — the profile representation
# Log-spaced in [0.25, 24] h. Each compound is interpolated only WITHIN its own
# observed [tmin, tmax]; points outside are left NaN (no extrapolation).
# ----------------------------------------------------------------------------
GRID_TMIN, GRID_TMAX, GRID_N = 0.25, 24.0, 12
TIME_GRID = np.round(np.geomspace(GRID_TMIN, GRID_TMAX, GRID_N), 3)

# ----------------------------------------------------------------------------
# Dataset QC policy (01)
#   * AUC standardization : AUClast (avoids lambda_z extrapolation noise)
#   * literature-discrepancy exclusion : Cmax OR AUC fold-error > 5
# ----------------------------------------------------------------------------
AUC_STANDARD        = "last"
QC_DISCREPANCY_FOLD = 5.0
QC_MAX_TIME_H       = 72.0
QC_MIN_POINTS       = 4
QC_MIN_GRID_COVER   = 4
QC_FLOOR_FRAC       = 1e-3     # BLQ floor: drop points below this fraction of a compound's Cmax

# ----------------------------------------------------------------------------
# Featurization
# ----------------------------------------------------------------------------
ECFP_RADIUS = 2
ECFP_BITS   = 2048
PHYSCHEM    = ["MW", "cLogP", "HBD", "HBA", "TPSA", "nRotB"]   # interpretable descriptor block
CHEMBERTA_MODEL = "seyonec/ChemBERTa-zinc-base-v1"
CHEMBERTA_CACHE = DATA / "chemberta_emb.npz"

REPRESENTATIONS = ["ECFP", "MACCS", "Descriptors", "ChemBERTa", "ECFP+Descriptors"]
PK_PARAMS = ["AUClast", "Cmax", "Tmax", "t_half"]

# Mechanistic flags (used for the applicability domain / abstention in 05)
LOW_F_THRESHOLD = 20.0        # bioavailability F [%] below this = low-F mechanistic outlier

# Conformal prediction (05)
CONFORMAL_ALPHA = 0.10        # target 90% prediction intervals

# ----------------------------------------------------------------------------
# Consistent plot style — ONE blue-anchored palette, English axis labels
# ----------------------------------------------------------------------------
PALETTE = {
    "primary":   "#2c5f8a",   # blue   — main series / observed
    "secondary": "#e07b39",   # orange — contrast series / predicted
    "magnitude": "#b4474e",   # red    — magnitude / exposure axis
    "shape":     "#2f7d5b",   # green  — shape axis
    "grey":      "#7a7a7a",
    "light":     "#a8c5dd",
}
DPI = 200
