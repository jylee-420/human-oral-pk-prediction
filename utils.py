"""
pk_utils.py — shared utilities for the FINAL profile-level oral PK study.

Sections
  (1) Featurization    : SMILES -> ECFP / MACCS / physchem / ChemBERTa
  (2) Metrics          : PK-standard GMFE / RMSLE / within-fold / R2(log)
  (3) Profile geometry : interpolation onto the common grid, NCA recovery
  (4) Splits           : compound-level random / scaffold / cluster folds
  (5) Plotting         : one consistent style, English axis labels

Design choices (kept constant across the manuscript):
  - everything lives in log10 space (PK spans orders of magnitude);
  - splits are ALWAYS by compound (no time-point leakage);
  - NCA recovery integrates predicted and observed curves identically, so the
    direct-vs-indirect comparison (NB04) is fair.
"""
from __future__ import annotations

# --- environment bootstrap --------------------------------------------------
# Preload conda's libstdc++ so matplotlib/rdkit built against a newer GLIBCXX
# load cleanly regardless of how Jupyter is launched.
import os as _os, sys as _sys, ctypes as _ctypes
try:
    _ctypes.CDLL(_os.path.join(_sys.prefix, "lib", "libstdc++.so.6"),
                 mode=_ctypes.RTLD_GLOBAL)
except OSError:
    pass

import numpy as np
import pandas as pd
import config as C

from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs, MACCSkeys
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")


# ============================================================================
# (1) Featurization
# ============================================================================
def smiles_to_mol(smiles):
    if not isinstance(smiles, str):
        return None
    return Chem.MolFromSmiles(smiles)


def ecfp(smiles, radius=C.ECFP_RADIUS, n_bits=C.ECFP_BITS):
    """Morgan/ECFP bit vector (zeros if SMILES invalid)."""
    mol = smiles_to_mol(smiles)
    arr = np.zeros((n_bits,), dtype=np.float32)
    if mol is None:
        return arr
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def maccs(smiles):
    """166-bit MACCS keys (returns the 167-length RDKit vector minus bit 0)."""
    mol = smiles_to_mol(smiles)
    arr = np.zeros((167,), dtype=np.float32)
    if mol is None:
        return arr[1:]
    fp = MACCSkeys.GenMACCSKeys(mol)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr[1:]


def ecfp_matrix(smiles_list):
    return np.vstack([ecfp(s) for s in smiles_list])


def maccs_matrix(smiles_list):
    return np.vstack([maccs(s) for s in smiles_list])


def physchem_matrix(meta_df):
    """Standardised RDKit descriptor block (config.PHYSCHEM columns)."""
    X = meta_df[C.PHYSCHEM].astype(float).values
    mu = np.nanmean(X, axis=0)
    inds = np.where(np.isnan(X))
    X[inds] = np.take(mu, inds[1])
    sd = X.std(axis=0); sd[sd == 0] = 1.0
    return (X - X.mean(axis=0)) / sd


def chemberta_matrix(smiles_list, cache=None, batch=32):
    """Frozen ChemBERTa CLS embeddings (768-d). Cached to disk by SMILES order."""
    cache = cache or C.CHEMBERTA_CACHE
    smiles_list = list(smiles_list)
    key = np.array(smiles_list, dtype=object)
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        if len(z["smiles"]) == len(key) and np.array_equal(z["smiles"], key):
            return z["X"]
    import torch
    from transformers import AutoTokenizer, AutoModel
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(C.CHEMBERTA_MODEL)
    mdl = AutoModel.from_pretrained(C.CHEMBERTA_MODEL).to(dev).eval()
    embs = []
    with torch.no_grad():
        for i in range(0, len(smiles_list), batch):
            chunk = [s if isinstance(s, str) else "" for s in smiles_list[i:i + batch]]
            enc = tok(chunk, padding=True, truncation=True, max_length=256,
                      return_tensors="pt").to(dev)
            out = mdl(**enc).last_hidden_state[:, 0, :]      # CLS token
            embs.append(out.cpu().numpy())
    X = np.vstack(embs).astype(np.float32)
    np.savez_compressed(cache, smiles=key, X=X)
    return X


import os  # noqa: E402  (used by chemberta_matrix)


def build_features(name, meta_df):
    """Return the feature matrix for representation `name`, aligned to meta_df rows."""
    sm = meta_df["SMILES"].tolist()
    if name == "ECFP":
        return ecfp_matrix(sm)
    if name == "MACCS":
        return maccs_matrix(sm)
    if name == "Descriptors":
        return physchem_matrix(meta_df)
    if name == "ChemBERTa":
        return chemberta_matrix(sm)
    if name == "ECFP+Descriptors":
        return np.hstack([ecfp_matrix(sm), physchem_matrix(meta_df)])
    raise ValueError(f"unknown representation {name!r}")


def tanimoto_bitvect(smiles, radius=C.ECFP_RADIUS, n_bits=C.ECFP_BITS):
    mol = smiles_to_mol(smiles)
    return None if mol is None else AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)


# ----------------------------------------------------------------------------
# (1b) Concentration-unit unification: heterogeneous reported units -> ng/mL
# ----------------------------------------------------------------------------
# Mass/volume units: pure multiplicative factor to ng/mL.
UNIT_MASS = {"ng/ml": 1.0, "ug/ml": 1e3, "mcg/ml": 1e3, "mg/l": 1e3,
             "ug/l": 1.0, "ng/l": 1e-3, "pg/ml": 1e-3, "pg/l": 1e-6}


def convert_to_ngml(value, unit, mw=np.nan, dose_mg=np.nan):
    """Convert one reported concentration `value` in `unit` to ng/mL.
    Molar units need `mw` (g/mol); dose-normalised units need `dose_mg`.
    Returns NaN for unrecognised units."""
    u = str(unit).strip().lower()
    if u in UNIT_MASS:
        return value * UNIT_MASS[u]
    if u in ("nm", "nmol/l"):
        return value * mw * 1e-3
    if u in ("um", "umol/l", "µm", "µmol/l"):
        return value * mw
    if u in ("mmol/l", "mmol"):
        return value * mw * 1e3
    if u == "ng/ml/mg":
        return value * dose_mg
    if u == "nm/mg":
        return value * mw * 1e-3 * dose_mg
    if u in ("ug/ml/70kg", "µg/ml/70kg"):
        return value * 1e3
    return np.nan


def parse_graph_extract(path):
    """Parse the raw digitized-profile workbook (graph_extract.xlsx).
    Layout: each compound is two rows — a 'Time' row whose first cell holds the
    compound_id and cells [2:] are times, then a concentration row whose second
    cell holds the raw unit and cells [2:] are values.
    Returns long DataFrame: compound_id, t, raw_value, raw_unit."""
    g = pd.read_excel(path, header=None)
    recs, cur, times = [], None, None
    for i in range(len(g)):
        c0 = g.iat[i, 0]
        if pd.notna(c0):
            cur = int(c0); times = g.iloc[i, 2:].values.astype(float)
        else:
            unit = str(g.iat[i, 1]); vals = g.iloc[i, 2:].values.astype(float)
            for t, v in zip(times, vals):
                if np.isfinite(t) and np.isfinite(v):
                    recs.append((cur, t, v, unit))
    return pd.DataFrame(recs, columns=["compound_id", "t", "raw_value", "raw_unit"])


# ============================================================================
# (2) Metrics (raw positive concentrations / parameters)
# ============================================================================
def _clean_pair(y_true, y_pred):
    y_true = np.asarray(y_true, float); y_pred = np.asarray(y_pred, float)
    m = np.isfinite(y_true) & np.isfinite(y_pred) & (y_true > 0) & (y_pred > 0)
    return y_true[m], y_pred[m]


def fold_error(y_true, y_pred):
    yt, yp = _clean_pair(y_true, y_pred)
    r = yp / yt
    return np.maximum(r, 1.0 / r)


def gmfe(y_true, y_pred):
    """Geometric Mean Fold Error (MMPK-comparable). 1.0 = perfect."""
    yt, yp = _clean_pair(y_true, y_pred)
    return float(np.exp(np.mean(np.abs(np.log(yp) - np.log(yt))))) if len(yt) else np.nan


def rmsle(y_true, y_pred):
    """Root Mean Squared Log Error (natural log), MMPK-comparable."""
    yt, yp = _clean_pair(y_true, y_pred)
    return float(np.sqrt(np.mean((np.log(yp) - np.log(yt)) ** 2))) if len(yt) else np.nan


def within_fold(y_true, y_pred, fold=2.0):
    fe = fold_error(y_true, y_pred)
    return float(np.mean(fe <= fold)) if len(fe) else np.nan


def r2_log(y_true, y_pred):
    """R^2 in log10 space."""
    yt, yp = _clean_pair(y_true, y_pred)
    if len(yt) < 2:
        return np.nan
    lt, lp = np.log10(yt), np.log10(yp)
    ss_res = np.sum((lt - lp) ** 2); ss_tot = np.sum((lt - lt.mean()) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan


def metric_block(y_true, y_pred, prefix=""):
    return {
        f"{prefix}GMFE":     gmfe(y_true, y_pred),
        f"{prefix}RMSLE":    rmsle(y_true, y_pred),
        f"{prefix}R2_log":   r2_log(y_true, y_pred),
        f"{prefix}within2x": within_fold(y_true, y_pred, 2.0),
        f"{prefix}within3x": within_fold(y_true, y_pred, 3.0),
        f"{prefix}n":        len(_clean_pair(y_true, y_pred)[0]),
    }


# ============================================================================
# (3) Profile geometry: interpolation + NCA recovery
# ============================================================================
def interp_to_grid(t_obs, c_obs, grid=C.TIME_GRID):
    """Interpolate one profile onto `grid` in (time, log10 C). NaN outside the
    observed [tmin, tmax] support (no extrapolation). Returns log10 ng/mL."""
    t_obs = np.asarray(t_obs, float); c_obs = np.asarray(c_obs, float)
    m = np.isfinite(t_obs) & np.isfinite(c_obs) & (c_obs > 0)
    t_obs, c_obs = t_obs[m], c_obs[m]
    if len(t_obs) < 2:
        return np.full(len(grid), np.nan)
    order = np.argsort(t_obs); t_obs, c_obs = t_obs[order], c_obs[order]
    ut, idx = np.unique(t_obs, return_inverse=True)
    uc = np.array([np.exp(np.mean(np.log(c_obs[idx == k]))) for k in range(len(ut))])
    return np.interp(grid, ut, np.log10(uc), left=np.nan, right=np.nan)


def _lambda_z(t, c, tmax):
    """Terminal rate constant by best adjusted-R^2 window (>= 3 pts after Tmax)."""
    n = len(t); end = n - 1
    cand = np.where(t > tmax)[0]
    if len(cand) < 3:
        cand = np.where(t >= tmax)[0]
    if len(cand) == 0:
        return np.nan
    best_k, best_adj = np.nan, -np.inf
    for start in range(cand[0], end - 1):
        tt, cc = t[start:end + 1], c[start:end + 1]
        mm = cc > 0; tt, cc = tt[mm], cc[mm]
        if len(tt) < 3:
            continue
        slope, intercept = np.polyfit(tt, np.log(cc), 1)
        if slope >= 0:
            continue
        resid = np.log(cc) - (slope * tt + intercept)
        ss_res = np.sum(resid ** 2); ss_tot = np.sum((np.log(cc) - np.log(cc).mean()) ** 2)
        if ss_tot <= 0:
            continue
        r2 = 1 - ss_res / ss_tot
        adj = 1 - (1 - r2) * (len(tt) - 1) / (len(tt) - 2)
        if adj > best_adj:
            best_adj, best_k = adj, -slope
    return best_k


def nca_from_curve(t, c, extrapolate_inf=False, back_extrap_zero=True):
    """Standard NCA from one (t, c) curve — applied identically to observed and
    predicted curves. Linear-up/log-down trapezoid; 0->t1 back-extrapolation
    (oral, C(0)=0); lambda_z by best adjusted-R^2. AUClast is the headline AUC
    (config.AUC_STANDARD='last'); AUC_inf is reported for sensitivity.
    Returns dict: AUClast, AUC_inf, Cmax, Tmax, t_half, MRT."""
    t = np.asarray(t, float); c = np.asarray(c, float)
    m = np.isfinite(t) & np.isfinite(c) & (c >= 0)
    t, c = t[m], c[m]
    if len(t) < 3:
        return dict(AUClast=np.nan, AUC_inf=np.nan, Cmax=np.nan,
                    Tmax=np.nan, t_half=np.nan, MRT=np.nan)
    order = np.argsort(t); t, c = t[order], c[order]
    cmax = float(np.max(c)); tmax = float(t[int(np.argmax(c))])

    auc_last, aumc_last = 0.0, 0.0
    for i in range(1, len(t)):
        dt = t[i] - t[i - 1]; c1, c2 = c[i - 1], c[i]
        if c2 < c1 and c1 > 0 and c2 > 0:
            k = (np.log(c1) - np.log(c2)) / dt
            auc_last += (c1 - c2) / k
            aumc_last += (c1 * t[i - 1] - c2 * t[i]) / k + (c1 - c2) / k ** 2
        else:
            auc_last += 0.5 * (c1 + c2) * dt
            aumc_last += 0.5 * (c1 * t[i - 1] + c2 * t[i]) * dt
    if back_extrap_zero and t[0] > 0 and c[0] > 0:
        auc_last += 0.5 * t[0] * c[0]
        aumc_last += c[0] * t[0] ** 2 / 3.0

    kel = _lambda_z(t, c, tmax)
    t_half = float(np.log(2) / kel) if (kel and kel > 0) else np.nan
    auc_inf = auc_last
    mrt = aumc_last / auc_last if auc_last > 0 else np.nan
    if extrapolate_inf and kel and kel > 0 and c[-1] > 0:
        auc_inf = auc_last + c[-1] / kel
        aumc_inf = aumc_last + (t[-1] * c[-1]) / kel + c[-1] / (kel ** 2)
        mrt = aumc_inf / auc_inf if auc_inf > 0 else mrt
    return dict(AUClast=float(auc_last), AUC_inf=float(auc_inf), Cmax=cmax,
                Tmax=tmax, t_half=t_half, MRT=float(mrt) if np.isfinite(mrt) else np.nan)


# ============================================================================
# (4) Splits — ALWAYS compound-level
# ============================================================================
from sklearn.model_selection import GroupKFold, KFold


def random_folds(n, n_splits=C.N_FOLD, seed=C.SEED):
    """Random compound-level K-fold (compounds shuffled, no analogue control)."""
    fold = np.full(n, -1, dtype=int)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for k, (_, te) in enumerate(kf.split(np.arange(n))):
        fold[te] = k
    return fold


def _groupkfold(groups, n_splits):
    groups = np.asarray(groups)
    gkf = GroupKFold(n_splits=n_splits)
    fold = np.full(len(groups), -1, dtype=int)
    for k, (_, te) in enumerate(gkf.split(np.zeros((len(groups), 1)), groups=groups)):
        fold[te] = k
    return fold


def murcko_scaffold(smiles):
    mol = smiles_to_mol(smiles)
    if mol is None:
        return None
    try:
        scaf = MurckoScaffold.GetScaffoldForMol(mol)
        s = Chem.MolToSmiles(scaf)
        return s if s else Chem.MolToSmiles(mol)
    except Exception:
        return Chem.MolToSmiles(mol)


def scaffold_folds(smiles_list, n_splits=C.N_FOLD):
    """GroupKFold by Bemis-Murcko scaffold: analogues stay in the same fold."""
    scaf = np.array([murcko_scaffold(s) for s in smiles_list])
    return _groupkfold(scaf, n_splits)


# ============================================================================
# (5) Plotting — ONE consistent style, English axis labels
# ============================================================================
import matplotlib.pyplot as plt


def set_style():
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": C.DPI,
        "savefig.bbox": "tight",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "legend.frameon": False,
        "font.family": "DejaVu Sans",
    })


def parity(ax, y_true, y_pred, title="", unit="", logscale=True, color=None, annotate=True):
    """Observed-vs-predicted parity panel with 2x/3x fold-error guides."""
    color = color or C.PALETTE["primary"]
    yt, yp = _clean_pair(y_true, y_pred)
    ax.scatter(yt, yp, s=14, alpha=0.5, color=color, edgecolor="none")
    if len(yt):
        lo = min(yt.min(), yp.min()); hi = max(yt.max(), yp.max())
        ax.plot([lo, hi], [lo, hi], "k-", lw=1)
        for f, ls in [(2, "--"), (3, ":")]:
            ax.plot([lo, hi], [lo * f, hi * f], color="grey", ls=ls, lw=0.8)
            ax.plot([lo, hi], [lo / f, hi / f], color="grey", ls=ls, lw=0.8)
        if logscale:
            ax.set_xscale("log"); ax.set_yscale("log")
            m = (hi / lo) ** 0.03  # symmetric margin in log space
            ax.set_xlim(lo / m, hi * m); ax.set_ylim(lo / m, hi * m)
        else:
            m = (hi - lo) * 0.03
            ax.set_xlim(lo - m, hi + m); ax.set_ylim(lo - m, hi + m)
        ax.set_aspect("equal")  # identical scale on both axes -> true 45deg identity line
        if annotate:
            ax.text(0.04, 0.96,
                    f"GMFE={gmfe(yt, yp):.2f}\nRMSLE={rmsle(yt, yp):.2f}\n"
                    f"2-fold={within_fold(yt, yp, 2)*100:.0f}%\nn={len(yt)}",
                    transform=ax.transAxes, va="top", ha="left", fontsize=9)
    ax.set_xlabel(f"Observed {unit}".strip())
    ax.set_ylabel(f"Predicted {unit}".strip())
    ax.set_title(title)
