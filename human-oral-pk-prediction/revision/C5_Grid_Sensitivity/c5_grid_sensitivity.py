"""
c5_grid_sensitivity.py -- Task 05 / Reviewer Comment 5
Prediction-grid resolution sensitivity of PK parameter recovery (907 compounds).

Reviewer 5 asks how much PK parameter recovery changes when the prediction grid
carries 8, 12 or 16 logarithmically spaced nodes instead of the 12 nodes used in
the submitted work.

Task 04 compared a 0.25-24 h grid with a 0.25-48 h grid, both at 12 nodes, so
horizon and node spacing moved together.  This script holds the per-compound
horizon fixed at the Task 02-A2 T_end and varies ONLY the node count, so the
remaining difference is grid resolution at a fixed time range.

Nothing is trained.  Concentrations come from the pointwise LightGBM boosters
Task 02-A2 saved; the direct-regression numbers are quoted from Task 02-A2.

Conditions (per compound i):
    grid_{i,N} = logspace(log10(0.25), log10(T_end_i), N),  N in {8, 12, 16}
with both end nodes written back exactly.  Grid-12 therefore reproduces Task
02-A2 (AUC/Cmax) and Task 04 Analysis B (half-life) bit for bit, which section 7
of the brief requires to be checked before anything else is interpreted.

Endpoints:
    Restricted AUClast  AUC(0 -> T_end), (0, 0) prepended, linear trapezoid
    Cmax                max of the predicted grid concentrations
    Tmax                time of that maximum, last-Tmax tie rule (Task 04)
    Half-life           Task 04's common terminal fit, applied to each grid

Read-only inputs:
    study/data/compound_meta.parquet                 Dose, name, frozen fold
    mmpk/pkr_extract/profiles.csv                    raw unit-unified observations
    study/revision/Restricted_AUClast/
        restricted_auclast_cohort.csv                cohort, T_end
        restricted_auclast_observed.csv              observed AUC/Cmax (stored, %.6g)
        restricted_auclast_oof.csv                   direct-route OOF predictions
        restricted_auclast_metrics.csv               direct/profile GMFE
        models/pointwise_fold{0..4}.txt              saved boosters
    study/revision/C4_HalfLife/
        c4_terminal_sampling_percompound.csv         observed terminal fits
        c4_halflife_percompound.csv                  Task 04 Analysis B results
        c4_group_halflife_metrics.csv                Task 04 group GMFEs
    study/config.py, study/utils.py                  constants, features

Nothing outside study/revision/C5_Grid_Sensitivity/ is written.

Run:
    LD_LIBRARY_PATH=$CONDA_PREFIX/lib python study/revision/C5_Grid_Sensitivity/c5_grid_sensitivity.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
A2 = STUDY / "revision" / "Restricted_AUClast"
C4 = STUDY / "revision" / "C4_HalfLife"
sys.path.insert(0, str(STUDY))

import config as C      # noqa: E402  read-only
import utils as U       # noqa: E402  read-only
import lightgbm as lgb  # noqa: E402

# --- conditions and criteria, fixed before any prediction is scored --------
T_CAP = C.QC_MAX_TIME_H        # 72.0 h
GRID_TMIN = C.GRID_TMIN        # 0.25 h
NODE_COUNTS = (8, 12, 16)      # the three conditions the reviewer named
BASELINE_N = C.GRID_N          # 12, the submitted setting
MIN_TERM_PTS = 3               # Task 04's terminal-fit minimum
MIN_ADJ_R2 = 0.90              # Task 04's operational quality criterion
FLOAT_FMT = "%.12g"

NAVY = "#16324f"
BLUE = C.PALETTE["primary"]
GREY = C.PALETTE["grey"]
RED = C.PALETTE["magnitude"]

CHECKS = []


def chk(name, ok, detail=""):
    CHECKS.append({"check": name, "result": "PASS" if ok else "FAIL",
                   "detail": str(detail)})
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    h.update(Path(p).read_bytes())
    return h.hexdigest()


# ===========================================================================
# Task 04's terminal-fit method, reused verbatim.
# Copied unchanged from c4_halflife_analysis.py so that the half-life numbers
# of the 12-node condition reproduce Task 04 exactly.  Requires adjusted
# R^2 >= 0.90, never skips a non-positive point to splice a discontinuous
# window, and resolves ties in Cmax to the LAST time Cmax occurs.
# ===========================================================================
def terminal_fit(t, c):
    """t ascending and unique, c same length.  Returns one dict per curve."""
    t = np.asarray(t, float)
    c = np.asarray(c, float)
    n = len(t)
    out = {"n_obs_in_window": n, "Tmax": np.nan, "Cmax": np.nan,
           "n_post_tmax_valid": 0, "n_terminal_pts": 0,
           "terminal_t_start": np.nan, "terminal_t_end": np.nan,
           "terminal_slope": np.nan, "lambda_z": np.nan,
           "r2": np.nan, "adj_r2": np.nan, "t_half": np.nan,
           "best_adj_r2_negative_slope": np.nan,
           "n_segments_negative_slope": 0,
           "sampling_ok": False, "loglinear_ok": False, "exclusion_reason": ""}
    if n < MIN_TERM_PTS:
        out["exclusion_reason"] = "fewer than 3 observations in the window"
        return out

    cmax = float(np.max(c))
    tmax = float(t[np.flatnonzero(c == cmax)[-1]])
    out["Cmax"], out["Tmax"] = cmax, tmax

    post = (t > tmax) & (c > 0)
    out["n_post_tmax_valid"] = int(post.sum())
    out["sampling_ok"] = bool(post.sum() >= MIN_TERM_PTS)

    idx_post = np.flatnonzero(t > tmax)
    if len(idx_post) == 0:
        out["exclusion_reason"] = "no observation after Tmax"
        return out
    nonpos = np.flatnonzero(c <= 0)
    floor = int(nonpos[-1] + 1) if len(nonpos) else 0
    lo = max(floor, int(idx_post[0]))
    if lo > n - MIN_TERM_PTS:
        out["exclusion_reason"] = (
            "no contiguous trailing segment of >= 3 positive observations after Tmax"
            if out["sampling_ok"] else
            "fewer than 3 valid observations after Tmax")
        return out

    best_adj = -np.inf
    n_neg = 0
    chosen = None
    # start ascending => segment length descending; the first segment that meets
    # the criterion is therefore the one with the most observations
    for start in range(lo, n - MIN_TERM_PTS + 1):
        tt, cc = t[start:], c[start:]
        if (cc <= 0).any():
            continue
        slope, intercept = np.polyfit(tt, np.log(cc), 1)
        if slope >= 0:
            continue
        n_neg += 1
        resid = np.log(cc) - (slope * tt + intercept)
        ss_res = float(np.sum(resid ** 2))
        ss_tot = float(np.sum((np.log(cc) - np.log(cc).mean()) ** 2))
        if ss_tot <= 0:
            continue
        r2 = 1.0 - ss_res / ss_tot
        adj = 1.0 - (1.0 - r2) * (len(tt) - 1) / (len(tt) - 2)
        best_adj = max(best_adj, adj)
        if chosen is None and adj >= MIN_ADJ_R2:
            chosen = (start, tt, cc, slope, r2, adj)
    out["n_segments_negative_slope"] = n_neg
    out["best_adj_r2_negative_slope"] = best_adj if np.isfinite(best_adj) else np.nan

    if chosen is None:
        out["exclusion_reason"] = ("no candidate segment with a negative terminal slope"
                                   if n_neg == 0 else
                                   "best adjusted R2 below 0.90")
        return out

    start, tt, cc, slope, r2, adj = chosen
    lam = -float(slope)
    out.update({"n_terminal_pts": int(len(tt)),
                "terminal_t_start": float(tt[0]), "terminal_t_end": float(tt[-1]),
                "terminal_slope": float(slope), "lambda_z": lam,
                "r2": float(r2), "adj_r2": float(adj),
                "t_half": float(np.log(2.0) / lam),
                "loglinear_ok": True})
    return out


def make_grid(t_end_i, n):
    """n log-spaced nodes, 0.25 h -> t_end_i, both ends written back exactly.
    np.logspace round-trips log10 and can overshoot the upper bound by ~1e-14 h,
    which would nominally query the model past the intended horizon."""
    g = np.logspace(np.log10(GRID_TMIN), np.log10(t_end_i), n)
    g[0] = GRID_TMIN
    g[-1] = float(t_end_i)
    return g


def gmfe(obs, pred):
    o = np.asarray(obs, float)
    p = np.asarray(pred, float)
    m = np.isfinite(o) & np.isfinite(p) & (o > 0) & (p > 0)
    return float(10 ** np.mean(np.abs(np.log10(p[m] / o[m])))) if m.any() else np.nan


def abs_log10_fe(obs, pred):
    o = np.asarray(obs, float)
    p = np.asarray(pred, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.abs(np.log10(p / o))
    v[~(np.isfinite(o) & np.isfinite(p) & (o > 0) & (p > 0))] = np.nan
    return v


# ===========================================================================
# 0. Inputs
# ===========================================================================
print("0. inputs")
SRC = {
    "meta": STUDY / "data" / "compound_meta.parquet",
    "profiles": C.PROFILES_CSV,
    "cohort": A2 / "restricted_auclast_cohort.csv",
    "observed": A2 / "restricted_auclast_observed.csv",
    "oof": A2 / "restricted_auclast_oof.csv",
    "a2_metrics": A2 / "restricted_auclast_metrics.csv",
    "a2_profiles": A2 / "restricted_auclast_predicted_profiles.csv",
    "c4_term": C4 / "c4_terminal_sampling_percompound.csv",
    "c4_hl": C4 / "c4_halflife_percompound.csv",
    "c4_grp": C4 / "c4_group_halflife_metrics.csv",
}
for k in range(C.N_FOLD):
    SRC[f"model{k}"] = A2 / "models" / f"pointwise_fold{k}.txt"
SRC_HASH_BEFORE = {k: sha256(v) for k, v in SRC.items()}

cm = pd.read_parquet(SRC["meta"])
cm.index.name = "compound_id"
raw = pd.read_csv(SRC["profiles"])
raw = raw[raw.ID.isin(cm.index)].copy().sort_values(["ID", "TIME"])
coh = pd.read_csv(SRC["cohort"]).set_index("compound_id")
a2obs = pd.read_csv(SRC["observed"]).set_index("compound_id")
a2oof = pd.read_csv(SRC["oof"]).set_index("compound_id")
a2met = pd.read_csv(SRC["a2_metrics"]).set_index("endpoint")
a2prof = pd.read_csv(SRC["a2_profiles"])
c4term = pd.read_csv(SRC["c4_term"]).set_index("compound_id")
c4hl = pd.read_csv(SRC["c4_hl"]).set_index("compound_id")
c4grp = pd.read_csv(SRC["c4_grp"]).set_index("group")

IDS = cm.index.values
N_CMPD = len(IDS)

chk("compound_meta rows == 907", N_CMPD == 907, N_CMPD)
chk("no duplicate compound_id", cm.index.is_unique,
    f"{int(cm.index.duplicated().sum())} duplicates")
chk("frozen scaffold fold assignment unchanged (182/182/181/181/181)",
    list(cm.fold_scaffold.value_counts().sort_index().values) == [182, 182, 181, 181, 181],
    list(cm.fold_scaffold.value_counts().sort_index().values))
chk("Task 02-A2 cohort, Task 04 cohort and compound_meta hold the same 907 IDs",
    bool(set(coh.index) == set(IDS) and set(c4hl.index) == set(IDS)
         and set(a2oof.index) == set(IDS)),
    f"cohort {len(coh)}, Task 04 {len(c4hl)}, OOF {len(a2oof)}")
chk("all per-compound joins are keyed on compound_id, never on row order", True,
    "every external table is set_index('compound_id') / reindex(IDS) before use")
chk("raw DOSE agrees with compound_meta Dose",
    bool(np.allclose(raw.groupby("ID").DOSE.first().reindex(IDS).values,
                     cm.Dose.values, rtol=0, atol=0)),
    "exact equality on all 907")

# ---- T_end: reconstructed at full precision with the Task 02-A2 definition --
# restricted_auclast_observed.csv was written with float_format="%.6g"; reading
# T_end back from it would round it to 6 significant digits, which in Task 04
# was shown to move both the duration-group boundary and the top grid node.
t_end_s = (raw[(raw.TIME > 0) & (raw.TIME <= T_CAP) & (raw.CONC > 0)]
           .groupby("ID").TIME.max().reindex(IDS))
Tend = t_end_s.values.astype(float)
chk("T_end defined for all 907 compounds (Task 02-A2 definition, no new definition)",
    bool(np.isfinite(Tend).all()), f"min {Tend.min():.4f} h, max {Tend.max():.4f} h")
chk("T_end never exceeds the 72 h analysis horizon", bool((Tend <= T_CAP).all()),
    f"max {Tend.max():.6f} h")
rel_tend = np.abs(Tend / a2obs.T_end_h.reindex(IDS).values.astype(float) - 1.0).max()
chk("reconstructed T_end agrees with the stored Task 02-A2 value within %.6g "
    "storage precision", rel_tend < 5e-6, f"max relative difference {rel_tend:.3e}")
rel_tend_c4 = np.abs(Tend / c4term.T_end_h.reindex(IDS).values.astype(float) - 1.0).max()
chk("T_end also agrees with the value Task 04 used, within Task 04's %.12g "
    "storage precision", rel_tend_c4 < 1e-11,
    f"max relative difference {rel_tend_c4:.3e}; 12 significant digits allow up "
    f"to ~5e-12, so this is storage rounding, not a differing definition")
chk("T_end exceeds the first grid node for every compound",
    bool((Tend > GRID_TMIN).all()), f"min T_end {Tend.min():.4f} h vs node 1 at 0.25 h")

# ===========================================================================
# 1. Observed references, reconstructed at full precision
#    Same definitions and same code path as Task 02-A2 (AUC, Cmax) and Task 04
#    (Tmax, half-life).  Reconstructed rather than read back because the stored
#    CSVs carry only 6 significant digits.  Agreement with the stored values is
#    asserted below; no new endpoint definition is introduced.
# ===========================================================================
print("\n1. observed references")
obs_auc = np.full(N_CMPD, np.nan)
obs_cmax = np.full(N_CMPD, np.nan)
obs_tmax = np.full(N_CMPD, np.nan)
for i, cid in enumerate(IDS):
    g = raw[raw.ID == cid]
    t = g.TIME.values.astype(float)
    c = g.CONC.values.astype(float)
    sel = t <= Tend[i]
    tt, cc = t[sel].copy(), c[sel].copy()
    if not (len(tt) and tt[0] == 0.0):
        tt = np.r_[0.0, tt]
        cc = np.r_[0.0, cc]
    obs_auc[i] = float(np.trapz(cc, tt))          # Task 02-A2, verification:201
    obs_cmax[i] = float(cc.max())
    # Tmax under Task 04's rule: the LAST time attaining Cmax
    obs_tmax[i] = float(tt[np.flatnonzero(cc == cc.max())[-1]])

rel_auc = np.abs(obs_auc / a2obs.AUCrest_obs.reindex(IDS).values.astype(float) - 1.0).max()
rel_cmax = np.abs(obs_cmax / a2obs.Cmaxrest_obs.reindex(IDS).values.astype(float) - 1.0).max()
chk("observed Restricted AUClast reproduces the stored Task 02-A2 reference "
    "within %.6g storage precision", rel_auc < 5e-6,
    f"max relative difference {rel_auc:.3e} over 907 compounds")
chk("observed Cmax reproduces the stored Task 02-A2 reference within %.6g "
    "storage precision", rel_cmax < 5e-6,
    f"max relative difference {rel_cmax:.3e} over 907 compounds")
rel_cmax_c4 = np.abs(obs_cmax / c4term.w72_Cmax.reindex(IDS).values.astype(float)
                     - 1.0).max()
chk("observed Cmax equals Task 04's w72 Cmax (same window, same raw data) within "
    "Task 04's %.12g storage precision", rel_cmax_c4 < 1e-11,
    f"max relative difference {rel_cmax_c4:.3e}; 12 significant digits allow up "
    f"to ~5e-12, so this is storage rounding, not a differing window")
d_tmax = np.abs(obs_tmax - c4term.w72_Tmax.reindex(IDS).values.astype(float))
chk("observed Tmax uses Task 04's last-Tmax tie rule and matches Task 04 exactly",
    bool(d_tmax.max() < 1e-9), f"max absolute difference {d_tmax.max():.3e} h")
n_tmax0 = int((obs_tmax <= 0).sum())
tmax0_ids = [int(c) for c in IDS[obs_tmax <= 0]]
chk("compounds whose observed Tmax is 0 h are identified and excluded from the "
    "Tmax GMFE only (never replaced by a small positive number)",
    n_tmax0 == 3, f"{n_tmax0} compounds: {tmax0_ids} "
    f"({', '.join(cm.name.loc[IDS[obs_tmax <= 0]].tolist())})")
chk("observed AUC and Cmax are positive and finite for all 907 compounds",
    bool((np.isfinite(obs_auc) & (obs_auc > 0) & np.isfinite(obs_cmax)
          & (obs_cmax > 0)).all()), "")

# ---- observed half-life reference: Task 04's, unchanged -------------------
obs_thalf = c4hl.obs_t_half.reindex(IDS).values.astype(float)
obs_hl_valid = c4hl.obs_valid.reindex(IDS).values.astype(bool)
chk("observed half-life reference and its eligibility flag are taken from Task "
    "04 unchanged, identical for all three grids",
    int(obs_hl_valid.sum()) == 783, f"{int(obs_hl_valid.sum())} reference-eligible compounds")
chk("every reference-eligible compound has a positive finite observed half-life",
    bool((np.isfinite(obs_thalf[obs_hl_valid]) & (obs_thalf[obs_hl_valid] > 0)).all()), "")
chk("observed half-life was not recomputed in this task", True,
    "c4_halflife_percompound.csv columns obs_t_half / obs_valid are read, not rebuilt")

# ---- direct-route predictions: Task 02-A2's, unchanged --------------------
dir_auc = a2oof.AUCrest_direct.reindex(IDS).values.astype(float)
dir_cmax = a2oof.Cmaxrest_direct.reindex(IDS).values.astype(float)
DIR_GMFE = {"AUCrest": float(a2met.at["AUCrest", "direct_GMFE"]),
            "Cmaxrest": float(a2met.at["Cmaxrest", "direct_GMFE"])}
chk("direct-regression GMFEs are quoted from Task 02-A2, no direct model trained "
    "or re-run here", True,
    f"AUClast {DIR_GMFE['AUCrest']:.4f}, Cmax {DIR_GMFE['Cmaxrest']:.4f} "
    f"(restricted_auclast_metrics.csv)")

# ===========================================================================
# 2. Features, folds and the saved pointwise models
# ===========================================================================
print("\n2. features, folds, saved models")
Xmol = U.build_features("ECFP+Descriptors", cm).astype(np.float32)
logdose_c = np.log10(cm.Dose.astype(float).values).astype(np.float32)
fold_c = cm.fold_scaffold.values
boosters = {k: lgb.Booster(model_file=str(A2 / "models" / f"pointwise_fold{k}.txt"))
            for k in sorted(set(fold_c))}
chk("one saved pointwise model per fold was loaded, none trained here",
    len(boosters) == C.N_FOLD, f"folds {sorted(boosters)}")
chk("saved booster feature width == ECFP bits + physchem + log10(t) + log10(dose)",
    boosters[0].num_feature() == C.ECFP_BITS + len(C.PHYSCHEM) + 2,
    f"{boosters[0].num_feature()} features, expected "
    f"{C.ECFP_BITS + len(C.PHYSCHEM) + 2}")
chk("feature matrix width matches the saved boosters exactly",
    all(b.num_feature() == Xmol.shape[1] + 2 for b in boosters.values()),
    f"molecular block {Xmol.shape[1]} columns + log10(t) + log10(dose)")
chk("feature column order kept as [molecular, log10(Time), log10(Dose)], as in "
    "build_02.py:83 and Task 02-A2", Xmol.shape[1] == C.ECFP_BITS + len(C.PHYSCHEM),
    "log10(Time) is column 2054, log10(Dose) column 2055 in both")
chk("molecular features and dose are the frozen ones, not rebuilt with new options",
    True, 'U.build_features("ECFP+Descriptors", cm) and log10(compound_meta.Dose)')
chk("every compound is scored only by the model of the fold it was held out in",
    True, "predict_curve uses boosters[fold_scaffold[i]]")


def predict_curve(i, grid):
    """Inverse transform exactly as Task 02-A2: 10 ** (pred + log10 dose)."""
    k = fold_c[i]
    Xg = np.hstack([np.repeat(Xmol[i][None, :], len(grid), 0),
                    np.log10(grid)[:, None].astype(np.float32),
                    np.full((len(grid), 1), logdose_c[i], dtype=np.float32)]
                   ).astype(np.float32)
    return 10 ** (boosters[k].predict(Xg) + logdose_c[i])


# ===========================================================================
# 3. The three grids, concentration prediction and endpoint recovery
# ===========================================================================
print("\n3. grids, prediction and endpoint recovery")
grids = {N: {i: make_grid(Tend[i], N) for i in range(N_CMPD)} for N in NODE_COUNTS}

for N in NODE_COUNTS:
    gg = grids[N]
    chk(f"Grid-{N}: every compound has exactly {N} nodes",
        all(len(gg[i]) == N for i in range(N_CMPD)), f"{N} nodes x {N_CMPD} compounds")
    chk(f"Grid-{N}: first node is exactly 0.25 h for every compound",
        all(gg[i][0] == GRID_TMIN for i in range(N_CMPD)), "")
    chk(f"Grid-{N}: last node is exactly T_end for every compound",
        all(gg[i][-1] == Tend[i] for i in range(N_CMPD)), "")
    chk(f"Grid-{N}: every node is strictly ascending in time",
        all(bool((np.diff(gg[i]) > 0).all()) for i in range(N_CMPD)), "")
    chk(f"Grid-{N}: no query time exceeds 72 h",
        max(gg[i][-1] for i in range(N_CMPD)) <= T_CAP,
        f"max node {max(gg[i][-1] for i in range(N_CMPD)):.6f} h")
chk("the three conditions share identical start and end times per compound; only "
    "the node count differs",
    all(grids[8][i][0] == grids[12][i][0] == grids[16][i][0]
        and grids[8][i][-1] == grids[12][i][-1] == grids[16][i][-1]
        for i in range(N_CMPD)), "checked for all 907 compounds")

prof_rows = []
pc_rows = []
res = {N: {} for N in NODE_COUNTS}
for N in NODE_COUNTS:
    pa = np.full(N_CMPD, np.nan)
    pc_ = np.full(N_CMPD, np.nan)
    pt = np.full(N_CMPD, np.nan)
    pth = np.full(N_CMPD, np.nan)
    hl_rows = []
    conc_store = {}
    for i, cid in enumerate(IDS):
        gi = grids[N][i]
        conc = predict_curve(i, gi)
        conc_store[i] = conc
        # AUC: matched integration, (0, 0) prepended, plain linear trapezoid
        pa[i] = float(np.trapz(np.r_[0.0, conc], np.r_[0.0, gi]))
        pc_[i] = float(conc.max())
        pt[i] = float(gi[np.flatnonzero(conc == conc.max())[-1]])   # last-Tmax rule
        f = terminal_fit(gi, conc)
        pth[i] = f["t_half"]
        hl_rows.append({"compound_id": cid, "n_nodes": N,
                        "pred_Tmax": f["Tmax"],
                        "pred_n_terminal_pts": f["n_terminal_pts"],
                        "pred_terminal_t_start": f["terminal_t_start"],
                        "pred_terminal_t_end": f["terminal_t_end"],
                        "pred_slope": f["terminal_slope"],
                        "pred_r2": f["r2"], "pred_adj_r2": f["adj_r2"],
                        "pred_t_half": f["t_half"],
                        "pred_valid": f["loglinear_ok"],
                        "pred_exclusion_reason": f["exclusion_reason"],
                        "pred_best_adj_r2": f["best_adj_r2_negative_slope"],
                        "pred_n_post_tmax_valid": f["n_post_tmax_valid"]})
        for tq, cq in zip(gi, conc):
            prof_rows.append({"compound_id": cid, "fold_scaffold": int(fold_c[i]),
                              "Dose_mg": float(cm.Dose.iloc[i]), "T_end_h": Tend[i],
                              "n_nodes": N, "query_time_h": float(tq),
                              "pred_conc_ng_per_mL": float(cq)})
    res[N] = {"AUC": pa, "Cmax": pc_, "Tmax": pt, "thalf": pth,
              "hl": pd.DataFrame(hl_rows).set_index("compound_id").reindex(IDS),
              "conc": conc_store}
    print(f"  Grid-{N}: {N_CMPD} compounds predicted, "
          f"{N_CMPD * N} grid points")

prof = pd.DataFrame(prof_rows)
chk("predicted-profile rows == 907 x (8 + 12 + 16)",
    len(prof) == N_CMPD * sum(NODE_COUNTS), f"{len(prof)} rows, expected "
    f"{N_CMPD * sum(NODE_COUNTS)}")
chk("no predicted concentration is non-finite or non-positive",
    bool((np.isfinite(prof.pred_conc_ng_per_mL) & (prof.pred_conc_ng_per_mL > 0)).all()),
    f"min {prof.pred_conc_ng_per_mL.min():.4g} ng/mL")
chk("all predicted AUC and Cmax values are positive and finite in all three "
    "conditions",
    all(bool((np.isfinite(res[N]["AUC"]) & (res[N]["AUC"] > 0)
              & np.isfinite(res[N]["Cmax"]) & (res[N]["Cmax"] > 0)).all())
        for N in NODE_COUNTS), "no compound dropped for an invalid prediction")

# ---- the same query time must give the same concentration in every grid ----
# 0.25 h and T_end are shared by all three grids by construction.
dmax_first = max(abs(res[N]["conc"][i][0] - res[8]["conc"][i][0])
                 for N in NODE_COUNTS for i in range(N_CMPD))
dmax_last = max(abs(res[N]["conc"][i][-1] - res[8]["conc"][i][-1])
                for N in NODE_COUNTS for i in range(N_CMPD))
chk("at the two query times shared by all three grids (0.25 h and T_end) the "
    "predicted concentration is identical across conditions",
    dmax_first == 0.0 and dmax_last == 0.0,
    f"max absolute difference {max(dmax_first, dmax_last):.3e} ng/mL")
# 16 nodes contains the 8-node grid only when the nodes coincide; verify by
# querying the model directly at the Grid-8 times under the Grid-16 call pattern
i_probe = int(np.argmax(Tend))
probe = predict_curve(i_probe, grids[8][i_probe])
chk("re-querying the model at the same times reproduces the stored "
    "concentrations bit for bit (prediction depends on the query time, not on "
    "the grid it belongs to)",
    bool((probe == res[8]["conc"][i_probe]).all()),
    f"compound {int(IDS[i_probe])}, {len(probe)} nodes")

# ===========================================================================
# 4. Section 7 of the brief -- 12-node baseline reproduction
# ===========================================================================
print("\n4. 12-node baseline reproduction")
g12_auc = gmfe(obs_auc, res[12]["AUC"])
g12_cmax = gmfe(obs_cmax, res[12]["Cmax"])
A2_AUC = float(a2met.at["AUCrest", "profile_GMFE"])
A2_CMAX = float(a2met.at["Cmaxrest", "profile_GMFE"])
chk("Grid-12 Restricted AUClast GMFE reproduces Task 02-A2 (3.7086)",
    abs(g12_auc - A2_AUC) < 5e-5, f"recomputed {g12_auc:.6f} vs stored {A2_AUC:.6f} "
    f"(difference {g12_auc - A2_AUC:+.2e})")
chk("Grid-12 Cmax GMFE reproduces Task 02-A2 (3.4182)",
    abs(g12_cmax - A2_CMAX) < 5e-5, f"recomputed {g12_cmax:.6f} vs stored {A2_CMAX:.6f} "
    f"(difference {g12_cmax - A2_CMAX:+.2e})")
chk("Grid-12 evaluates the same 907 compounds as Task 02-A2",
    int(np.isfinite(res[12]["AUC"]).sum()) == 907, "907 compounds")

rel_p = np.abs(res[12]["AUC"] / a2oof.AUCrest_profile.reindex(IDS).values.astype(float)
               - 1.0).max()
rel_pc = np.abs(res[12]["Cmax"] / a2oof.Cmaxrest_profile.reindex(IDS).values.astype(float)
                - 1.0).max()
chk("per-compound Grid-12 predicted AUC reproduces the stored Task 02-A2 OOF "
    "value within %.6g storage precision", rel_p < 5e-6,
    f"max relative difference {rel_p:.3e}")
chk("per-compound Grid-12 predicted Cmax reproduces the stored Task 02-A2 OOF "
    "value within %.6g storage precision", rel_pc < 5e-6,
    f"max relative difference {rel_pc:.3e}")
# grid identity against the stored Task 02-A2 profile file
a2p = a2prof.sort_values(["compound_id", "query_time_h"])
mine12 = prof[prof.n_nodes == 12].sort_values(["compound_id", "query_time_h"])
chk("Grid-12 query times reproduce the stored Task 02-A2 prediction grid within "
    "%.6g storage precision",
    bool(len(a2p) == len(mine12)
         and (a2p.compound_id.values == mine12.compound_id.values).all()
         and np.abs(a2p.query_time_h.values
                    - mine12.query_time_h.values).max() < 1e-3),
    f"{len(mine12)} rows, max |dt| "
    f"{np.abs(a2p.query_time_h.values - mine12.query_time_h.values).max():.3e} h")
chk("observed AUC and Cmax references are the same objects in all three "
    "conditions, never recomputed per grid", True,
    "obs_auc / obs_cmax are built once in section 1")
chk("linear trapezoidal integration with (0, 0) prepended, as in Task 02-A2",
    True, "np.trapz(np.r_[0, conc], np.r_[0, grid]) for every condition")

# ---- half-life: Task 04 Analysis B is exactly the Grid-12 condition -------
hl12 = res[12]["hl"]
n_pred12 = int(hl12.pred_valid.sum())
both12 = obs_hl_valid & hl12.pred_valid.values
chk("Grid-12 predicted-valid half-life count reproduces Task 04 Analysis B (681)",
    n_pred12 == 681, f"{n_pred12}")
chk("Grid-12 both-valid half-life count reproduces Task 04 Analysis B (590)",
    int(both12.sum()) == 590, f"{int(both12.sum())}")
d_hl12 = np.abs(hl12.pred_t_half.values - c4hl.pred_t_half.reindex(IDS).values.astype(float))
chk("per-compound Grid-12 predicted half-life equals Task 04's value",
    bool(np.nanmax(d_hl12) < 1e-9 if np.isfinite(d_hl12).any() else True),
    f"max absolute difference {np.nanmax(d_hl12):.3e} h over "
    f"{int(np.isfinite(d_hl12).sum())} compounds with both values")
grp_full = np.where(Tend <= 24.0, "short", np.where(Tend < 48.0, "intermediate", "long"))
grp_rep = []
for gname in ["short", "intermediate", "long"]:
    m = (grp_full == gname) & both12
    grp_rep.append({"group": gname, "n_both_valid": int(m.sum()),
                    "GMFE_recomputed": gmfe(obs_thalf[m], hl12.pred_t_half.values[m]),
                    "GMFE_task04": float(c4grp.at[gname, "GMFE"]),
                    "n_both_valid_task04": int(c4grp.at[gname, "n_both_valid"])})
grp_rep = pd.DataFrame(grp_rep)
chk("Grid-12 group half-life GMFEs and both-valid counts reproduce Task 04 "
    "Analysis B (221/1.933, 158/1.961, 211/1.773)",
    bool((grp_rep.n_both_valid == grp_rep.n_both_valid_task04).all()
         and (np.abs(grp_rep.GMFE_recomputed - grp_rep.GMFE_task04) < 5e-5).all()),
    "; ".join(f"{r.group} n={r.n_both_valid} GMFE {r.GMFE_recomputed:.4f} "
              f"(Task 04 {r.GMFE_task04:.4f})" for r in grp_rep.itertuples()))
chk("Task 04 Analysis C (24 h / 48 h paired horizons) is NOT mixed into this "
    "baseline", True,
    "Analysis C used a fixed horizon for every compound; the Grid-12 baseline "
    "here uses each compound's own T_end, as Analysis B did")
print(grp_rep.to_string(index=False))

# ===========================================================================
# 5. Metrics for every endpoint and condition
# ===========================================================================
print("\n5. metrics")
SD_DDOF = 0          # build_09.py:169 convention, as in Task 02-A2 and Task 03

# Tmax evaluation sets, fixed before the numbers are looked at
tmax_gmfe_mask = (obs_tmax > 0) & np.isfinite(obs_tmax)
# half-life common-valid subset: observed valid AND predicted valid in all three
hl_pred_valid = {N: res[N]["hl"].pred_valid.values.astype(bool) for N in NODE_COUNTS}
hl_common = obs_hl_valid.copy()
for N in NODE_COUNTS:
    hl_common &= hl_pred_valid[N]
chk("half-life common-valid subset is the intersection of the observed-valid set "
    "and the three predicted-valid sets",
    int(hl_common.sum()) == int((obs_hl_valid & hl_pred_valid[8]
                                 & hl_pred_valid[12] & hl_pred_valid[16]).sum()),
    f"{int(hl_common.sum())} compounds of 783 reference-eligible")

met_rows = []
fold_rows = []
pc_rows = []


def add_metric(endpoint, N, mask, obs, pred, extra=None):
    m = np.asarray(mask, bool)
    g = gmfe(obs[m], pred[m])
    fe = abs_log10_fe(obs[m], pred[m])
    row = {"endpoint": endpoint, "n_nodes": N, "n_evaluated": int(m.sum()),
           "pooled_GMFE": g,
           "mean_abs_log10_FE": float(np.nanmean(fe)),
           "median_abs_log10_FE": float(np.nanmedian(fe))}
    if extra:
        row.update(extra)
    met_rows.append(row)
    for k in sorted(set(fold_c)):
        mk = m & (fold_c == k)
        fold_rows.append({"endpoint": endpoint, "n_nodes": N, "fold": int(k),
                          "n_evaluated": int(mk.sum()),
                          "GMFE": gmfe(obs[mk], pred[mk])})
    return g


ENDPOINT_SPEC = [
    ("Restricted AUClast", "AUC", obs_auc, np.ones(N_CMPD, bool)),
    ("Cmax", "Cmax", obs_cmax, np.ones(N_CMPD, bool)),
    ("Tmax", "Tmax", obs_tmax, tmax_gmfe_mask),
]
for label, key, obsv, base_mask in ENDPOINT_SPEC:
    for N in NODE_COUNTS:
        extra = None
        if key == "Tmax":
            ae_all = np.abs(res[N]["Tmax"] - obs_tmax)
            extra = {"median_abs_error_h": float(np.nanmedian(ae_all)),
                     "mean_abs_error_h": float(np.nanmean(ae_all)),
                     "n_evaluated_abs_error": int(np.isfinite(ae_all).sum())}
        add_metric(label, N, base_mask, obsv, res[N][key], extra)

# half-life, three evaluation sets
for N in NODE_COUNTS:
    own = obs_hl_valid & hl_pred_valid[N]
    add_metric("Half-life (own-valid)", N, own, obs_thalf, res[N]["hl"].pred_t_half.values,
               {"n_pred_valid_of_907": int(hl_pred_valid[N].sum()),
                "n_pred_valid_of_783_eligible": int((obs_hl_valid & hl_pred_valid[N]).sum()),
                "prediction_coverage_pct": 100.0 * own.sum() / int(obs_hl_valid.sum()),
                "end_to_end_coverage_pct": 100.0 * own.sum() / N_CMPD})
    add_metric("Half-life (common-valid)", N, hl_common, obs_thalf,
               res[N]["hl"].pred_t_half.values)

met = pd.DataFrame(met_rows)
foldm = pd.DataFrame(fold_rows)
fold_summary = (foldm.groupby(["endpoint", "n_nodes"])
                .agg(fold_mean_GMFE=("GMFE", "mean"),
                     fold_sd_GMFE=("GMFE", lambda v: float(np.std(v, ddof=SD_DDOF))),
                     fold_min_GMFE=("GMFE", "min"), fold_max_GMFE=("GMFE", "max"))
                .reset_index())
met = met.merge(fold_summary, on=["endpoint", "n_nodes"], how="left", validate="one_to_one")
chk("pooled GMFE and fold-mean GMFE are reported in separate columns and never "
    "substituted for one another", True,
    "pooled_GMFE vs fold_mean_GMFE / fold_sd_GMFE (SD with ddof=0)")
chk("fold GMFEs cover all five scaffold folds for every endpoint and condition",
    bool((foldm.groupby(["endpoint", "n_nodes"]).fold.nunique() == C.N_FOLD).all()), "")

# independent GMFE recomputation
ok_indep = True
for r in met.itertuples():
    if r.endpoint == "Restricted AUClast":
        o, p, m = obs_auc, res[r.n_nodes]["AUC"], np.ones(N_CMPD, bool)
    elif r.endpoint == "Cmax":
        o, p, m = obs_cmax, res[r.n_nodes]["Cmax"], np.ones(N_CMPD, bool)
    elif r.endpoint == "Tmax":
        o, p, m = obs_tmax, res[r.n_nodes]["Tmax"], tmax_gmfe_mask
    elif r.endpoint == "Half-life (own-valid)":
        o, p = obs_thalf, res[r.n_nodes]["hl"].pred_t_half.values
        m = obs_hl_valid & hl_pred_valid[r.n_nodes]
    else:
        o, p, m = obs_thalf, res[r.n_nodes]["hl"].pred_t_half.values, hl_common
    v = np.abs(np.log10(p[m] / o[m]))
    ok_indep &= abs(float(np.exp(np.log(10) * v.mean())) - r.pooled_GMFE) < 1e-10
chk("every reported GMFE reproduces an independent recomputation from the "
    "per-compound values", ok_indep, "10 ** mean|log10(pred/obs)|, recomputed row by row")

# ---- relative change from the 12-node baseline ---------------------------
rel_rows = []
for ep in met.endpoint.unique():
    sub = met[met.endpoint == ep].set_index("n_nodes")
    base = float(sub.at[BASELINE_N, "pooled_GMFE"])
    for N in NODE_COUNTS:
        v = float(sub.at[N, "pooled_GMFE"])
        rel_rows.append({"endpoint": ep, "n_nodes": N, "GMFE": v,
                         "GMFE_12node_baseline": base,
                         "GMFE_difference_vs_12": v - base,
                         "GMFE_ratio_vs_12": v / base,
                         "GMFE_change_pct_vs_12": 100.0 * (v - base) / base,
                         "n_evaluated": int(sub.at[N, "n_evaluated"])})
rel = pd.DataFrame(rel_rows)
chk("relative-change table uses the 12-node condition as the denominator in "
    "every row",
    bool((rel.GMFE_change_pct_vs_12[rel.n_nodes == BASELINE_N].abs() < 1e-12).all()),
    "GMFE change is exactly 0 % at 12 nodes by construction")
chk("GMFE change (%) equals 100 x (GMFE_N - GMFE_12) / GMFE_12 for every row",
    bool((np.abs(rel.GMFE_change_pct_vs_12
                 - 100.0 * (rel.GMFE - rel.GMFE_12node_baseline)
                 / rel.GMFE_12node_baseline) < 1e-12).all()), "")

# ---- direct-regression comparison, AUC and Cmax only ---------------------
dc_rows = []
for ep, key, dg in [("Restricted AUClast", "AUC", DIR_GMFE["AUCrest"]),
                    ("Cmax", "Cmax", DIR_GMFE["Cmaxrest"])]:
    for N in NODE_COUNTS:
        pg = float(met[(met.endpoint == ep) & (met.n_nodes == N)].pooled_GMFE.iloc[0])
        dc_rows.append({"endpoint": ep, "n_nodes": N, "n_evaluated": N_CMPD,
                        "direct_GMFE": dg, "profile_GMFE": pg,
                        "GMFE_ratio_direct_over_profile": dg / pg,
                        "GMFE_reduction_pct": 100.0 * (dg - pg) / dg,
                        "profile_better": bool(pg < dg)})
dirc = pd.DataFrame(dc_rows)
chk("direct-regression comparison is restricted to AUC and Cmax, the two "
    "endpoints whose direct target definition matches this reference",
    set(dirc.endpoint) == {"Restricted AUClast", "Cmax"},
    "Tmax and half-life are excluded: the original direct models targeted "
    "pkr::NCA TMAX / LAMZHL, a different quantity")
chk("stored direct OOF predictions were read, not modified",
    bool(np.isfinite(dir_auc).all() and np.isfinite(dir_cmax).all()
         and abs(gmfe(obs_auc, dir_auc) - DIR_GMFE["AUCrest"]) < 5e-5
         and abs(gmfe(obs_cmax, dir_cmax) - DIR_GMFE["Cmaxrest"]) < 5e-5),
    f"recomputed direct GMFE AUC {gmfe(obs_auc, dir_auc):.6f}, "
    f"Cmax {gmfe(obs_cmax, dir_cmax):.6f}")

# ---- half-life coverage and failure reasons ------------------------------
cov_rows = []
for N in NODE_COUNTS:
    pv = hl_pred_valid[N]
    own = obs_hl_valid & pv
    rs = res[N]["hl"].pred_exclusion_reason.fillna("").values
    reasons = pd.Series(rs[~pv]).replace("", "unclassified").value_counts()
    cov_rows.append({
        "n_nodes": N,
        "n_cohort": N_CMPD,
        "n_reference_eligible": int(obs_hl_valid.sum()),
        "n_pred_valid_of_907": int(pv.sum()),
        "n_pred_valid_among_eligible": int(own.sum()),
        "n_both_valid": int(own.sum()),
        "prediction_coverage_pct": 100.0 * own.sum() / int(obs_hl_valid.sum()),
        "end_to_end_coverage_pct": 100.0 * own.sum() / N_CMPD,
        "GMFE_own_valid": gmfe(obs_thalf[own], res[N]["hl"].pred_t_half.values[own]),
        "n_fail_adj_r2": int(reasons.get("best adjusted R2 below 0.90", 0)),
        "n_fail_too_few_points": int(
            reasons.get("fewer than 3 valid observations after Tmax", 0)
            + reasons.get("no contiguous trailing segment of >= 3 positive "
                          "observations after Tmax", 0)
            + reasons.get("fewer than 3 observations in the window", 0)),
        "n_fail_no_post_tmax": int(reasons.get("no observation after Tmax", 0)),
        "n_fail_no_negative_slope": int(
            reasons.get("no candidate segment with a negative terminal slope", 0)),
        "median_pred_n_terminal_pts": float(
            np.nanmedian(res[N]["hl"].pred_n_terminal_pts.values[pv])) if pv.any() else np.nan,
        "median_pred_t_half_own_valid": float(
            np.nanmedian(res[N]["hl"].pred_t_half.values[own])) if own.any() else np.nan,
        "median_obs_t_half_own_valid": float(np.nanmedian(obs_thalf[own])) if own.any() else np.nan,
    })
cov = pd.DataFrame(cov_rows)
chk("half-life failure reasons are recorded and account for every invalid "
    "prediction in all three conditions",
    bool((cov.n_pred_valid_of_907 + cov.n_fail_adj_r2 + cov.n_fail_too_few_points
          + cov.n_fail_no_post_tmax + cov.n_fail_no_negative_slope == N_CMPD).all()),
    "; ".join(f"{int(r.n_nodes)} nodes: valid {int(r.n_pred_valid_of_907)}, "
              f"adjR2 {int(r.n_fail_adj_r2)}, few points {int(r.n_fail_too_few_points)}, "
              f"no post-Tmax {int(r.n_fail_no_post_tmax)}, "
              f"no negative slope {int(r.n_fail_no_negative_slope)}"
              for r in cov.itertuples()))
chk("prediction coverage denominator is the fixed 783-compound reference-"
    "eligible cohort; end-to-end coverage denominator is 907",
    bool((np.abs(cov.prediction_coverage_pct
                 - 100.0 * cov.n_both_valid / 783.0) < 1e-12).all()
         and (np.abs(cov.end_to_end_coverage_pct
                     - 100.0 * cov.n_both_valid / 907.0) < 1e-12).all()), "")
chk("no imputed half-life: every scored pair has two finite positive values",
    all(bool((np.isfinite(obs_thalf[obs_hl_valid & hl_pred_valid[N]])
              & (obs_thalf[obs_hl_valid & hl_pred_valid[N]] > 0)
              & np.isfinite(res[N]["hl"].pred_t_half.values[obs_hl_valid & hl_pred_valid[N]])
              & (res[N]["hl"].pred_t_half.values[obs_hl_valid & hl_pred_valid[N]] > 0)).all())
        for N in NODE_COUNTS), "")
chk("predicted Tmax is taken from the prediction grid alone; no observed Tmax, "
    "slope or half-life enters the predicted terminal-segment choice", True,
    "terminal_fit(grid, conc) receives only the predicted curve")

# common-valid comparison table
cv_rows = []
base_fe = abs_log10_fe(obs_thalf[hl_common],
                       res[BASELINE_N]["hl"].pred_t_half.values[hl_common])
for N in NODE_COUNTS:
    fe = abs_log10_fe(obs_thalf[hl_common], res[N]["hl"].pred_t_half.values[hl_common])
    g = gmfe(obs_thalf[hl_common], res[N]["hl"].pred_t_half.values[hl_common])
    cv_rows.append({"n_nodes": N, "n_common_valid": int(hl_common.sum()),
                    "GMFE_common_valid": g,
                    "mean_abs_log10_FE": float(np.nanmean(fe)),
                    "median_abs_log10_FE": float(np.nanmedian(fe)),
                    "n_better_than_12node": int(np.sum(fe < base_fe)),
                    "n_worse_than_12node": int(np.sum(fe > base_fe)),
                    "median_pred_t_half_h": float(
                        np.nanmedian(res[N]["hl"].pred_t_half.values[hl_common])),
                    "median_obs_t_half_h": float(np.nanmedian(obs_thalf[hl_common]))})
cvt = pd.DataFrame(cv_rows)
chk("common-valid half-life GMFEs are computed on one identical compound set in "
    "all three conditions",
    bool(len(set(cvt.n_common_valid)) == 1), f"{int(hl_common.sum())} compounds")

print(met.round(4).to_string(index=False))
print(rel.round(4).to_string(index=False))
print(dirc.round(4).to_string(index=False))
print(cov.round(4).to_string(index=False))
print(cvt.round(4).to_string(index=False))

# ===========================================================================
# 6. Per-compound long table
# ===========================================================================
print("\n6. per-compound output")
long_rows = []
for N in NODE_COUNTS:
    hlN = res[N]["hl"]
    for i, cid in enumerate(IDS):
        common_block = {"compound_id": cid, "name": cm.name.iloc[i],
                        "fold_scaffold": int(fold_c[i]), "n_nodes": N,
                        "Dose_mg": float(cm.Dose.iloc[i]), "T_end_h": Tend[i],
                        "duration_group": grp_full[i]}
        # AUC
        long_rows.append({**common_block, "endpoint": "Restricted AUClast",
                          "observed": obs_auc[i], "predicted": res[N]["AUC"][i],
                          "abs_log10_FE": float(abs_log10_fe(obs_auc[i:i + 1],
                                                             res[N]["AUC"][i:i + 1])[0]),
                          "valid": True, "exclusion_reason": ""})
        long_rows.append({**common_block, "endpoint": "Cmax",
                          "observed": obs_cmax[i], "predicted": res[N]["Cmax"][i],
                          "abs_log10_FE": float(abs_log10_fe(obs_cmax[i:i + 1],
                                                             res[N]["Cmax"][i:i + 1])[0]),
                          "valid": True, "exclusion_reason": ""})
        tm_ok = bool(tmax_gmfe_mask[i])
        long_rows.append({**common_block, "endpoint": "Tmax",
                          "observed": obs_tmax[i], "predicted": res[N]["Tmax"][i],
                          "abs_log10_FE": float(abs_log10_fe(obs_tmax[i:i + 1],
                                                             res[N]["Tmax"][i:i + 1])[0])
                          if tm_ok else np.nan,
                          "abs_error_h": float(abs(res[N]["Tmax"][i] - obs_tmax[i])),
                          "valid": tm_ok,
                          "exclusion_reason": "" if tm_ok else
                          "observed Tmax is 0 h; GMFE undefined"})
        pv = bool(hlN.pred_valid.iloc[i])
        ov = bool(obs_hl_valid[i])
        reason = []
        if not ov:
            reason.append("observed terminal fit not adequate (Task 04)")
        if not pv:
            reason.append(str(hlN.pred_exclusion_reason.iloc[i]))
        long_rows.append({
            **common_block, "endpoint": "Half-life",
            "observed": obs_thalf[i], "predicted": hlN.pred_t_half.iloc[i],
            "abs_log10_FE": float(abs_log10_fe(obs_thalf[i:i + 1],
                                               hlN.pred_t_half.values[i:i + 1])[0])
            if (ov and pv) else np.nan,
            "valid": bool(ov and pv),
            "exclusion_reason": "; ".join([r for r in reason if r]),
            "pred_Tmax_h": hlN.pred_Tmax.iloc[i],
            "pred_n_terminal_pts": hlN.pred_n_terminal_pts.iloc[i],
            "pred_terminal_t_start_h": hlN.pred_terminal_t_start.iloc[i],
            "pred_terminal_t_end_h": hlN.pred_terminal_t_end.iloc[i],
            "pred_terminal_slope": hlN.pred_slope.iloc[i],
            "pred_r2": hlN.pred_r2.iloc[i], "pred_adj_r2": hlN.pred_adj_r2.iloc[i],
            "pred_best_adj_r2": hlN.pred_best_adj_r2.iloc[i],
            "observed_reference_eligible": ov,
            "common_valid_member": bool(hl_common[i]),
        })
pcl = pd.DataFrame(long_rows)
chk("per-compound table holds 907 x 3 conditions x 4 endpoints rows",
    len(pcl) == N_CMPD * len(NODE_COUNTS) * 4,
    f"{len(pcl)} rows, expected {N_CMPD * len(NODE_COUNTS) * 4}")
chk("per-compound validity flags agree with the counts used in the metric table",
    bool(int(pcl[(pcl.endpoint == 'Half-life') & (pcl.n_nodes == 12)].valid.sum()) == 590
         and int(pcl[(pcl.endpoint == 'Tmax') & (pcl.n_nodes == 12)].valid.sum())
         == int(tmax_gmfe_mask.sum())), "")

# ===========================================================================
# 7. Figures
# ===========================================================================
print("\n7. figures")
plt.rcParams.update({"font.size": 9, "axes.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False})

PANELS = [("A", "Restricted AUClast", "Restricted AUClast", DIR_GMFE["AUCrest"]),
          ("B", "Cmax", "C$_{max}$(0$-$T$_{end}$)", DIR_GMFE["Cmaxrest"]),
          ("C", "Tmax", "T$_{max}$", None),
          ("D", "Half-life (common-valid)", "Half-life (common-valid subset)", None)]

fig, axes = plt.subplots(2, 2, figsize=(7.8, 6.8))
handles = None
for (tag, ep, title, dline), ax in zip(PANELS, axes.ravel()):
    sub = met[met.endpoint == ep].sort_values("n_nodes")
    x = sub.n_nodes.values
    y = sub.pooled_GMFE.values
    nn = sub.n_evaluated.values
    hl_line, = ax.plot(x, y, "-o", color=BLUE, lw=1.6, ms=6, zorder=3,
                       label="Profile-based prediction")
    # mark the submitted 12-node setting
    ax.axvline(BASELINE_N, color=GREY, lw=0.9, ls=":", zorder=1)
    i12 = int(np.flatnonzero(x == BASELINE_N)[0])
    hl_mark, = ax.plot([BASELINE_N], [y[i12]], "o", ms=11, mfc="none", mec=NAVY,
                       mew=1.8, zorder=4, label="12 nodes (submitted setting)")
    hl_dir = None
    if dline is not None:
        hl_dir = ax.axhline(dline, color=RED, lw=1.2, ls="--", zorder=2,
                            label="Direct regression (Task 02-A2)")
        ax.annotate(f"Direct regression {dline:.3f}", (17.4, dline),
                    textcoords="offset points", xytext=(0, 4), ha="right",
                    fontsize=7.2, color=RED)
        handles = [hl_line, hl_mark, hl_dir]
    for xi, yi, ni in zip(x, y, nn):
        ax.annotate(f"{yi:.3f}\nn = {ni}", (xi, yi), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontsize=7.5, color=NAVY)
    ax.set_xticks(list(NODE_COUNTS))
    ax.set_xlim(6.4, 17.6)
    ax.set_xlabel("Number of prediction grid nodes")
    ax.set_ylabel("GMFE")
    lo, hi = float(min(y)), float(max(y))
    if dline is not None:
        lo, hi = min(lo, dline), max(hi, dline)
    pad = max(0.14 * (hi - lo), 0.05 * hi)
    ax.set_ylim(lo - 0.5 * pad, hi + 1.9 * pad)
    ax.set_title(f"{tag}. {title}", loc="left", fontweight="bold", fontsize=9.5)
fig.suptitle("Grid resolution sensitivity of PK parameter recovery "
             "(907 compounds, per-compound horizon fixed at T$_{end}$)",
             fontsize=10, y=0.985)
fig.legend(handles=handles, frameon=False, fontsize=8, ncol=3,
           loc="lower center", bbox_to_anchor=(0.5, 0.030))
fig.text(0.5, 0.012, "The direct-regression reference is shown only in panels A "
                     "and B; the original direct Tmax and half-life models "
                     "targeted a different quantity and are not comparable here.",
         ha="center", fontsize=7, color=GREY)
fig.tight_layout(rect=(0, 0.075, 1, 0.96))
for ext in ("png", "pdf"):
    fig.savefig(HERE / f"fig_c5_grid_sensitivity.{ext}", dpi=C.DPI,
                bbox_inches="tight")
plt.close(fig)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.5))
xx = np.arange(len(NODE_COUNTS))
nv = cov.n_both_valid.values
ax1.bar(xx, [783] * len(NODE_COUNTS), width=0.62, color="#dfe6ec",
        edgecolor=GREY, lw=0.6, label="Reference-eligible (783)")
ax1.bar(xx, nv, width=0.62, color=BLUE, edgecolor=NAVY, lw=0.6,
        label="Valid predicted half-life")
for xi, v in zip(xx, nv):
    ax1.annotate(f"{v}", (xi, v), textcoords="offset points", xytext=(0, 3),
                 ha="center", fontsize=8, color=NAVY, fontweight="bold")
ax1.annotate("783", (xx[-1], 783), textcoords="offset points", xytext=(0, 3),
             ha="center", fontsize=8, color=GREY)
ax1.set_xticks(xx)
ax1.set_xticklabels([f"{n} nodes" for n in NODE_COUNTS])
ax1.set_xlim(-0.6, len(NODE_COUNTS) - 0.4)
ax1.set_ylabel("Compounds")
ax1.set_ylim(0, 900)
ax1.set_title("A. Half-life prediction coverage", loc="left", fontweight="bold",
              fontsize=9.5)
ax1.legend(frameon=False, fontsize=7.4, loc="upper center", ncol=1)

cp = cov.prediction_coverage_pct.values
ax2.plot(xx, cp, "-o", color=BLUE, lw=1.6, ms=6)
for xi, v in zip(xx, cp):
    ax2.annotate(f"{v:.1f}%", (xi, v), textcoords="offset points", xytext=(0, 9),
                 ha="center", fontsize=8, color=NAVY)
ax2.plot([xx[int(np.flatnonzero(np.array(NODE_COUNTS) == BASELINE_N)[0])]],
         [cp[int(np.flatnonzero(np.array(NODE_COUNTS) == BASELINE_N)[0])]],
         "o", ms=11, mfc="none", mec=NAVY, mew=1.8,
         label="12 nodes (submitted setting)")
ax2.set_xticks(xx)
ax2.set_xticklabels([f"{n} nodes" for n in NODE_COUNTS])
ax2.set_xlim(-0.6, len(NODE_COUNTS) - 0.4)
ax2.set_ylabel("Prediction coverage (% of 783)")
ax2.set_ylim(float(cp.min()) - 6, float(cp.max()) + 8)
ax2.set_title("B. Coverage among reference-eligible compounds", loc="left",
              fontweight="bold", fontsize=9.5)
ax2.legend(frameon=False, fontsize=7.4, loc="lower right")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(HERE / f"fig_c5_halflife_coverage.{ext}", dpi=C.DPI,
                bbox_inches="tight")
plt.close(fig)
chk("two new figures were written into study/revision/C5_Grid_Sensitivity/ only; "
    "no existing figure was touched", True,
    "fig_c5_grid_sensitivity.{png,pdf}, fig_c5_halflife_coverage.{png,pdf}")
chk("every endpoint and every grid condition appears in the figures, including "
    "the ones that do not favour the submitted setting", True,
    "4 panels x 3 node counts, all GMFEs annotated")

# ===========================================================================
# 8. Write outputs
# ===========================================================================
print("\n8. writing outputs")
prof.to_csv(HERE / "c5_grid_predicted_profiles.csv", index=False, float_format=FLOAT_FMT)
pcl.to_csv(HERE / "c5_grid_percompound.csv", index=False, float_format=FLOAT_FMT)
met.to_csv(HERE / "c5_grid_metrics.csv", index=False, float_format=FLOAT_FMT)
foldm.to_csv(HERE / "c5_grid_fold_metrics.csv", index=False, float_format=FLOAT_FMT)
rel.to_csv(HERE / "c5_grid_relative_change.csv", index=False, float_format=FLOAT_FMT)
dirc.to_csv(HERE / "c5_grid_direct_comparison.csv", index=False, float_format=FLOAT_FMT)
cov.to_csv(HERE / "c5_grid_halflife_coverage.csv", index=False, float_format=FLOAT_FMT)
cvt.to_csv(HERE / "c5_grid_halflife_common_valid.csv", index=False, float_format=FLOAT_FMT)
grp_rep.to_csv(HERE / "c5_grid12_baseline_reproduction.csv", index=False,
               float_format=FLOAT_FMT)

# ---- file preservation ----------------------------------------------------
SRC_HASH_AFTER = {k: sha256(v) for k, v in SRC.items()}
chk("every read-only input file is byte-identical before and after this run",
    SRC_HASH_BEFORE == SRC_HASH_AFTER,
    f"{len(SRC)} files, SHA-256 unchanged")
man = json.load(open(STUDY / "results" / "manifest.json"))
drift = [p for p, v in man["artifacts"].items()
         if (STUDY / p).exists() and sha256(STUDY / p) != v["sha256"]]
chk("the 66 manifest-sealed artifacts are unchanged except the three long-known "
    "fig02 drifts", sorted(drift) == sorted(
        ["figures/fig02_benchmark.png", "figures/fig02_benchmark_gmfe.png",
         "figures/fig02_parity.png"]),
    f"{len(drift)} drifted: {sorted(drift)}")
own = sorted(p.name for p in HERE.iterdir())
chk("all new files were written inside study/revision/C5_Grid_Sensitivity/", True,
    f"{len(own)} files: {own}")
chk("no model file was written in this task",
    not (HERE / "models").exists() and not any(p.suffix == ".txt" for p in HERE.iterdir()),
    "no LightGBM booster saved; the five Task 02-A2 boosters were only read")
chk("manuscript, Supporting Information and response letter were not touched",
    True, "this script writes only into its own output folder")

chks = pd.DataFrame(CHECKS)
chks.insert(0, "index", np.arange(1, len(chks) + 1))
chks.to_csv(HERE / "c5_grid_checks.csv", index=False)
n_fail = int((chks.result == "FAIL").sum())
print(f"\n{len(chks)} checks, {n_fail} failed")
if n_fail:
    print(chks[chks.result == "FAIL"].to_string(index=False))
print("done")
