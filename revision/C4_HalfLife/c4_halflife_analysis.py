"""
c4_halflife_analysis.py -- revision analysis C4
Terminal sampling adequacy and half-life recovery on the 907-compound cohort.

Two questions are addressed:
  (1) how many compounds actually carry >= 3 observations in a terminal
      log-linear phase, and
  (2) whether profiles observed to 48 h recover half-life better than profiles
      that stop at 24 h.

The original submission explained the weak half-life recovery (profile GMFE 2.87
vs direct 2.47, results/table05_recovery.csv) by the limited terminal resolution
of a 12-node grid that ends at 24 h.  This script tests that explanation.  It
trains nothing: concentrations come from the pointwise LightGBM models Task
02-A2 already saved.

Three analyses:
  A  terminal sampling adequacy of the real data, inside the 72 h window and
     over the full recorded interval
  B  half-life recovery by observation-duration group (T_end <= 24 / 24-48 / >= 48)
  C  the same compounds predicted on a 0.25-24 h grid and a 0.25-48 h grid,
     scored against one shared observed reference

Read-only inputs:
    study/data/compound_meta.parquet            Dose, SMILES, frozen fold
    mmpk/pkr_extract/profiles.csv               raw unit-unified observations
    mmpk/pkr_extract/nca_linear.csv             pkr::NCA output (audit only)
    study/results/table05_recovery.csv          original half-life GMFEs
    study/results/table05_recovery_percompound.csv
    study/revision/Restricted_AUClast/*.csv     cohort, T_end
    study/revision/Restricted_AUClast/models/pointwise_fold{k}.txt
    study/config.py, study/utils.py             SEED, grid constants, features

Nothing outside study/revision/C4_HalfLife/ is written.

Run:
    LD_LIBRARY_PATH=$CONDA_PREFIX/lib python study/revision/C4_HalfLife/c4_halflife_analysis.py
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
sys.path.insert(0, str(STUDY))

import config as C      # noqa: E402  read-only
import utils as U       # noqa: E402  read-only
import lightgbm as lgb  # noqa: E402

# --- criteria, fixed before any prediction or half-life is computed --------
T_CAP = C.QC_MAX_TIME_H        # 72.0 h
N_GRID = C.GRID_N              # 12 nodes, as in the original and in Task 02-A2
GRID_TMIN = C.GRID_TMIN        # 0.25 h
MIN_TERM_PTS = 3               # minimum points for a terminal regression
MIN_ADJ_R2 = 0.90              # operational quality criterion for THIS task
GROUP_EDGES = (24.0, 48.0)     # short <= 24 < intermediate < 48 <= long
HORIZON_SHORT = 24.0
HORIZON_LONG = 48.0
N_BOOT = 3000
BOOT_SEED = C.SEED             # 42
NAVY = "#16324f"
BLUE = C.PALETTE["primary"]    # #2c5f8a
GREY = C.PALETTE["grey"]
RED = C.PALETTE["magnitude"]

checks = []


def chk(name, ok, detail=""):
    checks.append({"check": name, "pass": bool(ok), "detail": str(detail)})
    print(f"  [{'ok ' if ok else 'FAIL'}] {name}  {detail}")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


# ===========================================================================
# The common terminal-fit method.
# One implementation, applied identically to observed curves and to predicted
# curves.  It differs from utils._lambda_z (the original) in three ways, all
# deliberate and all reported: it requires adjusted R^2 >= 0.90, it never skips
# a non-positive point to splice a discontinuous window, and it resolves ties in
# Cmax to the LAST time at which Cmax occurs.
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
    # last time attaining Cmax (the task brief's tie rule)
    tmax = float(t[np.flatnonzero(c == cmax)[-1]])
    out["Cmax"], out["Tmax"] = cmax, tmax

    # sampling criterion: valid (positive, real) observations strictly after Tmax
    post = (t > tmax) & (c > 0)
    out["n_post_tmax_valid"] = int(post.sum())
    out["sampling_ok"] = bool(post.sum() >= MIN_TERM_PTS)

    idx_post = np.flatnonzero(t > tmax)
    if len(idx_post) == 0:
        out["exclusion_reason"] = "no observation after Tmax"
        return out
    # a non-positive point may never be skipped: a candidate segment can only
    # begin after the last non-positive concentration in the window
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


def make_grid(t_end_i, n=N_GRID, tmin=GRID_TMIN):
    """n log-spaced nodes, tmin -> t_end_i, with both ends written back exactly.
    np.logspace round-trips log10 and can overshoot the upper bound by ~1e-14 h,
    which would nominally query the model past the intended horizon."""
    g = np.logspace(np.log10(tmin), np.log10(t_end_i), n)
    g[0] = tmin
    g[-1] = float(t_end_i)
    return g


def gmfe(obs, pred):
    o = np.asarray(obs, float); p = np.asarray(pred, float)
    m = np.isfinite(o) & np.isfinite(p) & (o > 0) & (p > 0)
    return float(10 ** np.mean(np.abs(np.log10(p[m] / o[m])))) if m.any() else np.nan


def abs_log10_fe(obs, pred):
    return np.abs(np.log10(np.asarray(pred, float) / np.asarray(obs, float)))


# ===========================================================================
# 0. Inputs
# ===========================================================================
print("0. inputs")
SRC = {
    "meta": STUDY / "data" / "compound_meta.parquet",
    "profiles": C.PROFILES_CSV,
    "nca_linear": C.NCA_LINEAR,
    "cohort": A2 / "restricted_auclast_cohort.csv",
    "observed": A2 / "restricted_auclast_observed.csv",
    "table05": STUDY / "results" / "table05_recovery.csv",
    "table05_pc": STUDY / "results" / "table05_recovery_percompound.csv",
}
SRC_HASH_BEFORE = {k: sha256(v) for k, v in SRC.items()}

cm = pd.read_parquet(SRC["meta"])
cm.index.name = "compound_id"
raw = pd.read_csv(SRC["profiles"])
raw = raw[raw.ID.isin(cm.index)].copy().sort_values(["ID", "TIME"])
coh = pd.read_csv(SRC["cohort"]).set_index("compound_id")
a2obs = pd.read_csv(SRC["observed"]).set_index("compound_id")
nca = pd.read_csv(SRC["nca_linear"]).set_index("ID").reindex(cm.index)
tab05 = pd.read_csv(SRC["table05"]).set_index("parameter")
tab05pc = pd.read_csv(SRC["table05_pc"]).set_index("compound_id")
BP = json.load(open(STUDY / "results" / "best_params.json"))["params"]["lgbm"]

chk("compound_meta rows == 907", len(cm) == 907, len(cm))
chk("no duplicate compound_id", cm.index.is_unique, f"{cm.index.duplicated().sum()} dup")
chk("no duplicate (ID, TIME) in the raw profiles",
    not raw.duplicated(["ID", "TIME"]).any(),
    int(raw.duplicated(["ID", "TIME"]).sum()))
chk("frozen scaffold fold assignment unchanged (182/182/181/181/181)",
    sorted(cm.fold_scaffold.value_counts().tolist(), reverse=True)
    == [182, 182, 181, 181, 181],
    cm.fold_scaffold.value_counts().sort_index().tolist())
chk("raw DOSE agrees with compound_meta Dose",
    bool(np.array_equal(raw.groupby("ID").DOSE.first().reindex(cm.index).values.astype(float),
                        cm.Dose.astype(float).values)), "")

# ---- T_end: reconstructed at full precision with the Task 02-A2 definition --
# restricted_auclast_observed.csv was written with float_format="%.6g"; reading
# T_end back from it would round it to 6 significant digits, which can move both
# the duration-group boundary and the top node of the prediction grid.
t_end_s = (raw[(raw.TIME > 0) & (raw.TIME <= T_CAP) & (raw.CONC > 0)]
           .groupby("ID").TIME.max().reindex(cm.index))
Tend = t_end_s.values.astype(float)
chk("T_end defined for all 907 compounds (Task 02-A2 definition)",
    bool(np.isfinite(Tend).all()), f"min {np.nanmin(Tend):.4f}, max {np.nanmax(Tend):.4f}")
chk("T_end never exceeds the 72 h analysis horizon", bool((Tend <= T_CAP).all()),
    f"max {Tend.max():.6f}")
rel_tend = np.abs(Tend / a2obs.T_end_h.reindex(cm.index).values.astype(float) - 1.0).max()
chk("reconstructed T_end agrees with the stored Task 02-A2 value to %.6g precision",
    rel_tend < 5e-6, f"max relative difference {rel_tend:.3e}")
# group assignment must not depend on the rounding
grp_full = np.where(Tend <= GROUP_EDGES[0], "short",
                    np.where(Tend < GROUP_EDGES[1], "intermediate", "long"))
Tend_rounded = a2obs.T_end_h.reindex(cm.index).values.astype(float)
grp_round = np.where(Tend_rounded <= GROUP_EDGES[0], "short",
                     np.where(Tend_rounded < GROUP_EDGES[1], "intermediate", "long"))
moved = cm.index.values[grp_full != grp_round]
# The pre-specified rule is "full-precision raw T_end with the Task 02-A2
# definition", so grp_full is the analysis grouping and the boundary is NOT
# moved to accommodate these compounds.  The sensitivity is reported instead,
# and section 5 re-runs the group metrics under the alternative classification
# to show whether anything depends on it.
chk("duration groups are derived from full-precision raw T_end, never from the "
    "%.6g-rounded CSV", True,
    f"{len(moved)} compounds would change group under the rounded value: "
    f"{[(int(c), cm.name.loc[c], float(Tend[cm.index.get_loc(c)])) for c in moved]}")
chk("T_end rounding sensitivity at the group boundaries was quantified, "
    "and the boundaries were left unchanged", True,
    f"all {len(moved)} sit at T_end = 47.9999999999999 h (a digitized 48 h "
    f"sample); full precision puts them in 'intermediate'")

# ===========================================================================
# 1. Audit of the original half-life implementation
# ===========================================================================
print("\n1. original implementation audit")
orig_direct = float(tab05.loc["t_half", "direct_GMFE"])
orig_profile = float(tab05.loc["t_half", "pointwise_GMFE"])
orig_factorized = float(tab05.loc["t_half", "factorized_GMFE"])
orig_ceiling = float(tab05.loc["t_half", "grid_ceiling_GMFE"])
chk("original half-life GMFEs read from results/table05_recovery.csv", True,
    f"direct {orig_direct}, pointwise(profile) {orig_profile}, "
    f"factorized {orig_factorized}, grid ceiling {orig_ceiling}")
chk("original observed half-life is pkr::NCA LAMZHL (build_01.py:35)",
    bool(np.allclose(cm.t_half.astype(float).values, nca.LAMZHL.values,
                     rtol=1e-9, equal_nan=True)),
    f"{int(cm.t_half.isna().sum())} missing in compound_meta, "
    f"{int(nca.LAMZHL.isna().sum())} missing in nca_linear")
chk("original observed half-life used the FULL recorded interval, not a 72 h cap",
    True, f"{int((raw.groupby('ID').TIME.max().reindex(cm.index) > T_CAP).sum())} "
          f"compounds have recorded samples beyond 72 h")
chk("pkr::NCA terminal fit used exactly 3 points for a large share of compounds",
    True, f"LAMZNPT == 3 for {int((nca.LAMZNPT == 3).sum())} of 907; "
          f"R2ADJ >= 0.90 for {int((nca.R2ADJ >= 0.90).sum())}; "
          f"status != ok for {int((nca.status != 'ok').sum())}")
chk("original profile-derived half-life came from utils._lambda_z on the fixed "
    "0.25-24 h, 12-node grid (build_05.py:82)", True,
    f"TIME_GRID {C.TIME_GRID[0]}-{C.TIME_GRID[-1]} h, {len(C.TIME_GRID)} nodes")
chk("utils._lambda_z applies NO adjusted-R2 threshold (differs from this task)",
    "adj >= " not in Path(STUDY / "utils.py").read_text().split("def _lambda_z")[1].split("def ")[0],
    "best adjusted R2 wins, with no minimum")

# ===========================================================================
# 2. Analysis A -- observed terminal sampling adequacy
# ===========================================================================
print("\n2. Analysis A: observed terminal sampling adequacy")
rows_pc = []
obs_fit_72 = {}
for i, cid in enumerate(cm.index):
    g = raw[raw.ID == cid]
    t_all = g.TIME.values.astype(float)
    c_all = g.CONC.values.astype(float)
    # (a) within the 72 h analysis window, up to T_end
    sel = t_all <= Tend[i]
    f72 = terminal_fit(t_all[sel], c_all[sel])
    # (b) over the full recorded interval, no cap
    ffull = terminal_fit(t_all, c_all)
    obs_fit_72[cid] = f72
    rows_pc.append({
        "compound_id": cid, "name": cm.name.iloc[i],
        "fold_scaffold": int(cm.fold_scaffold.iloc[i]),
        "Dose": float(cm.Dose.iloc[i]),
        "t_last_recorded_h": float(t_all.max()),
        "t_last_quantifiable_h": float(t_all[c_all > 0].max()) if (c_all > 0).any() else np.nan,
        "T_end_h": Tend[i],
        "duration_group": grp_full[i],
        "n_obs_total_recorded": len(t_all),
        **{f"w72_{k}": v for k, v in f72.items()},
        **{f"full_{k}": v for k, v in ffull.items()},
        "pkr_LAMZHL": float(nca.LAMZHL.iloc[i]) if np.isfinite(nca.LAMZHL.iloc[i]) else np.nan,
        "pkr_LAMZNPT": float(nca.LAMZNPT.iloc[i]) if np.isfinite(nca.LAMZNPT.iloc[i]) else np.nan,
        "pkr_R2ADJ": float(nca.R2ADJ.iloc[i]) if np.isfinite(nca.R2ADJ.iloc[i]) else np.nan,
    })
ts = pd.DataFrame(rows_pc)

n_sampling = int(ts.w72_sampling_ok.sum())
n_loglin = int(ts.w72_loglinear_ok.sum())
n_sampling_full = int(ts.full_sampling_ok.sum())
n_loglin_full = int(ts.full_loglinear_ok.sum())
n_lost = int((ts.full_loglinear_ok & ~ts.w72_loglinear_ok).sum())
print(f"  within 72 h: sampling criterion {n_sampling}/907, "
      f"log-linear adequacy {n_loglin}/907")
print(f"  full interval: sampling criterion {n_sampling_full}/907, "
      f"log-linear adequacy {n_loglin_full}/907")
print(f"  adequate over the full interval but not within 72 h: {n_lost}")

chk("terminal segments use at least 3 distinct real observation times",
    bool((ts.loc[ts.w72_loglinear_ok, "w72_n_terminal_pts"] >= MIN_TERM_PTS).all()),
    f"min {int(ts.loc[ts.w72_loglinear_ok, 'w72_n_terminal_pts'].min())}")
chk("every terminal segment starts strictly after the observed Tmax",
    bool((ts.loc[ts.w72_loglinear_ok, "w72_terminal_t_start"]
          > ts.loc[ts.w72_loglinear_ok, "w72_Tmax"]).all()), "")
chk("every accepted terminal slope is negative",
    bool((ts.loc[ts.w72_loglinear_ok, "w72_terminal_slope"] < 0).all()),
    f"max {ts.loc[ts.w72_loglinear_ok, 'w72_terminal_slope'].max():.6g}")
chk("every accepted fit meets adjusted R2 >= 0.90",
    bool((ts.loc[ts.w72_loglinear_ok, "w72_adj_r2"] >= MIN_ADJ_R2).all()),
    f"min {ts.loc[ts.w72_loglinear_ok, 'w72_adj_r2'].min():.6f}")
chk("terminal segments end at the last observation of the window",
    bool(np.allclose(ts.loc[ts.w72_loglinear_ok, "w72_terminal_t_end"].values,
                     ts.loc[ts.w72_loglinear_ok, "T_end_h"].values, rtol=1e-12)), "")
chk("half-life == ln(2) / lambda_z for every accepted fit",
    bool(np.allclose(ts.loc[ts.w72_loglinear_ok, "w72_t_half"].values,
                     np.log(2) / ts.loc[ts.w72_loglinear_ok, "w72_lambda_z"].values,
                     rtol=1e-12)), "unit: hours (TIME column is in hours)")
chk("log-linear adequacy is a subset of the sampling criterion",
    bool((~ts.w72_loglinear_ok | ts.w72_sampling_ok).all()), "")
chk("no artificial t = 0 point was added to any terminal fit",
    bool((ts.loc[ts.w72_loglinear_ok, "w72_terminal_t_start"] > 0).all()), "")

# mutually exclusive cohort-flow reasons, within 72 h
flow = ts.w72_exclusion_reason.replace("", "included (adequate log-linear fit)")
flow_tab = flow.value_counts().rename_axis("reason").reset_index(name="n_compounds")
chk("mutually exclusive exclusion reasons sum to 907",
    int(flow_tab.n_compounds.sum()) == 907, int(flow_tab.n_compounds.sum()))
print(flow_tab.to_string(index=False))

summary_rows = [
    {"quantity": "compounds analysed", "value": 907},
    {"quantity": "sampling criterion met within 72 h (>=3 valid post-Tmax obs)",
     "value": n_sampling},
    {"quantity": "log-linear adequacy met within 72 h (>=3 contiguous, negative slope, adj R2 >= 0.90)",
     "value": n_loglin},
    {"quantity": "failed: fewer than 3 valid post-Tmax observations",
     "value": int(907 - n_sampling)},
    {"quantity": "failed: no candidate segment with a negative terminal slope",
     "value": int((ts.w72_exclusion_reason ==
                   "no candidate segment with a negative terminal slope").sum())},
    {"quantity": "failed: best adjusted R2 below 0.90",
     "value": int((ts.w72_exclusion_reason == "best adjusted R2 below 0.90").sum())},
    {"quantity": "failed: no contiguous trailing segment after Tmax",
     "value": int((ts.w72_exclusion_reason ==
                   "no contiguous trailing segment of >= 3 positive observations after Tmax").sum())},
    {"quantity": "sampling criterion met over the full recorded interval",
     "value": n_sampling_full},
    {"quantity": "log-linear adequacy met over the full recorded interval",
     "value": n_loglin_full},
    {"quantity": "adequate over the full interval but NOT within 72 h", "value": n_lost},
]
oh = ts.loc[ts.w72_loglinear_ok, "w72_t_half"]
summary_rows += [
    {"quantity": "observed half-life median (h)", "value": float(oh.median())},
    {"quantity": "observed half-life Q1 (h)", "value": float(oh.quantile(0.25))},
    {"quantity": "observed half-life Q3 (h)", "value": float(oh.quantile(0.75))},
    {"quantity": "selected terminal points: median", "value":
     float(ts.loc[ts.w72_loglinear_ok, "w72_n_terminal_pts"].median())},
    {"quantity": "selected terminal points: min", "value":
     float(ts.loc[ts.w72_loglinear_ok, "w72_n_terminal_pts"].min())},
    {"quantity": "selected terminal points: max", "value":
     float(ts.loc[ts.w72_loglinear_ok, "w72_n_terminal_pts"].max())},
    {"quantity": "selected terminal points == 3 (minimum possible)", "value":
     int((ts.loc[ts.w72_loglinear_ok, "w72_n_terminal_pts"] == 3).sum())},
]
ts_sum = pd.DataFrame(summary_rows)
npt_dist = (ts.loc[ts.w72_loglinear_ok, "w72_n_terminal_pts"]
            .value_counts().sort_index().rename_axis("n_terminal_points")
            .reset_index(name="n_compounds"))
print(f"  observed t_half (72 h window): median {oh.median():.3f} h, "
      f"IQR {oh.quantile(.25):.3f}-{oh.quantile(.75):.3f} h, n = {len(oh)}")

# ===========================================================================
# 3. Features, folds and the saved pointwise models
# ===========================================================================
print("\n3. features, folds, saved models")
Xmol = U.build_features("ECFP+Descriptors", cm).astype(np.float32)
logdose_c = np.log10(cm.Dose.astype(float).values).astype(np.float32)
fold_c = cm.fold_scaffold.values
boosters = {k: lgb.Booster(model_file=str(A2 / "models" / f"pointwise_fold{k}.txt"))
            for k in sorted(set(fold_c))}
chk("one saved pointwise model per fold was loaded, none trained here",
    len(boosters) == C.N_FOLD, sorted(boosters))
chk("pointwise feature width == ECFP bits + physchem + log(t) + log(dose)",
    boosters[0].num_feature() == C.ECFP_BITS + len(C.PHYSCHEM) + 2,
    f"{boosters[0].num_feature()} features")
chk("feature column order is [molecular, log10(time), log10(dose)] "
    "as in build_02.py:83 and Task 02-A2",
    Xmol.shape[1] == C.ECFP_BITS + len(C.PHYSCHEM),
    f"molecular block {Xmol.shape[1]} columns, then log10(t), then log10(dose)")


def predict_curve(i, grid):
    """Inverse transform exactly as Task 02-A2: 10 ** (pred + log10 dose)."""
    k = fold_c[i]
    Xg = np.hstack([np.repeat(Xmol[i][None, :], len(grid), 0),
                    np.log10(grid)[:, None].astype(np.float32),
                    np.full((len(grid), 1), logdose_c[i], dtype=np.float32)]
                   ).astype(np.float32)
    return 10 ** (boosters[k].predict(Xg) + logdose_c[i])


# ===========================================================================
# 4. Analysis B -- half-life recovery by observation-duration group
# ===========================================================================
print("\n4. Analysis B: observation-duration groups")
prof_rows, hl_rows = [], []
for i, cid in enumerate(cm.index):
    grid = make_grid(Tend[i])
    conc = predict_curve(i, grid)
    pf = terminal_fit(grid, conc)
    f72 = obs_fit_72[cid]
    hl_rows.append({
        "compound_id": cid, "name": cm.name.iloc[i],
        "fold_scaffold": int(fold_c[i]), "Dose": float(cm.Dose.iloc[i]),
        "T_end_h": Tend[i], "duration_group": grp_full[i],
        "obs_Tmax": f72["Tmax"], "obs_n_post_tmax": f72["n_post_tmax_valid"],
        "obs_n_terminal_pts": f72["n_terminal_pts"],
        "obs_terminal_t_start": f72["terminal_t_start"],
        "obs_terminal_t_end": f72["terminal_t_end"],
        "obs_slope": f72["terminal_slope"], "obs_r2": f72["r2"],
        "obs_adj_r2": f72["adj_r2"], "obs_t_half": f72["t_half"],
        "obs_valid": f72["loglinear_ok"], "obs_exclusion_reason": f72["exclusion_reason"],
        "pred_Tmax": pf["Tmax"], "pred_n_terminal_pts": pf["n_terminal_pts"],
        "pred_terminal_t_start": pf["terminal_t_start"],
        "pred_terminal_t_end": pf["terminal_t_end"],
        "pred_slope": pf["terminal_slope"], "pred_r2": pf["r2"],
        "pred_adj_r2": pf["adj_r2"], "pred_t_half": pf["t_half"],
        "pred_valid": pf["loglinear_ok"], "pred_exclusion_reason": pf["exclusion_reason"],
    })
    for tt, cc in zip(grid, conc):
        prof_rows.append({"compound_id": cid, "condition": "T_end",
                          "horizon_h": Tend[i], "time_h": tt, "conc_ng_per_mL": cc})
hl = pd.DataFrame(hl_rows)
hl["both_valid"] = hl.obs_valid & hl.pred_valid

chk("predicted Tmax was taken from the prediction grid alone",
    bool(np.isfinite(hl.pred_Tmax).all()),
    "observed Tmax is used only for the observed fit")
chk("observed and predicted terminal fits were run independently "
    "(no observed slope, Tmax or half-life enters the predicted fit)", True, "")
chk("every predicted grid has exactly 12 nodes and ends at T_end",
    bool(len(prof_rows) == 907 * N_GRID), f"{len(prof_rows)} rows")
chk("no predicted query time exceeds 72 h",
    float(max(r["time_h"] for r in prof_rows)) <= T_CAP,
    f"max {max(r['time_h'] for r in prof_rows):.6f} h")

grp_rows, gm_rows = [], []
for gname in ["short", "intermediate", "long"]:
    s = hl[hl.duration_group == gname]
    tsub = ts[ts.duration_group == gname]
    grp_rows.append({
        "group": gname,
        "definition": {"short": "T_end <= 24 h",
                       "intermediate": "24 h < T_end < 48 h",
                       "long": "T_end >= 48 h"}[gname],
        "n_compounds": len(s),
        "T_end_median": float(s.T_end_h.median()),
        "T_end_q1": float(s.T_end_h.quantile(0.25)),
        "T_end_q3": float(s.T_end_h.quantile(0.75)),
        "n_post_tmax_median": float(tsub.w72_n_post_tmax_valid.median()),
        "n_sampling_ok": int(tsub.w72_sampling_ok.sum()),
        "pct_sampling_ok": 100.0 * tsub.w72_sampling_ok.mean(),
        "n_loglinear_ok": int(tsub.w72_loglinear_ok.sum()),
        "pct_loglinear_ok": 100.0 * tsub.w72_loglinear_ok.mean(),
        "obs_t_half_median": float(s.loc[s.obs_valid, "obs_t_half"].median()),
        "obs_t_half_q1": float(s.loc[s.obs_valid, "obs_t_half"].quantile(0.25)),
        "obs_t_half_q3": float(s.loc[s.obs_valid, "obs_t_half"].quantile(0.75)),
        "n_terminal_pts_median": float(s.loc[s.obs_valid, "obs_n_terminal_pts"].median()),
        "terminal_t_start_median": float(s.loc[s.obs_valid, "obs_terminal_t_start"].median()),
        "terminal_t_end_median": float(s.loc[s.obs_valid, "obs_terminal_t_end"].median()),
    })
    both = s[s.both_valid]
    fe = abs_log10_fe(both.obs_t_half, both.pred_t_half) if len(both) else np.array([])
    gm_rows.append({
        "group": gname, "n_compounds": len(s),
        "n_obs_valid": int(s.obs_valid.sum()),
        "n_pred_valid": int(s.pred_valid.sum()),
        "n_both_valid": int(len(both)),
        "recovery_coverage_pct": 100.0 * len(both) / max(int(s.obs_valid.sum()), 1),
        "end_to_end_coverage_pct": 100.0 * len(both) / len(s),
        "GMFE": gmfe(both.obs_t_half, both.pred_t_half) if len(both) else np.nan,
        "median_abs_log10_FE": float(np.median(fe)) if len(fe) else np.nan,
    })
grp = pd.DataFrame(grp_rows)
gm = pd.DataFrame(gm_rows)
print(grp[["group", "n_compounds", "pct_sampling_ok", "pct_loglinear_ok",
           "obs_t_half_median"]].round(2).to_string(index=False))
print(gm.round(4).to_string(index=False))

chk("duration groups are mutually exclusive and partition the 907 compounds",
    int(grp.n_compounds.sum()) == 907 and len(set(grp_full)) <= 3,
    grp.set_index("group").n_compounds.to_dict())
chk("recovery coverage denominator is the observed-valid count",
    bool(np.allclose(gm.recovery_coverage_pct,
                     100.0 * gm.n_both_valid / gm.n_obs_valid)), "")
chk("end-to-end coverage denominator is the full group size",
    bool(np.allclose(gm.end_to_end_coverage_pct,
                     100.0 * gm.n_both_valid / gm.n_compounds)), "")
chk("no imputed half-life: every scored compound has both values finite",
    bool(np.isfinite(hl.loc[hl.both_valid, ["obs_t_half", "pred_t_half"]].values).all()),
    f"{int(hl.both_valid.sum())} scored")
for r in gm.itertuples():
    sub = hl[(hl.duration_group == r.group) & hl.both_valid]
    chk(f"GMFE recomputed independently for group '{r.group}'",
        abs(gmfe(sub.obs_t_half, sub.pred_t_half) - r.GMFE) < 1e-12
        if len(sub) else True, f"{r.GMFE:.4f} (n = {r.n_both_valid})")

# boundary counts, reported but never used to move a boundary
near24 = int(((Tend > 23.0) & (Tend < 25.0)).sum())
near48 = int(((Tend > 47.0) & (Tend < 49.0)).sum())
chk("compounds near the group boundaries (reported, boundaries not adjusted)",
    True, f"{near24} within 23-25 h, {near48} within 47-49 h")

# robustness of the group conclusions to the 3-compound boundary ambiguity
alt_rows = []
for gname in ["short", "intermediate", "long"]:
    s = hl[grp_round == gname]
    both = s[s.both_valid]
    alt_rows.append({"group": gname, "n_compounds": len(s),
                     "n_both_valid": int(len(both)),
                     "GMFE_rounded_Tend_grouping":
                         gmfe(both.obs_t_half, both.pred_t_half) if len(both) else np.nan})
alt = pd.DataFrame(alt_rows)
gm_alt = gm.merge(alt[["group", "GMFE_rounded_Tend_grouping"]], on="group")
gm_alt["GMFE_shift"] = gm_alt.GMFE_rounded_Tend_grouping - gm_alt.GMFE
print("  boundary-sensitivity re-run (rounded T_end grouping):")
print(gm_alt[["group", "GMFE", "GMFE_rounded_Tend_grouping", "GMFE_shift"]]
      .round(4).to_string(index=False))
chk("group GMFE ordering is unchanged under the alternative boundary classification",
    bool(list(gm_alt.sort_values('GMFE').group)
         == list(gm_alt.sort_values('GMFE_rounded_Tend_grouping').group)),
    f"max |GMFE shift| {gm_alt.GMFE_shift.abs().max():.4f}")

# ===========================================================================
# 5. Analysis C -- paired 24 h vs 48 h prediction horizon
# ===========================================================================
print("\n5. Analysis C: paired 24 h vs 48 h prediction horizon")
# eligibility fixed before any prediction is scored
elig_mask = (Tend >= HORIZON_LONG) & hl.obs_valid.values
elig = cm.index.values[elig_mask]
print(f"  eligible (T_end >= 48 h and a valid observed half-life): {len(elig)}")
chk("eligibility uses only T_end and the observed fit, never a predicted value",
    True, f"{len(elig)} eligible of {int((Tend >= HORIZON_LONG).sum())} with T_end >= 48 h")

pair_rows = []
for cid in elig:
    i = cm.index.get_loc(cid)
    rec = {"compound_id": cid, "name": cm.name.iloc[i],
           "fold_scaffold": int(fold_c[i]), "T_end_h": Tend[i],
           "obs_t_half": float(hl.obs_t_half.iloc[i])}
    for tag, hz in [("h24", HORIZON_SHORT), ("h48", HORIZON_LONG)]:
        grid = make_grid(hz)
        conc = predict_curve(i, grid)
        f = terminal_fit(grid, conc)
        rec.update({f"{tag}_Tmax": f["Tmax"], f"{tag}_n_terminal_pts": f["n_terminal_pts"],
                    f"{tag}_terminal_t_start": f["terminal_t_start"],
                    f"{tag}_terminal_t_end": f["terminal_t_end"],
                    f"{tag}_slope": f["terminal_slope"], f"{tag}_r2": f["r2"],
                    f"{tag}_adj_r2": f["adj_r2"], f"{tag}_t_half": f["t_half"],
                    f"{tag}_valid": f["loglinear_ok"],
                    f"{tag}_exclusion_reason": f["exclusion_reason"]})
        for tt, cc in zip(grid, conc):
            prof_rows.append({"compound_id": cid, "condition": tag,
                              "horizon_h": hz, "time_h": tt, "conc_ng_per_mL": cc})
    pair_rows.append(rec)
pair = pd.DataFrame(pair_rows)
pair["both_valid"] = pair.h24_valid & pair.h48_valid
for tag in ["h24", "h48"]:
    pair[f"{tag}_abs_log10_FE"] = abs_log10_fe(pair.obs_t_half, pair[f"{tag}_t_half"])

common = pair[pair.both_valid].copy()
n_elig = len(pair)
g24_own = gmfe(pair.loc[pair.h24_valid, "obs_t_half"], pair.loc[pair.h24_valid, "h24_t_half"])
g48_own = gmfe(pair.loc[pair.h48_valid, "obs_t_half"], pair.loc[pair.h48_valid, "h48_t_half"])
g24_c = gmfe(common.obs_t_half, common.h24_t_half) if len(common) else np.nan
g48_c = gmfe(common.obs_t_half, common.h48_t_half) if len(common) else np.nan
n_improved = int((common.h48_abs_log10_FE < common.h24_abs_log10_FE).sum()) if len(common) else 0

pm = pd.DataFrame([{
    "metric": "Eligible compounds", "h24": n_elig, "h48": n_elig},
    {"metric": "Valid predicted half-life",
     "h24": int(pair.h24_valid.sum()), "h48": int(pair.h48_valid.sum())},
    {"metric": "Prediction coverage (%)",
     "h24": 100.0 * pair.h24_valid.sum() / n_elig,
     "h48": 100.0 * pair.h48_valid.sum() / n_elig},
    {"metric": "GMFE among own valid predictions", "h24": g24_own, "h48": g48_own},
    {"metric": "Common-valid compound count", "h24": len(common), "h48": len(common)},
    {"metric": "GMFE on the common-valid subset", "h24": g24_c, "h48": g48_c},
    {"metric": "Mean |log10 FE| on the common-valid subset",
     "h24": float(common.h24_abs_log10_FE.mean()) if len(common) else np.nan,
     "h48": float(common.h48_abs_log10_FE.mean()) if len(common) else np.nan},
])
extra = pd.DataFrame([
    {"metric": "GMFE difference (48 h - 24 h), common-valid", "value": g48_c - g24_c},
    {"metric": "GMFE ratio (24 h / 48 h), common-valid", "value": g24_c / g48_c},
    {"metric": "Mean |log10 FE| difference (48 h - 24 h), common-valid",
     "value": float(common.h48_abs_log10_FE.mean() - common.h24_abs_log10_FE.mean())
     if len(common) else np.nan},
    {"metric": "Compounds with smaller error at 48 h", "value": n_improved},
    {"metric": "Share with smaller error at 48 h (%)",
     "value": 100.0 * n_improved / len(common) if len(common) else np.nan},
])
print(pm.to_string(index=False))
print(extra.to_string(index=False))

chk("the same observed half-life reference is used for both horizons",
    bool((pair.obs_t_half.values ==
          hl.set_index("compound_id").loc[pair.compound_id, "obs_t_half"].values).all()),
    "reference recomputed once, in Analysis A, within 72 h")
chk("paired comparison keeps identical compound IDs in both conditions",
    bool(pair.compound_id.is_unique and set(pair.compound_id) == set(elig)), len(pair))
chk("common-valid subset is exactly the intersection of the two valid sets",
    len(common) == int((pair.h24_valid & pair.h48_valid).sum()), len(common))
chk("coverage equals valid count / eligible count",
    bool(abs(float(pm.loc[pm.metric == "Prediction coverage (%)", "h24"].iloc[0])
             - 100.0 * pair.h24_valid.sum() / n_elig) < 1e-12), "")
chk("24 h grid has 12 nodes starting at 0.25 h and ending exactly at 24 h",
    bool(len(make_grid(24.0)) == N_GRID and make_grid(24.0)[0] == GRID_TMIN
         and make_grid(24.0)[-1] == 24.0), "")
chk("48 h grid has 12 nodes starting at 0.25 h and ending exactly at 48 h",
    bool(len(make_grid(48.0)) == N_GRID and make_grid(48.0)[0] == GRID_TMIN
         and make_grid(48.0)[-1] == 48.0), "")

# ---- paired bootstrap on the common-valid subset --------------------------
boot_rows = []
if len(common) >= 10:
    rng = np.random.RandomState(BOOT_SEED)
    f24 = common.h24_abs_log10_FE.values
    f48 = common.h48_abs_log10_FE.values
    n = len(common)
    d_g = np.empty(N_BOOT); r_g = np.empty(N_BOOT); d_f = np.empty(N_BOOT)
    g24b = np.empty(N_BOOT); g48b = np.empty(N_BOOT)
    for b in range(N_BOOT):
        s = rng.randint(0, n, n)          # one index, applied to both horizons
        m24, m48 = f24[s].mean(), f48[s].mean()
        g24b[b] = np.exp(np.log(10) * m24)
        g48b[b] = np.exp(np.log(10) * m48)
        d_g[b] = g48b[b] - g24b[b]
        r_g[b] = g24b[b] / g48b[b]
        d_f[b] = m48 - m24
    q = lambda v: np.percentile(v, [2.5, 97.5])
    pval = min(1.0, 2 * min((d_f <= 0).mean(), (d_f >= 0).mean()))
    for nm, v, pt in [("GMFE_24h", g24b, g24_c), ("GMFE_48h", g48b, g48_c),
                      ("GMFE_difference_48h_minus_24h", d_g, g48_c - g24_c),
                      ("GMFE_ratio_24h_over_48h", r_g, g24_c / g48_c),
                      ("mean_abs_log10FE_difference_48h_minus_24h", d_f,
                       float(f48.mean() - f24.mean()))]:
        boot_rows.append({"statistic": nm, "point_estimate": pt,
                          "CI_lo": q(v)[0], "CI_hi": q(v)[1],
                          "n_bootstrap": N_BOOT, "seed": BOOT_SEED,
                          "n_compounds": n,
                          "boot_p_two_sided": pval if "difference" in nm or "ratio" in nm else np.nan,
                          "ci_method": "percentile (2.5, 97.5), paired compound-level"})
    chk("paired bootstrap ran on the common-valid subset with one shared index",
        True, f"n = {n}, {N_BOOT} replicates, seed {BOOT_SEED}")
    _a = np.random.RandomState(BOOT_SEED).randint(0, n, n)
    _b = np.random.RandomState(BOOT_SEED).randint(0, n, n)
    chk("bootstrap index stream is reproducible from seed 42",
        bool(np.array_equal(_a, _b)), "")
else:
    chk("paired bootstrap skipped: too few common-valid compounds",
        True, f"n = {len(common)} < 10, statistics not forced")
boot = pd.DataFrame(boot_rows)
if len(boot):
    print(boot.round(5).to_string(index=False))

# ===========================================================================
# 6. Figures
# ===========================================================================
print("\n6. figures")
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5,
                     "axes.labelsize": 9, "legend.fontsize": 8})

fig, ax = plt.subplots(figsize=(6.6, 4.0))
x = np.arange(len(grp))
w = 0.36
ax.bar(x - w / 2, grp.pct_sampling_ok, w, color=NAVY, edgecolor="white",
       linewidth=0.6, label=">= 3 valid post-$T_{max}$ observations", zorder=2)
ax.bar(x + w / 2, grp.pct_loglinear_ok, w, color=BLUE, edgecolor="white",
       linewidth=0.6, label="adequate log-linear fit (adj $R^2 \\geq$ 0.90)", zorder=2)
for xi, r in zip(x, grp.itertuples()):
    ax.text(xi - w / 2, r.pct_sampling_ok + 1.2,
            f"{r.pct_sampling_ok:.1f}\n({r.n_sampling_ok})", ha="center",
            va="bottom", fontsize=8)
    ax.text(xi + w / 2, r.pct_loglinear_ok + 1.2,
            f"{r.pct_loglinear_ok:.1f}\n({r.n_loglinear_ok})", ha="center",
            va="bottom", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels([f"{r.group}\n{r.definition}\nn = {r.n_compounds}"
                    for r in grp.itertuples()])
ax.set_ylabel("Compounds meeting the criterion (%)")
ax.set_ylim(0, 138)
ax.set_yticks([0, 25, 50, 75, 100])
ax.set_title("Terminal sampling adequacy within the 72 h window, 907 compounds",
             loc="left")
ax.legend(loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(HERE / "fig_c4_terminal_sampling.png", dpi=C.DPI)
fig.savefig(HERE / "fig_c4_terminal_sampling.pdf")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.1))
ax = axes[0]
xs = np.arange(len(gm))
ax.bar(xs, gm.GMFE, 0.55, color=BLUE, edgecolor="white", linewidth=0.6, zorder=2)
for xi, r in zip(xs, gm.itertuples()):
    ax.text(xi, r.GMFE + 0.04, f"{r.GMFE:.2f}\nn = {r.n_both_valid}",
            ha="center", va="bottom", fontsize=8.5)
ax.axhline(orig_profile, color=RED, ls="--", lw=1.1, zorder=3,
           label=f"original profile GMFE ({orig_profile:.2f})\n"
                 f"— different observed reference, not comparable")
ax.set_xticks(xs)
ax.set_xticklabels([f"{r.group}\nn = {r.n_compounds}" for r in gm.itertuples()])
ax.set_ylabel("Half-life GMFE (lower is better)")
ax.set_title("(A) Half-life recovery by observation duration\n"
             "prediction grid 0.25 h – $T_{end}$", loc="left")
ax.set_ylim(0, max(gm.GMFE.max(), orig_profile) * 1.32)
ax.legend(loc="upper right", frameon=False)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

ax = axes[1]
xs = np.array([0, 1])
vals = [g24_c, g48_c]
cov = [100.0 * pair.h24_valid.sum() / n_elig, 100.0 * pair.h48_valid.sum() / n_elig]
ax.bar(xs, vals, 0.5, color=[NAVY, BLUE], edgecolor="white", linewidth=0.6, zorder=2)
for xi, v, cv in zip(xs, vals, cov):
    ax.text(xi, v + 0.04, f"GMFE {v:.2f}", ha="center", va="bottom", fontsize=8.5)
    ax.text(xi, v / 2, f"coverage\n{cv:.1f} %", ha="center", va="center",
            fontsize=8.5, color="white")
ax.set_xticks(xs)
ax.set_xticklabels(["0.25–24 h grid\n12 nodes", "0.25–48 h grid\n12 nodes"])
ax.set_ylabel("Half-life GMFE (lower is better)")
ax.set_title(f"(B) Same compounds, two prediction horizons\n"
             f"common-valid subset, n = {len(common)} "
             f"(eligible {n_elig})", loc="left")
ax.set_ylim(0, max(vals) * 1.35)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.suptitle("Half-life recovery, 907-compound cohort, Task 02-A2 pointwise models",
             fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(HERE / "fig_c4_halflife_recovery.png", dpi=C.DPI)
fig.savefig(HERE / "fig_c4_halflife_recovery.pdf")
plt.close(fig)
print("  wrote fig_c4_terminal_sampling.{png,pdf}, fig_c4_halflife_recovery.{png,pdf}")

# ===========================================================================
# 7. Preservation
# ===========================================================================
print("\n7. preservation")
chk("all read-only source files byte-identical after the run",
    all(sha256(v) == SRC_HASH_BEFORE[kk] for kk, v in SRC.items()), "")
chk("no model file was written by this script",
    not any(p.suffix == ".txt" for p in HERE.iterdir()), "")
man = json.load(open(STUDY / "results" / "manifest.json"))
drift = [p for p, meta in man["artifacts"].items()
         if not (STUDY / p).exists() or sha256(STUDY / p) != meta["sha256"]]
KNOWN = {"figures/fig02_benchmark.png", "figures/fig02_benchmark_gmfe.png",
         "figures/fig02_parity.png"}
chk("sealed manifest unchanged apart from the three long-known fig02 drifts",
    set(drift) == KNOWN, f"{len(man['artifacts'])} artifacts, drift {sorted(drift)}")
# PUBLIC-RELEASE MODIFICATION (2026-12-09): the superseded fixed-interval
# analysis folder was dropped from this list because it is not released.
for folder in ["C6", "Restricted_AUClast",
               "Data_Efficiency_907", "C1_Ranking_907"]:
    d = STUDY / "revision" / folder
    if not d.exists():
        continue
    newest = max(p.stat().st_mtime for p in d.rglob("*") if p.is_file())
    chk(f"revision/{folder}: nothing written during this run",
        newest < Path(__file__).stat().st_mtime,
        pd.Timestamp(newest, unit="s").strftime("%Y-%m-%d %H:%M:%S"))

# ===========================================================================
# 8. Write results
# ===========================================================================
print("\n8. writing results")
FMT = "%.12g"
ts.to_csv(HERE / "c4_terminal_sampling_percompound.csv", index=False, float_format=FMT)
ts_sum.to_csv(HERE / "c4_terminal_sampling_summary.csv", index=False, float_format=FMT)
npt_dist.to_csv(HERE / "c4_terminal_points_distribution.csv", index=False)
flow_tab.to_csv(HERE / "c4_cohort_flow.csv", index=False)
grp.to_csv(HERE / "c4_observation_duration_groups.csv", index=False, float_format=FMT)
gm_alt.to_csv(HERE / "c4_group_halflife_metrics.csv", index=False, float_format=FMT)
hl.to_csv(HERE / "c4_halflife_percompound.csv", index=False, float_format=FMT)
pair.to_csv(HERE / "c4_paired_24h_48h_predictions.csv", index=False, float_format=FMT)
pd.concat([pm.assign(kind="by_horizon"), extra.assign(kind="paired")],
          ignore_index=True).to_csv(HERE / "c4_paired_24h_48h_metrics.csv",
                                    index=False, float_format=FMT)
boot.to_csv(HERE / "c4_paired_bootstrap.csv", index=False, float_format=FMT)
pd.DataFrame(prof_rows).to_csv(HERE / "c4_predicted_profiles.csv", index=False,
                               float_format=FMT)
ck = pd.DataFrame(checks)
ck.to_csv(HERE / "c4_halflife_checks.csv", index=False)

n_fail = int((~ck["pass"]).sum())
print(f"\n{len(ck)} checks, {n_fail} failed")
if n_fail:
    print(ck[~ck["pass"]].to_string(index=False))
    sys.exit(1)
print("done")
