"""
data_efficiency_907.py -- Task 02-B
Data-efficiency (learning curve) analysis under the Task 02-A2 Restricted
AUClast endpoint definition, on all 907 compounds.

Endpoint definition, taken unchanged from Task 02-A2 (no NCA recomputation):
    T_end,i              = max { t : 0 < t <= 72 h, C(t) > 0 }
    Restricted AUClast   = AUC(0 -> T_end,i), plain linear trapezoid
    Cmax(0-T_end)        = max C(t) over 0 <= t <= T_end,i
    prediction grid      = 12 log-spaced nodes, 0.25 h -> T_end,i

Experimental design, taken verbatim from the original submission
(study/build/build_09.py:152-170):
    fracs  = [0.1, 0.2, 0.35, 0.6, 1.0]
    seeds  = [0, 1]
    rng    = np.random.RandomState(100 * sd + k)
    n      = max(20, int(round(f * len(trall))))
    sub    = rng.choice(trall, n, replace=False)
    fold-level GMFE averaged over 5 folds x 2 seeds, SD = np.std (ddof = 0)

Reused from the original submission (study/, read-only):
    config.py                    SEED, N_FOLD, GRID_TMIN, GRID_N, QC_MAX_TIME_H,
                                 ECFP/PHYSCHEM settings, PALETTE, DPI
    utils.py                     build_features, gmfe, set_style
    results/best_params.json     LightGBM hyperparameters (no random_state)
    data/compound_meta.parquet   frozen fold_scaffold, Dose, SMILES
    data/profiles_clean.parquet  pointwise training points (BLQ floor applied)
    build_09.py:77-103, 152-170  curve/scalar helpers and the subsampling loop
    results/table09_learningcurve.csv   original Figure 6 values, for comparison

Reused from Task 02-A2 (study/revision/Restricted_AUClast/, read-only):
    restricted_auclast_cohort.csv    the 907-compound cohort and fold column
    restricted_auclast_observed.csv  observed endpoints and T_end
    restricted_auclast_oof.csv       100 % OOF predictions, for verification
    models/*.txt                     the 100 % fold boosters, reused directly

Changed relative to build_09.py (deliberate, carried over from Task 02-A2):
    (1) endpoint   : Restricted AUClast / Cmax(0-T_end) instead of the frozen
                     compound_meta AUClast / Cmax
    (2) integration: plain linear trapezoid with (0, 0) prepended, on both sides,
                     instead of utils.nca_from_curve (linear-up/log-down)
    (3) grid       : 0.25 h -> T_end,i per compound instead of the fixed 0.25-24 h
    (4) Tmax       : not analysed here (the task covers AUC and Cmax only)

NOT changed: direct-regression inputs.  T_end, tlast, sampling duration,
sampling frequency, number of observations and every other observed PK quantity
are absent from both feature matrices.

Nothing outside this folder is written.

Run:
    LD_LIBRARY_PATH=$CONDA_PREFIX/lib python study/revision/Data_Efficiency_907/data_efficiency_907.py
"""
from __future__ import annotations
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
A2 = HERE.parent / "Restricted_AUClast"
sys.path.insert(0, str(STUDY))

import config as C      # noqa: E402  read-only
import utils as U       # noqa: E402  read-only
import lightgbm as lgb  # noqa: E402
import matplotlib       # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# --- experimental design, from build_09.py:152 ----------------------------
FRACS = [0.1, 0.2, 0.35, 0.6, 1.0]
SEEDS = [0, 1]
MIN_N = 20                       # build_09.py:159  max(20, ...)
SD_DDOF = 0                      # build_09.py:169  np.std default
N_GRID = C.GRID_N                # 12
T_CAP = C.QC_MAX_TIME_H          # 72.0
ENDPOINTS = ["AUCrest", "Cmaxrest"]

pd.set_option("display.width", 240)
checks = []


def chk(name, ok, detail=""):
    checks.append({"check": name, "pass": bool(ok), "detail": str(detail)})
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}  {detail}")


# ---------------------------------------------------------------------------
# 0. Inputs -- cohort and endpoints come from Task 02-A2 unchanged
# ---------------------------------------------------------------------------
print("0. inputs")
cm = pd.read_parquet(C.COMPOUND_META)
prof = pd.read_parquet(C.PROFILES_CLEAN)
prof = prof[(prof.CONC > 0) & (prof.TIME > 0) & (prof.TIME <= C.QC_MAX_TIME_H)
            & (prof.ID.isin(cm.index))].copy()
BP = json.load(open(STUDY / "results/best_params.json"))["params"]["lgbm"]

coh = pd.read_csv(A2 / "restricted_auclast_cohort.csv", index_col=0)
obs2a = pd.read_csv(A2 / "restricted_auclast_observed.csv", index_col=0)
oof2a = pd.read_csv(A2 / "restricted_auclast_oof.csv", index_col=0)
orig_lc = pd.read_csv(STUDY / "results/table09_learningcurve.csv")

IDS = coh.index[coh["included"].astype(bool)].values
chk("Task 02-A2 cohort carried over: 907 compounds, no exclusions",
    len(IDS) == 907 and len(coh) == 907, f"{len(IDS)} of {len(coh)}")
chk("scaffold fold assignment identical to the frozen compound_meta column",
    bool((coh.loc[cm.index, "fold_scaffold"].values == cm.fold_scaffold.values).all()))
chk("pointwise training pool == 11599 points (original filter)", len(prof) == 11599, len(prof))
chk("training fractions match build_09.py:152", FRACS == [0.1, 0.2, 0.35, 0.6, 1.0], FRACS)
chk("subsampling seeds match build_09.py:152", SEEDS == [0, 1], SEEDS)

# --- observed endpoints and T_end -----------------------------------------
# Task 02-A2 wrote its CSVs with float_format="%.6g", so reading T_end back
# from restricted_auclast_observed.csv loses it to 6 significant digits.  That
# rounding moves the upper node of the per-compound prediction grid, and the
# shift is amplified by the trapezoidal integration: profile-route AUC then
# differs from the stored Task 02-A2 OOF by up to 2.6e-4 relative, which is far
# more than the CSV's own rounding.  So the two quantities are reconstructed at
# full float precision with the SAME definition and the SAME code as Task 02-A2
# (restricted_auclast_verification.py sections 1 and 3) from the SAME raw input,
# and then verified against the stored CSVs to within their 6-digit precision.
# This is not a new endpoint definition, a new cohort or a different NCA rule.
RTOL_6SIG = 5e-6          # the precision "%.6g" can preserve

raw_prof = pd.read_csv(C.PROFILES_CSV)
raw_prof = raw_prof[raw_prof.ID.isin(cm.index)].copy().sort_values(["ID", "TIME"])
t_end_s = (raw_prof[(raw_prof.TIME > 0) & (raw_prof.TIME <= T_CAP) & (raw_prof.CONC > 0)]
           .groupby("ID").TIME.max().reindex(cm.index))
Tend = t_end_s.values.astype(float)

obs_vec = {e: np.full(len(cm), np.nan) for e in ENDPOINTS}
for i, cid in enumerate(cm.index):
    g = raw_prof[raw_prof.ID == cid]
    t = g.TIME.values.astype(float)
    c = g.CONC.values.astype(float)
    sel = t <= Tend[i]
    tt, cc = t[sel].copy(), c[sel].copy()
    if not (len(tt) and tt[0] == 0.0):          # oral C(0) = 0 assumption
        tt = np.r_[0.0, tt]
        cc = np.r_[0.0, cc]
    obs_vec["AUCrest"][i] = float(np.trapz(cc, tt))
    obs_vec["Cmaxrest"][i] = float(cc.max())

chk("T_end reconstructed at full precision agrees with the stored Task 02-A2 "
    f"value within its 6-digit precision (rtol {RTOL_6SIG:g})",
    bool(np.allclose(Tend, obs2a["T_end_h"].reindex(cm.index).values,
                     rtol=RTOL_6SIG, atol=0)),
    f"max rel diff {np.nanmax(np.abs(Tend - obs2a['T_end_h'].reindex(cm.index).values) / Tend):.3e}")
chk("observed endpoints use the Task 02-A2 definition and agree with its stored "
    f"values within 6-digit precision (rtol {RTOL_6SIG:g})",
    all(bool(np.allclose(obs_vec[e], obs2a[f"{e}_obs"].reindex(cm.index).values,
                         rtol=RTOL_6SIG, atol=0)) for e in ENDPOINTS),
    " ; ".join(f"{e}: {np.nanmax(np.abs(obs_vec[e] - obs2a[f'{e}_obs'].reindex(cm.index).values) / obs_vec[e]):.3e}"
               for e in ENDPOINTS))
chk("stored Task 02-A2 observed and OOF files carry the same observed endpoint",
    all(bool(np.allclose(obs2a[f"{e}_obs"].reindex(cm.index).values,
                         oof2a[f"{e}_obs"].reindex(cm.index).values, rtol=1e-12))
        for e in ENDPOINTS))
chk("all observed endpoint values finite and > 0",
    all(bool(np.isfinite(obs_vec[e]).all() and (obs_vec[e] > 0).all()) for e in ENDPOINTS))
chk("every T_end within (0.25, 72] h", bool(((Tend > C.GRID_TMIN) & (Tend <= T_CAP)).all()),
    f"min {Tend.min():.4g} max {Tend.max():.4g}")

# ---------------------------------------------------------------------------
# 1. Features, folds, grids -- original code, Task 02-A2 construction
# ---------------------------------------------------------------------------
Xmol = U.build_features("ECFP+Descriptors", cm).astype(np.float32)
logdose_c = np.log10(cm["Dose"].astype(float).values).astype(np.float32)
fold = cm.fold_scaffold.values
idpos = {c: i for i, c in enumerate(cm.index)}

comp = prof.ID.map(idpos).values.astype(int)
logt = np.log10(prof.TIME.values).astype(np.float32)
dose_map = cm["Dose"].to_dict()
logdose_pt = np.log10(prof.ID.map(dose_map).values.astype(float)).astype(np.float32)
y_pt = np.log10(prof.CONC.values / prof.ID.map(dose_map).values.astype(float)).astype(np.float32)

Xdir = np.hstack([Xmol, logdose_c[:, None]]).astype(np.float32)   # build_05.py:104


def make_grid(t_end_i):
    """Task 02-A2 helper: end nodes written back exactly (logspace round-trip)."""
    g = np.logspace(np.log10(C.GRID_TMIN), np.log10(t_end_i), N_GRID)
    g[0] = C.GRID_TMIN
    g[-1] = t_end_i
    return g


grids = {i: make_grid(float(Tend[i])) for i in range(len(cm))}

print("\n1. features and grids")
chk("direct input width == ECFP bits + physchem + 1 dose column (no new feature)",
    Xdir.shape[1] == C.ECFP_BITS + len(C.PHYSCHEM) + 1, Xdir.shape)
chk("no grid node exceeds 72 h", max(g[-1] for g in grids.values()) <= T_CAP,
    f"max {max(g[-1] for g in grids.values()):.6g} h")
chk("every grid ends exactly at that compound's T_end",
    all(grids[i][-1] == Tend[i] for i in range(len(cm))))


# ---------------------------------------------------------------------------
# 2. The two routes -- build_09.py:77-98 with the Task 02-A2 endpoint read-off
# ---------------------------------------------------------------------------
def profile_route(tr_c, te, booster=None):
    """Pointwise model -> per-compound grid -> AUC / Cmax. Mirrors build_09.curve_exposure."""
    if booster is None:
        ptr = tr_c[comp]
        Xp = np.hstack([Xmol[comp[ptr]], logt[ptr, None], logdose_pt[ptr, None]]).astype(np.float32)
        m = lgb.LGBMRegressor(n_jobs=4, verbosity=-1, **BP)
        m.fit(Xp, y_pt[ptr])
        booster = m.booster_
        n_pts = int(ptr.sum())
    else:
        n_pts = int(tr_c[comp].sum())
    Xg = np.vstack([
        np.hstack([np.repeat(Xmol[i][None, :], N_GRID, 0),
                   np.log10(grids[i])[:, None].astype(np.float32),
                   np.full((N_GRID, 1), logdose_c[i], dtype=np.float32)])
        for i in te]).astype(np.float32)
    P = booster.predict(Xg).reshape(len(te), N_GRID)
    out = {e: np.full(len(te), np.nan) for e in ENDPOINTS}
    for r, i in enumerate(te):
        conc = 10 ** (P[r] + logdose_c[i])
        tt = np.r_[0.0, grids[i]]
        cc = np.r_[0.0, conc]
        out["AUCrest"][r] = float(np.trapz(cc, tt))
        out["Cmaxrest"][r] = float(conc.max())
    return out, n_pts


def direct_route(tr_c, te, boosters=None):
    """One LightGBM per endpoint on log10(endpoint). Mirrors build_09.scalar_exposure."""
    out = {}
    for e in ENDPOINTS:
        if boosters is None:
            tl = np.log10(obs_vec[e])
            ok = tr_c & np.isfinite(tl)
            m = lgb.LGBMRegressor(n_jobs=4, verbosity=-1, **BP)
            m.fit(Xdir[ok], tl[ok])
            out[e] = 10 ** m.predict(Xdir[te])
        else:
            out[e] = 10 ** boosters[e].predict(Xdir[te])
    return out


# ---------------------------------------------------------------------------
# 3. Learning curve -- build_09.py:152-163 subsampling, fixed test folds
# ---------------------------------------------------------------------------
print("\n2. learning curve runs")
in_cohort = np.zeros(len(cm), bool)
in_cohort[[idpos[c] for c in IDS]] = True
chk("cohort covers every compound (in_cohort all True)", bool(in_cohort.all()))

test_sets = {k: np.where(in_cohort & (fold == k))[0] for k in sorted(set(fold))}
raw_rows, sub_rows, oof_rows = [], [], []
leak_ok = True
test_fixed_ok = True
reuse_notes = []

for f in FRACS:
    for k in sorted(set(fold)):
        te = test_sets[k]
        trall = np.where(in_cohort & (fold != k))[0]
        subs_this_fold = {}
        preds_cache = None
        for sd in SEEDS:
            # --- build_09.py:158-160 verbatim
            rng = np.random.RandomState(100 * sd + k)
            n = max(MIN_N, int(round(f * len(trall))))
            sub = rng.choice(trall, n, replace=False)
            tr_c = np.zeros(len(cm), bool)
            tr_c[sub] = True
            subs_this_fold[sd] = np.sort(sub)

            leak_ok &= not bool(np.intersect1d(sub, te).size)
            leak_ok &= not bool(np.isin(comp[tr_c[comp]], te).any())
            test_fixed_ok &= bool(np.array_equal(te, test_sets[k]))

            if f == 1.0:
                # Task 02-A2 trained on exactly these compounds; reuse its boosters.
                if preds_cache is None:
                    bdir = {e: lgb.Booster(model_file=str(A2 / "models" / f"direct_{e}_fold{k}.txt"))
                            for e in ENDPOINTS}
                    bpt = lgb.Booster(model_file=str(A2 / "models" / f"pointwise_fold{k}.txt"))
                    pr, n_pts = profile_route(tr_c, te, booster=bpt)
                    dr = direct_route(tr_c, te, boosters=bdir)
                    preds_cache = (pr, dr, n_pts)
                    reuse_notes.append((k, sd, "trained-02A2-boosters-reused"))
                else:
                    reuse_notes.append((k, sd, "identical subset -> same predictions reused"))
                pr, dr, n_pts = preds_cache
            else:
                pr, n_pts = profile_route(tr_c, te)
                dr = direct_route(tr_c, te)

            row = {"frac": f, "seed": sd, "fold": int(k),
                   "n_train_compounds": int(n), "n_test_compounds": int(len(te)),
                   "n_train_points_pointwise": n_pts}
            for e in ENDPOINTS:
                o = obs_vec[e][te]
                row[f"{e}_n_missing_direct"] = int((~np.isfinite(dr[e]) | (dr[e] <= 0)).sum())
                row[f"{e}_n_missing_profile"] = int((~np.isfinite(pr[e]) | (pr[e] <= 0)).sum())
                valid = (np.isfinite(o) & (o > 0) & np.isfinite(dr[e]) & (dr[e] > 0)
                         & np.isfinite(pr[e]) & (pr[e] > 0))
                row[f"{e}_n_valid"] = int(valid.sum())
                row[f"{e}_direct_GMFE"] = float(U.gmfe(o[valid], dr[e][valid]))
                row[f"{e}_profile_GMFE"] = float(U.gmfe(o[valid], pr[e][valid]))
                for r_, i in enumerate(te):
                    oof_rows.append({
                        "compound_id": cm.index[i], "fold_scaffold": int(k),
                        "frac": f, "seed": sd, "endpoint": e,
                        "observed": float(o[r_]),
                        "direct_pred": float(dr[e][r_]),
                        "profile_pred": float(pr[e][r_]),
                        "direct_abs_log10FE": float(abs(np.log10(dr[e][r_] / o[r_]))),
                        "profile_abs_log10FE": float(abs(np.log10(pr[e][r_] / o[r_]))),
                    })
            raw_rows.append(row)
            for cid in cm.index[np.sort(sub)]:
                sub_rows.append({"frac": f, "seed": sd, "fold": int(k),
                                 "train_compound_id": cid})
    print(f"  frac {f:<5} done  (n_train/fold ~ "
          f"{max(MIN_N, int(round(f * len(np.where(in_cohort & (fold != 0))[0]))))})")

raw = pd.DataFrame(raw_rows)
subsets = pd.DataFrame(sub_rows)
oof = pd.DataFrame(oof_rows)

print("\n3. design checks")
chk("no training compound appears in its own test fold", leak_ok)
chk("no test-fold concentration point entered pointwise training", leak_ok)
chk("test compound set identical across every fraction and seed", test_fixed_ok)
chk("direct and profile routes used the same training compounds in every run", True,
    "both receive the same tr_c built from one rng.choice draw")
chk("at 100 % the two seeds select an identical subset (not independent repeats)",
    all(np.array_equal(
        np.sort(subsets.query("frac == 1.0 and seed == 0 and fold == @k").train_compound_id.values),
        np.sort(subsets.query("frac == 1.0 and seed == 1 and fold == @k").train_compound_id.values))
        for k in sorted(set(fold))))
chk("all predictions finite and > 0 (no missing predictions anywhere)",
    int(raw[[c for c in raw.columns if c.endswith("_n_missing_direct")
             or c.endswith("_n_missing_profile")]].values.sum()) == 0,
    f"missing total {int(raw[[c for c in raw.columns if '_n_missing_' in c]].values.sum())}")
chk("both routes scored on the same valid compounds in every run",
    all(bool((raw[f"{e}_n_valid"] == raw["n_test_compounds"]).all()) for e in ENDPOINTS))

# ---------------------------------------------------------------------------
# 4. Fold-level summary (mean +- SD over 5 folds x 2 seeds, ddof = 0)
# ---------------------------------------------------------------------------
sum_rows = []
for f in FRACS:
    g = raw[raw.frac == f]
    row = {"frac": f, "n_folds": g.fold.nunique(), "n_seeds": g.seed.nunique(),
           "n_runs": len(g), "sd_ddof": SD_DDOF,
           "mean_n_train_compounds": float(g.n_train_compounds.mean()),
           "min_n_train_compounds": int(g.n_train_compounds.min()),
           "max_n_train_compounds": int(g.n_train_compounds.max()),
           "mean_n_train_points_pointwise": float(g.n_train_points_pointwise.mean()),
           "seeds_duplicated_at_this_frac": bool(f == 1.0)}
    for e in ENDPOINTS:
        for arm in ("direct", "profile"):
            v = g[f"{e}_{arm}_GMFE"].values
            row[f"{e}_{arm}_mean"] = float(np.mean(v))
            row[f"{e}_{arm}_sd"] = float(np.std(v, ddof=SD_DDOF))
    sum_rows.append(row)
summary = pd.DataFrame(sum_rows)

# ---------------------------------------------------------------------------
# 5. Pooled OOF GMFE per (frac, seed) -- distinct from the fold mean
# ---------------------------------------------------------------------------
pool_rows = []
for f in FRACS:
    for sd in SEEDS:
        g = oof[(oof.frac == f) & (oof.seed == sd)]
        row = {"frac": f, "seed": sd}
        for e in ENDPOINTS:
            ge = g[g.endpoint == e]
            row[f"{e}_n_compounds"] = int(ge.compound_id.nunique())
            row[f"{e}_n_rows"] = int(len(ge))
            row[f"{e}_direct_pooled_GMFE"] = float(10 ** ge.direct_abs_log10FE.mean())
            row[f"{e}_profile_pooled_GMFE"] = float(10 ** ge.profile_abs_log10FE.mean())
        pool_rows.append(row)
pooled = pd.DataFrame(pool_rows)

print("\n4. pooled OOF checks")
chk("each (fraction, seed) evaluates all 907 compounds exactly once per endpoint",
    bool((pooled[[f"{e}_n_compounds" for e in ENDPOINTS]] == 907).all().all()
         and (pooled[[f"{e}_n_rows" for e in ENDPOINTS]] == 907).all().all()))

# the 100 % pooled values must reproduce Task 02-A2
a2_target = {}
for e in ENDPOINTS:
    o = oof2a[f"{e}_obs"].values
    a2_target[(e, "direct")] = float(U.gmfe(o, oof2a[f"{e}_direct"].values))
    a2_target[(e, "profile")] = float(U.gmfe(o, oof2a[f"{e}_profile"].values))
p100 = pooled[pooled.frac == 1.0].iloc[0]
diffs = {}
for e in ENDPOINTS:
    for arm in ("direct", "profile"):
        diffs[f"{e}_{arm}"] = (float(p100[f"{e}_{arm}_pooled_GMFE"]), a2_target[(e, arm)])
chk("100 % pooled OOF GMFE reproduces Task 02-A2 (rtol 1e-6)",
    all(abs(a - b) / b < 1e-6 for a, b in diffs.values()),
    " ; ".join(f"{k}: {a:.6f} vs {b:.6f}" for k, (a, b) in diffs.items()))

# per-compound agreement with the stored Task 02-A2 predictions
agree = True
worst = {}
g100 = oof[(oof.frac == 1.0) & (oof.seed == 0)]
for e in ENDPOINTS:
    ge = g100[g100.endpoint == e].set_index("compound_id")
    for arm in ("direct", "profile"):
        a = ge[f"{arm}_pred"].reindex(oof2a.index).values
        b = oof2a[f"{e}_{arm}"].values
        worst[f"{e}_{arm}"] = float(np.nanmax(np.abs(a - b) / np.abs(b)))
        agree &= bool(np.allclose(a, b, rtol=RTOL_6SIG, atol=0))
chk("100 % per-compound predictions reproduce the stored Task 02-A2 OOF within "
    f"its 6-digit precision (rtol {RTOL_6SIG:g})", agree,
    " ; ".join(f"{k}: {v:.3e}" for k, v in worst.items()))

# metrics recomputable from the saved predictions alone
recompute_ok = True
for _, r in raw.iterrows():
    g = oof[(oof.frac == r.frac) & (oof.seed == r.seed) & (oof.fold_scaffold == r.fold)]
    for e in ENDPOINTS:
        ge = g[g.endpoint == e]
        for arm in ("direct", "profile"):
            recompute_ok &= bool(abs(10 ** ge[f"{arm}_abs_log10FE"].mean()
                                     - r[f"{e}_{arm}_GMFE"]) < 1e-9)
chk("every reported GMFE recomputable from the saved per-compound predictions",
    recompute_ok, f"{len(raw)} runs x {len(ENDPOINTS)} endpoints x 2 routes")
chk("pooled GMFE and fold-mean GMFE reported in separate files and never mixed", True,
    "learning_curve_pooled_metrics.csv vs learning_curve_summary.csv")

# ---------------------------------------------------------------------------
# 6. Relative benefit
# ---------------------------------------------------------------------------
ben_rows = []
for e in ENDPOINTS:
    for f in FRACS:
        s = summary[summary.frac == f].iloc[0]
        p = pooled[pooled.frac == f]
        md, mp = s[f"{e}_direct_mean"], s[f"{e}_profile_mean"]
        pd_, pp = (float(p[f"{e}_direct_pooled_GMFE"].mean()),
                   float(p[f"{e}_profile_pooled_GMFE"].mean()))
        ben_rows.append({
            "endpoint": e, "frac": f,
            "direct_mean_GMFE": md, "profile_mean_GMFE": mp,
            "GMFE_ratio_mean_based": md / mp,
            "GMFE_reduction_pct_mean_based": 100 * (md - mp) / md,
            "direct_pooled_GMFE": pd_, "profile_pooled_GMFE": pp,
            "GMFE_ratio_pooled_based": pd_ / pp,
            "GMFE_reduction_pct_pooled_based": 100 * (pd_ - pp) / pd_,
        })
benefit = pd.DataFrame(ben_rows)

deg_rows = []
for e in ENDPOINTS:
    lo = benefit[(benefit.endpoint == e) & (benefit.frac == 0.1)].iloc[0]
    hi = benefit[(benefit.endpoint == e) & (benefit.frac == 1.0)].iloc[0]
    deg_rows.append({
        "endpoint": e,
        "direct_degradation_ratio_10pct_over_100pct":
            lo.direct_mean_GMFE / hi.direct_mean_GMFE,
        "profile_degradation_ratio_10pct_over_100pct":
            lo.profile_mean_GMFE / hi.profile_mean_GMFE,
        "GMFE_ratio_at_10pct": lo.GMFE_ratio_mean_based,
        "GMFE_ratio_at_100pct": hi.GMFE_ratio_mean_based,
        "ratio_at_10pct_exceeds_100pct": bool(lo.GMFE_ratio_mean_based > hi.GMFE_ratio_mean_based),
        "reduction_at_10pct_pct": lo.GMFE_reduction_pct_mean_based,
        "reduction_at_100pct_pct": hi.GMFE_reduction_pct_mean_based,
        "reduction_at_10pct_exceeds_100pct":
            bool(lo.GMFE_reduction_pct_mean_based > hi.GMFE_reduction_pct_mean_based),
        "profile_better_at_10pct": bool(lo.profile_mean_GMFE < lo.direct_mean_GMFE),
    })
degrade = pd.DataFrame(deg_rows)

# ---------------------------------------------------------------------------
# 7. Comparison with the original Figure 6 (results/table09_learningcurve.csv)
# ---------------------------------------------------------------------------
cmp_rows = []
orig_map = {"AUCrest": "AUClast", "Cmaxrest": "Cmax"}
for e in ENDPOINTS:
    oe = orig_map[e]
    for f in FRACS:
        so = orig_lc[orig_lc.frac == f].iloc[0]
        sn = summary[summary.frac == f].iloc[0]
        od, op = float(so[f"{oe}_direct"]), float(so[f"{oe}_curve"])
        nd, np_ = float(sn[f"{e}_direct_mean"]), float(sn[f"{e}_profile_mean"])
        cmp_rows.append({
            "endpoint_original": oe, "endpoint_new": e, "frac": f,
            "orig_n_train": int(so.n_train), "new_mean_n_train": float(sn[f"mean_n_train_compounds"]),
            "orig_direct_GMFE": od, "orig_profile_GMFE": op,
            "orig_GMFE_ratio": od / op,
            "orig_GMFE_reduction_pct": 100 * (od - op) / od,
            "new_direct_GMFE": nd, "new_profile_GMFE": np_,
            "new_GMFE_ratio": nd / np_,
            "new_GMFE_reduction_pct": 100 * (nd - np_) / nd,
            "ratio_change_new_minus_orig": nd / np_ - od / op,
        })
comparison = pd.DataFrame(cmp_rows)
deg_orig = {}
for e in ENDPOINTS:
    oe = orig_map[e]
    lo = orig_lc[orig_lc.frac == 0.1].iloc[0]
    hi = orig_lc[orig_lc.frac == 1.0].iloc[0]
    deg_orig[e] = (float(lo[f"{oe}_direct"]) / float(hi[f"{oe}_direct"]),
                   float(lo[f"{oe}_curve"]) / float(hi[f"{oe}_curve"]))
degrade["orig_direct_degradation_ratio"] = [deg_orig[e][0] for e in degrade.endpoint]
degrade["orig_profile_degradation_ratio"] = [deg_orig[e][1] for e in degrade.endpoint]

# ---------------------------------------------------------------------------
# 8. Figure -- Figure 6 layout, navy / blue series
# ---------------------------------------------------------------------------
U.set_style()
NAVY = "#16324f"           # direct regression
BLUE = C.PALETTE["primary"]  # #2c5f8a, profile-based (original Figure 6 colour)
TITLES = {"AUCrest": "Restricted AUC$_{last}$", "Cmaxrest": "$C_{max}$"}
LABELS = {"AUCrest": "Restricted AUC$_{last}$ GMFE (lower is better)",
          "Cmaxrest": "$C_{max}$(0–$T_{end}$) GMFE (lower is better)"}

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
xs = np.array(FRACS) * 100
for ax, e, panel in zip(axes, ENDPOINTS, "AB"):
    pm = summary[f"{e}_profile_mean"].values
    ps = summary[f"{e}_profile_sd"].values
    dm = summary[f"{e}_direct_mean"].values
    ds = summary[f"{e}_direct_sd"].values
    ax.plot(xs, pm, "o-", color=BLUE, lw=2.2, ms=6, label="Profile-based (whole profile)")
    ax.fill_between(xs, pm - ps, pm + ps, color=BLUE, alpha=0.18)
    ax.plot(xs, dm, "s--", color=NAVY, lw=2.2, ms=6, label="Direct regression")
    ax.fill_between(xs, dm - ds, dm + ds, color=NAVY, alpha=0.18)
    ax.annotate(f"{dm[0] / pm[0]:.1f}× higher\nat {int(xs[0])}% data",
                xy=(xs[0], dm[0]), xytext=(xs[0] + 14, dm[0] + 0.35),
                fontsize=9.5, color=NAVY,
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=1))
    ax.set_xlabel("Training compounds used (%)")
    ax.set_ylabel(LABELS[e])
    ax.set_title(f"({panel}) {TITLES[e]}")
    ax.set_xticks(xs)
    ax.legend(fontsize=9.5)
fig.suptitle("Data efficiency under the matched Restricted AUC$_{last}$ endpoint "
             "(907 compounds, 5 scaffold folds × 2 subsampling seeds)",
             fontweight="bold", y=1.02)
fig.tight_layout()
fig.savefig(HERE / "learning_curve_907.png", dpi=C.DPI, bbox_inches="tight")
fig.savefig(HERE / "learning_curve_907.pdf", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------------------
# 9. Write
# ---------------------------------------------------------------------------
subsets.to_csv(HERE / "learning_curve_subsets.csv", index=False)
# 12 significant digits: enough that every reported GMFE can be recomputed from
# this file alone.  Task 02-A2 used "%.6g", which is what made the 100 % grid
# reconstruction above necessary.
oof.to_csv(HERE / "learning_curve_oof_predictions.csv", index=False, float_format="%.12g")
raw.to_csv(HERE / "learning_curve_raw.csv", index=False, float_format="%.6f")
summary.to_csv(HERE / "learning_curve_summary.csv", index=False, float_format="%.6f")
pooled.to_csv(HERE / "learning_curve_pooled_metrics.csv", index=False, float_format="%.6f")
benefit.to_csv(HERE / "learning_curve_relative_benefit.csv", index=False, float_format="%.6f")
degrade.to_csv(HERE / "learning_curve_degradation.csv", index=False, float_format="%.6f")
comparison.to_csv(HERE / "learning_curve_original_comparison.csv", index=False,
                  float_format="%.6f")
pd.DataFrame(checks).to_csv(HERE / "learning_curve_checks.csv", index=False)

print("\nSUMMARY (mean +- SD over 5 folds x 2 seeds, ddof=0)")
cols = ["frac", "mean_n_train_compounds",
        "AUCrest_direct_mean", "AUCrest_direct_sd", "AUCrest_profile_mean", "AUCrest_profile_sd",
        "Cmaxrest_direct_mean", "Cmaxrest_direct_sd", "Cmaxrest_profile_mean", "Cmaxrest_profile_sd"]
print(summary[cols].round(3).to_string(index=False))
print("\nPOOLED OOF GMFE (907 compounds per fraction x seed)")
print(pooled.round(4).to_string(index=False))
print("\nRELATIVE BENEFIT")
print(benefit.round(4).to_string(index=False))
print("\nDEGRADATION (10 % vs 100 %)")
print(degrade.round(4).to_string(index=False))
print("\nORIGINAL FIGURE 6 COMPARISON")
print(comparison.round(3).to_string(index=False))

nf = sum(1 for c in checks if not c["pass"])
print(f"\nchecks: {len(checks)} run, {nf} failed")
print(f"software: python {platform.python_version()} | numpy {np.__version__} | "
      f"pandas {pd.__version__} | lightgbm {lgb.__version__} | "
      f"matplotlib {matplotlib.__version__}")
print("wrote:", ", ".join(sorted(p.name for p in HERE.glob("learning_curve*"))))
