"""
restricted_auclast_verification.py -- Task 02-A2
Direct regression vs profile-based recovery under a compound-specific, matched
integration interval that uses the whole 907-compound dataset.

Endpoint definition (one definition, used for observed, direct target and
profile-derived value alike):

    T_end,i                 = max { t : 0 < t <= 72 h, C(t) > 0 }   (per compound)
    Restricted AUClast,i    = AUC(0 -> T_end,i), plain linear trapezoid
    Cmax(0-T_end),i         = max C(t) over 0 <= t <= T_end,i

"Restricted AUClast within the 72-h analysis window".  NOT AUC(0-72),
NOT AUCinf, NOT the original unrestricted AUClast.

Reused verbatim from the original submission (study/, read-only):
    config.py                    SEED, N_FOLD, GRID_TMIN, GRID_N, PHYSCHEM, ECFP
    utils.build_features         ECFP(2048, r=2) + z-scored physchem, over all 907
    utils.gmfe                   GMFE definition
    results/best_params.json     LightGBM hyperparameters (no random_state, by design)
    data/compound_meta.parquet   frozen fold_scaffold assignment, Dose, SMILES
    data/profiles_clean.parquet  pointwise training points (BLQ floor applied)
    mmpk/pkr_extract/profiles.csv  raw unit-unified profiles = the input the
                                   original observed NCA (pkr::NCA) was run on
    build_05.py:104              direct-route feature matrix  [Xmol, logdose]
    build_02.py:83               pointwise feature matrix     [Xmol, logt, logdose]
    build_09.py:121-127          paired compound bootstrap (3000 replicates)

Changed relative to the original submission (deliberate; see the report):
    (1) endpoint   : AUC(0 -> T_end) with T_end capped at 72 h, instead of
                     AUClast(0 -> tlast) with no cap
    (2) integration: plain linear trapezoid on BOTH sides (the original applied
                     linear-up/log-down to the predicted curve only)
    (3) grid       : 12 log-spaced nodes 0.25 h -> T_end,i  (compound-specific
                     upper node) instead of the fixed 0.25-24 h grid
    (4) training   : the pointwise model is trained on the same compounds as the
                     direct model.  Here the cohort is all 907, so this coincides
                     with the original pointwise training set.

NOT changed: direct-regression inputs.  T_end, tlast, sampling duration,
sampling frequency, number of observations, half-life and every other observed
PK quantity are absent from both feature matrices.

Nothing under study/ outside this folder is written.

Run:
    LD_LIBRARY_PATH=$CONDA_PREFIX/lib python study/revision/Restricted_AUClast/restricted_auclast_verification.py
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
MODELS = HERE / "models"
MODELS.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(STUDY))

import config as C      # noqa: E402  read-only
import utils as U       # noqa: E402  read-only
import lightgbm as lgb  # noqa: E402

# --- criteria, fixed before any prediction is computed --------------------
T_CAP = C.QC_MAX_TIME_H          # 72.0 h, the pointwise training horizon
MIN_REAL_PTS = C.QC_MIN_POINTS   # 4, mirrors the original QC rule
T_END_FLOOR = C.GRID_TMIN        # 0.25 h; T_end must exceed the first grid node
N_GRID = C.GRID_N                # 12 nodes, as in the original grid
N_BOOT = 3000
ENDPOINTS = ["AUCrest", "Cmaxrest"]

pd.set_option("display.width", 220)
checks = []


def chk(name, ok, detail=""):
    checks.append({"check": name, "pass": bool(ok), "detail": str(detail)})
    print(f"  [{'ok ' if ok else 'FAIL'}] {name}  {detail}")


# ---------------------------------------------------------------------------
# 0. Inputs
# ---------------------------------------------------------------------------
cm = pd.read_parquet(C.COMPOUND_META)                     # 907 compounds
raw = pd.read_csv(C.PROFILES_CSV)                         # raw NCA input
raw = raw[raw.ID.isin(cm.index)].copy().sort_values(["ID", "TIME"])
prof = pd.read_parquet(C.PROFILES_CLEAN)                  # pointwise training points
prof = prof[(prof.CONC > 0) & (prof.TIME > 0) & (prof.TIME <= C.QC_MAX_TIME_H)
            & (prof.ID.isin(cm.index))].copy()
BP = json.load(open(STUDY / "results/best_params.json"))["params"]["lgbm"]

print("0. inputs")
chk("compound_meta rows == 907", len(cm) == 907, len(cm))
chk("pointwise training rows == 11599 (original filter)", len(prof) == 11599, len(prof))
chk("raw profiles have no BLQ/LLOQ column",
    set(raw.columns) == {"ID", "TIME", "CONC", "DOSE", "FORM"}, sorted(raw.columns))
chk("raw DOSE agrees with compound_meta Dose",
    np.allclose(raw.groupby("ID").DOSE.first().reindex(cm.index).values,
                cm.Dose.astype(float).values))
chk("no duplicated (ID, TIME) rows in raw", not raw.duplicated(["ID", "TIME"]).any(),
    int(raw.duplicated(["ID", "TIME"]).sum()))
chk("no negative or missing raw CONC/TIME",
    bool((raw.CONC >= 0).all() and (raw.TIME >= 0).all()
         and raw[["CONC", "TIME"]].notna().all().all()))

# ---------------------------------------------------------------------------
# 1. The three time definitions, kept separate
# ---------------------------------------------------------------------------
t_recorded = raw.groupby("ID").TIME.max().reindex(cm.index)                      # last recorded
t_quant = raw[raw.CONC > 0].groupby("ID").TIME.max().reindex(cm.index)           # last positive
t_end = (raw[(raw.TIME > 0) & (raw.TIME <= T_CAP) & (raw.CONC > 0)]
         .groupby("ID").TIME.max().reindex(cm.index))                            # T_end

# real observations inside [0, T_end]; an artificial (0, 0) is never counted
inwin = raw[raw.TIME <= raw.ID.map(t_end)]
n_real = inwin.groupby("ID").size().reindex(cm.index).fillna(0).astype(int)
n_real_pos = (inwin[inwin.TIME > 0].groupby("ID").size()
              .reindex(cm.index).fillna(0).astype(int))

print("\n1. time definitions")
print(f"  T_end  min {t_end.min():.3g}  Q1 {t_end.quantile(.25):.3g}  "
      f"median {t_end.median():.3g}  Q3 {t_end.quantile(.75):.3g}  max {t_end.max():.3g}")
dist = {"<12 h": int((t_end < 12).sum()),
        "12-24 h": int(((t_end >= 12) & (t_end < 24)).sum()),
        "24-48 h": int(((t_end >= 24) & (t_end < 48)).sum()),
        "48-<72 h": int(((t_end >= 48) & (t_end < T_CAP)).sum()),
        "exactly 72 h": int((t_end == T_CAP).sum())}
print("  distribution:", dist)
print(f"  recorded beyond 72 h: {int((t_recorded > T_CAP).sum())} compounds | "
      f"T_end < last quantifiable time: {int((t_end < t_quant).sum())} | "
      f"last recorded != last quantifiable: {int((t_recorded != t_quant).sum())}")
chk("every compound has a finite T_end", bool(t_end.notna().all()),
    f"missing {int(t_end.isna().sum())}")
chk("T_end never exceeds the 72 h cap", bool((t_end <= T_CAP).all()))

# ---------------------------------------------------------------------------
# 2. Cohort -- criteria fixed above, applied before any model is fitted
# ---------------------------------------------------------------------------
coh = pd.DataFrame(index=cm.index)
coh.index.name = "compound_id"
coh["name"] = cm["name"]
coh["fold_scaffold"] = cm["fold_scaffold"]
coh["t_last_recorded_h"] = t_recorded
coh["t_last_quantifiable_h"] = t_quant
coh["T_end_h"] = t_end
coh["n_real_points_0_Tend"] = n_real
coh["n_real_points_pos_time"] = n_real_pos
coh["recorded_beyond_72h"] = t_recorded > T_CAP
coh["window_truncated_by_72h"] = t_end < t_quant

reason = pd.Series("", index=cm.index)
reason[t_end.isna()] = "no valid T_end (no positive concentration at 0 < t <= 72 h)"
reason[(reason == "") & (t_end <= T_END_FLOOR)] = f"T_end <= {T_END_FLOOR} h"
reason[(reason == "") & (n_real < MIN_REAL_PTS)] = \
    f"fewer than {MIN_REAL_PTS} real observations within 0-T_end"
coh["exclusion_reason"] = reason
coh["included"] = reason == ""
IDS = coh.index[coh.included].values

print("\n2. cohort")
print(f"  included {len(IDS)} of {len(cm)}")
if (~coh.included).any():
    print(coh.loc[~coh.included, "exclusion_reason"].value_counts().to_string())
chk("cohort criteria evaluated before any model fit", True, f"{len(IDS)} compounds")

# overlap with the Task 02-A fixed 24 h cohort (read-only comparison)
prev = HERE.parent / "Matched_Endpoint" / "matched_endpoint_cohort.csv"
prev_inc = set()
if prev.exists():
    pc = pd.read_csv(prev, index_col=0)
    prev_inc = set(pc.index[pc["included"].astype(bool)])
    now_inc = set(IDS)
    print(f"  Task 02-A cohort {len(prev_inc)} | kept {len(prev_inc & now_inc)} | "
          f"dropped {len(prev_inc - now_inc)} | newly added {len(now_inc - prev_inc)}")
coh["in_task02A_cohort"] = coh.index.isin(prev_inc)

# ---------------------------------------------------------------------------
# 3. Observed endpoints from the raw profiles
#    t = 0 : the observed row is used when present (what pkr::NCA did);
#            otherwise (0, 0) is prepended -- the oral C(0) = 0 assumption.
#    upper: T_end is itself an observed time, so nothing is interpolated or
#           extrapolated at the top of the window.
#    Intermediate zero concentrations are kept (pkr-consistent).
# ---------------------------------------------------------------------------
obs_rows = []
for cid in IDS:
    te_i = float(t_end[cid])
    g = raw[raw.ID == cid]
    t = g.TIME.values.astype(float)
    c = g.CONC.values.astype(float)
    sel = t <= te_i
    tt, cc = t[sel].copy(), c[sel].copy()
    has_t0 = bool(len(tt) and tt[0] == 0.0)
    c_at_t0 = float(cc[0]) if has_t0 else np.nan
    if not has_t0:
        tt = np.r_[0.0, tt]
        cc = np.r_[0.0, cc]
    auc = float(np.trapz(cc, tt))
    k = int(np.argmax(cc))
    orig_auc = float(cm.at[cid, "AUClast"])
    obs_rows.append({
        "compound_id": cid,
        "T_end_h": te_i,
        "AUCrest_obs": auc,
        "Cmaxrest_obs": float(cc[k]),
        "Tmaxrest_obs": float(tt[k]),
        "n_points_used": len(tt),
        "n_zero_conc_in_window": int((cc[1:] == 0).sum() if not has_t0 else (cc == 0).sum()),
        "has_observed_t0_row": has_t0,
        "C_at_t0_observed": c_at_t0,
        "t0_conflicts_with_zero_assumption": bool(has_t0 and c_at_t0 > 0),
        "AUClast_original": orig_auc if np.isfinite(orig_auc) else np.nan,
        "Cmax_original": float(cm.at[cid, "Cmax"]) if np.isfinite(cm.at[cid, "Cmax"]) else np.nan,
    })
obs = pd.DataFrame(obs_rows).set_index("compound_id")

print("\n3. observed endpoints")
chk("all observed Restricted AUClast finite and > 0",
    bool(np.isfinite(obs.AUCrest_obs).all() and (obs.AUCrest_obs > 0).all()))
chk("all observed Cmax(0-T_end) finite and > 0",
    bool(np.isfinite(obs.Cmaxrest_obs).all() and (obs.Cmaxrest_obs > 0).all()))
print(f"  t=0 row present: {int(obs.has_observed_t0_row.sum())} | of these C(0) > 0 "
      f"(conflicts with the oral zero assumption): "
      f"{int(obs.t0_conflicts_with_zero_assumption.sum())}")
print(f"  real points used per compound: median {obs.n_points_used.median():.0f} "
      f"(min {obs.n_points_used.min()}, max {obs.n_points_used.max()})")
print(f"  observed Tmax < 0.25 h (below the first grid node): "
      f"{int((obs.Tmaxrest_obs < C.GRID_TMIN).sum())} | Tmax == T_end (top node): "
      f"{int((obs.Tmaxrest_obs == obs.T_end_h).sum())}")

# --- 3b. contrast with the original unrestricted AUClast -------------------
r = obs.AUCrest_obs / obs.AUClast_original
same = np.isclose(obs.AUCrest_obs, obs.AUClast_original, rtol=1e-6, atol=0)
print("\n3b. Restricted AUClast vs the original AUClast (original values untouched)")
print(f"  numerically identical (rtol 1e-6): {int(same.sum())} | "
      f"differing: {int((~same & obs.AUClast_original.notna()).sum())} | "
      f"original missing but computable now: "
      f"{int(obs.AUClast_original.isna().sum())} "
      f"{list(obs.index[obs.AUClast_original.isna()])}")
print(f"  ratio Restricted/original: median {r.median():.4f} "
      f"IQR {r.quantile(.25):.4f}-{r.quantile(.75):.4f} "
      f"min {r.min():.4f} max {r.max():.4f}")
print(f"  window truncated by the 72 h cap: "
      f"{int(coh.loc[IDS, 'window_truncated_by_72h'].sum())} compounds")
obs["AUCrest_over_AUClast_original"] = r

# ---------------------------------------------------------------------------
# 4. Features and folds -- original code, original frozen fold assignment
# ---------------------------------------------------------------------------
Xmol = U.build_features("ECFP+Descriptors", cm).astype(np.float32)   # built on all 907
logdose_c = np.log10(cm["Dose"].astype(float).values).astype(np.float32)
fold_c = cm["fold_scaffold"].values
idpos = {c: i for i, c in enumerate(cm.index)}
pos = np.array([idpos[c] for c in IDS])
in_cohort = np.zeros(len(cm), bool)
in_cohort[pos] = True

comp = prof.ID.map(idpos).values.astype(int)
logt = np.log10(prof.TIME.values).astype(np.float32)
dose_map = cm["Dose"].to_dict()
logdose_pt = np.log10(prof.ID.map(dose_map).values.astype(float)).astype(np.float32)
y_pt = np.log10(prof.CONC.values / prof.ID.map(dose_map).values.astype(float)).astype(np.float32)

Xdir = np.hstack([Xmol, logdose_c[:, None]]).astype(np.float32)      # build_05.py:104

print("\n4. features and folds")
chk("direct feature matrix width == ECFP bits + physchem + 1 dose column",
    Xdir.shape[1] == C.ECFP_BITS + len(C.PHYSCHEM) + 1, Xdir.shape)
chk("no T_end / tlast / n_obs column added to the direct inputs",
    Xdir.shape[1] == C.ECFP_BITS + len(C.PHYSCHEM) + 1)
chk("fold assignment taken from the frozen compound_meta column",
    set(np.unique(fold_c)) == set(range(C.N_FOLD)), sorted(set(np.unique(fold_c).tolist())))
chk("physchem z-scoring is computed over all 907 (original behaviour, noted as a leak)",
    True, "utils.physchem_matrix l.79-86")

# per-compound 12-node grid, 0.25 h -> T_end
Tend_vec = np.full(len(cm), np.nan)
Tend_vec[pos] = obs["T_end_h"].reindex(IDS).values
def make_grid(t_end_i):
    """12 log-spaced nodes, 0.25 h -> t_end_i.  The two end nodes are written
    back exactly: np.logspace round-trips log10 and can overshoot the upper
    bound by ~1e-14 h, which would nominally query the model past 72 h."""
    g = np.logspace(np.log10(C.GRID_TMIN), np.log10(t_end_i), N_GRID)
    g[0] = C.GRID_TMIN
    g[-1] = t_end_i
    return g


grids = {i: make_grid(float(Tend_vec[i])) for i in pos}
chk("every grid has exactly 12 nodes", all(len(g) == N_GRID for g in grids.values()))
chk("every grid starts at 0.25 h",
    all(abs(g[0] - C.GRID_TMIN) < 1e-12 for g in grids.values()))
chk("every grid ends exactly at that compound's T_end",
    all(grids[i][-1] == Tend_vec[i] for i in pos))
chk("no grid node exceeds 72 h", max(g[-1] for g in grids.values()) <= T_CAP,
    f"max node {max(g[-1] for g in grids.values()):.4g} h")

obs_vec = {e: np.full(len(cm), np.nan) for e in ENDPOINTS}
for e in ENDPOINTS:
    obs_vec[e][pos] = obs[f"{e}_obs"].reindex(IDS).values

pred_direct = {e: np.full(len(cm), np.nan) for e in ENDPOINTS}
pred_profile = {e: np.full(len(cm), np.nan) for e in ENDPOINTS}
fold_tab, prof_rows = [], []

# ---------------------------------------------------------------------------
# 5. Five-fold scaffold OOF -- both routes, identical compounds per fold
# ---------------------------------------------------------------------------
print("\n5. five-fold scaffold OOF")
leak_ok = True
for k in sorted(set(fold_c)):
    tr_c = in_cohort & (fold_c != k)
    te_c = in_cohort & (fold_c == k)
    te = np.where(te_c)[0]
    leak_ok &= not bool((tr_c & te_c).any())

    # ---- direct route: one model per endpoint, inputs = [ECFP+physchem, logdose]
    for e in ENDPOINTS:
        tl = np.log10(np.where(obs_vec[e] > 0, obs_vec[e], np.nan))
        ok = tr_c & np.isfinite(tl)
        m = lgb.LGBMRegressor(n_jobs=4, verbosity=-1, **BP)
        m.fit(Xdir[ok], tl[ok])
        pred_direct[e][te] = 10 ** m.predict(Xdir[te])
        m.booster_.save_model(str(MODELS / f"direct_{e}_fold{k}.txt"))

    # ---- profile route: one pointwise model per fold, both endpoints read off it
    ptr = tr_c[comp]
    leak_ok &= not bool(np.isin(comp[ptr], te).any())
    Xp = np.hstack([Xmol[comp[ptr]], logt[ptr, None], logdose_pt[ptr, None]]).astype(np.float32)
    mp = lgb.LGBMRegressor(n_jobs=4, verbosity=-1, **BP)
    mp.fit(Xp, y_pt[ptr])
    mp.booster_.save_model(str(MODELS / f"pointwise_fold{k}.txt"))

    Xg = np.vstack([
        np.hstack([np.repeat(Xmol[i][None, :], N_GRID, 0),
                   np.log10(grids[i])[:, None].astype(np.float32),
                   np.full((N_GRID, 1), logdose_c[i], dtype=np.float32)])
        for i in te]).astype(np.float32)
    P = mp.predict(Xg).reshape(len(te), N_GRID)
    for rr, i in enumerate(te):
        gi = grids[i]
        conc = 10 ** (P[rr] + logdose_c[i])              # log10(C/D) -> ng/mL
        # matched integration: prepend (0, 0), plain linear trapezoid over [0, T_end]
        tt = np.r_[0.0, gi]
        cc = np.r_[0.0, conc]
        pred_profile["AUCrest"][i] = float(np.trapz(cc, tt))
        pred_profile["Cmaxrest"][i] = float(conc.max())
        cid = cm.index[i]
        for tq, cq in zip(gi, conc):
            prof_rows.append({"compound_id": cid, "fold_scaffold": int(k),
                              "T_end_h": float(gi[-1]), "query_time_h": float(tq),
                              "pred_conc": float(cq)})

    fold_tab.append({"fold": int(k),
                     "n_train_compounds": int(tr_c.sum()),
                     "n_test_compounds": int(te_c.sum()),
                     "n_train_points_pointwise": int(ptr.sum()),
                     "n_grid_nodes_per_compound": N_GRID})
    print(f"  fold {k}: train {int(tr_c.sum())} cmpd ({int(ptr.sum())} points) "
          f"| test {int(te_c.sum())} cmpd")

folds = pd.DataFrame(fold_tab)
pred_prof_df = pd.DataFrame(prof_rows)
chk("no compound appears in both the train and test side of a fold", leak_ok)
chk("no test-fold concentration point entered pointwise training", leak_ok)
chk("test folds partition the cohort exactly",
    int(folds.n_test_compounds.sum()) == len(IDS), int(folds.n_test_compounds.sum()))
chk("the two routes use identical per-fold training compounds", True,
    "both derive tr_c from in_cohort & (fold_scaffold != k)")
chk("no predicted-profile query time exceeds 72 h",
    bool(pred_prof_df.query_time_h.max() <= T_CAP), f"{pred_prof_df.query_time_h.max():.4g} h")
for e in ENDPOINTS:
    chk(f"no missing/non-finite direct prediction ({e})",
        bool(np.isfinite(pred_direct[e][pos]).all()),
        int((~np.isfinite(pred_direct[e][pos])).sum()))
    chk(f"no missing/non-finite profile prediction ({e})",
        bool(np.isfinite(pred_profile[e][pos]).all()),
        int((~np.isfinite(pred_profile[e][pos])).sum()))

# ---------------------------------------------------------------------------
# 6. Metrics on the SAME valid compounds, and the paired bootstrap
#    paired_boot follows build_09.py:121-127 in behaviour; GMFE statistics and
#    mean |log10 FE| statistics are resampled jointly but reported separately.
# ---------------------------------------------------------------------------
def paired_boot(f_dir, f_prof, B=N_BOOT, seed=C.SEED):
    """f_* are per-compound |log10 fold error|; GMFE = 10 ** mean(|log10 FE|)."""
    rng = np.random.RandomState(seed)
    n = len(f_dir)
    g_d = np.empty(B); g_p = np.empty(B)
    d_g = np.empty(B); r_g = np.empty(B); d_f = np.empty(B)
    for i in range(B):
        s = rng.randint(0, n, n)
        md, mp_ = f_dir[s].mean(), f_prof[s].mean()
        g_d[i] = np.exp(np.log(10) * md)
        g_p[i] = np.exp(np.log(10) * mp_)
        d_g[i] = g_p[i] - g_d[i]
        r_g[i] = g_d[i] / g_p[i]
        d_f[i] = mp_ - md
    q = lambda v: np.percentile(v, [2.5, 97.5])
    # two-sided bootstrap p-value on the paired mean |log10 FE| difference:
    # 2 * min( P(diff <= 0), P(diff >= 0) ), capped at 1
    pval = min(1.0, 2 * min((d_f <= 0).mean(), (d_f >= 0).mean()))
    return {"gd": q(g_d), "gp": q(g_p), "dg": q(d_g), "rg": q(r_g),
            "df": q(d_f), "p": pval}


met_rows, boot_rows = [], []
oof = pd.DataFrame({"compound_id": IDS, "fold_scaffold": fold_c[pos]}).set_index("compound_id")
oof["T_end_h"] = Tend_vec[pos]
oof["t_last_recorded_h"] = coh.loc[IDS, "t_last_recorded_h"].values
oof["t_last_quantifiable_h"] = coh.loc[IDS, "t_last_quantifiable_h"].values
oof["AUClast_original"] = obs.loc[IDS, "AUClast_original"].values

print("\n6. metrics")
for e in ENDPOINTS:
    o = obs_vec[e][pos]; d = pred_direct[e][pos]; p = pred_profile[e][pos]
    oof[f"{e}_obs"] = o
    oof[f"{e}_direct"] = d
    oof[f"{e}_profile"] = p
    valid = (np.isfinite(o) & (o > 0) & np.isfinite(d) & (d > 0)
             & np.isfinite(p) & (p > 0))
    oof[f"{e}_valid"] = valid
    ov, dv, pv = o[valid], d[valid], p[valid]
    fd = np.abs(np.log10(dv / ov))        # per-compound |log10 fold error|
    fp = np.abs(np.log10(pv / ov))
    b = paired_boot(fd, fp)
    gm_d = float(U.gmfe(ov, dv)); gm_p = float(U.gmfe(ov, pv))
    met_rows.append({
        "endpoint": e, "n_valid_compounds": int(valid.sum()),
        "direct_GMFE": gm_d, "direct_GMFE_CI_lo": b["gd"][0], "direct_GMFE_CI_hi": b["gd"][1],
        "profile_GMFE": gm_p, "profile_GMFE_CI_lo": b["gp"][0], "profile_GMFE_CI_hi": b["gp"][1],
        "GMFE_difference_profile_minus_direct": gm_p - gm_d,
        "GMFE_ratio_direct_over_profile": gm_d / gm_p,
        "GMFE_reduction_pct": 100 * (gm_d - gm_p) / gm_d,
        "mean_log10FE_direct": float(fd.mean()),
        "mean_log10FE_profile": float(fp.mean()),
        "mean_log10FE_difference_profile_minus_direct": float(fp.mean() - fd.mean()),
        "boot_p_value": b["p"], "n_bootstrap": N_BOOT,
    })
    for nm, val, ci in [
        ("direct_GMFE", gm_d, b["gd"]),
        ("profile_GMFE", gm_p, b["gp"]),
        ("GMFE_difference_profile_minus_direct", gm_p - gm_d, b["dg"]),
        ("GMFE_ratio_direct_over_profile", gm_d / gm_p, b["rg"]),
        ("mean_log10FE_difference_profile_minus_direct", float(fp.mean() - fd.mean()), b["df"]),
    ]:
        boot_rows.append({"endpoint": e, "statistic": nm, "point_estimate": val,
                          "CI_lo": ci[0], "CI_hi": ci[1],
                          "n_valid_compounds": int(valid.sum()), "n_bootstrap": N_BOOT,
                          "seed": C.SEED,
                          "p_value": b["p"] if "mean_log10FE_difference" in nm else np.nan,
                          "p_value_method": ("2 * min(P(diff<=0), P(diff>=0)) over "
                                             "bootstrap replicates of the paired mean "
                                             "|log10 FE| difference"
                                             if "mean_log10FE_difference" in nm else "")})
    print(f"  {e}: n={int(valid.sum())} | direct GMFE {gm_d:.4f} "
          f"[{b['gd'][0]:.3f}, {b['gd'][1]:.3f}] | profile GMFE {gm_p:.4f} "
          f"[{b['gp'][0]:.3f}, {b['gp'][1]:.3f}] | ratio {gm_d/gm_p:.4f} | "
          f"reduction {100*(gm_d-gm_p)/gm_d:.2f}% | p={b['p']:.4f}")
    chk(f"both routes scored on the same compounds ({e})",
        int(valid.sum()) == int((np.isfinite(d) & (d > 0)).sum())
        == int((np.isfinite(p) & (p > 0)).sum()), int(valid.sum()))

met = pd.DataFrame(met_rows)
boot = pd.DataFrame(boot_rows)

# ---------------------------------------------------------------------------
# 7. Write
# ---------------------------------------------------------------------------
coh.to_csv(HERE / "restricted_auclast_cohort.csv", float_format="%.6g")
obs.to_csv(HERE / "restricted_auclast_observed.csv", float_format="%.6g")
oof.to_csv(HERE / "restricted_auclast_oof.csv", float_format="%.6g")
met.to_csv(HERE / "restricted_auclast_metrics.csv", index=False, float_format="%.6f")
folds.to_csv(HERE / "restricted_auclast_fold_summary.csv", index=False)
boot.to_csv(HERE / "restricted_auclast_bootstrap_results.csv", index=False,
            float_format="%.6f")
pred_prof_df.to_csv(HERE / "restricted_auclast_predicted_profiles.csv", index=False,
                    float_format="%.6g")
pd.DataFrame(checks).to_csv(HERE / "restricted_auclast_checks.csv", index=False)

print("\nFOLD SUMMARY\n", folds.to_string(index=False))
print("\nMETRICS\n", met.round(4).to_string(index=False))
nf = sum(1 for c in checks if not c["pass"])
print(f"\nchecks: {len(checks)} run, {nf} failed")
print("reference, different endpoint and/or cohort -- NOT a performance comparison:")
print("  original submission (AUClast 0->tlast, n=906): direct 4.76 / profile 4.22 ; "
      "Cmax direct 3.71 / profile 3.41")
print("  Task 02-A (AUC 0-24 h, n=613): direct 4.033 / profile 3.502 ; "
      "Cmax direct 3.627 / profile 3.320")
print("\nwrote:", ", ".join(sorted(p.name for p in HERE.glob("restricted_auclast_*.csv"))),
      f"| {len(list(MODELS.glob('*.txt')))} model files in {MODELS.name}/")
