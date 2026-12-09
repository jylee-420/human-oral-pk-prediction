"""
c1_ranking_907.py -- revision analysis C1
Compound ranking and exposure prioritization on the 907-compound cohort.

Question addressed: given that the absolute PK-parameter errors are
several-fold, can the model still order compounds by exposure well enough to be
of any use as a prioritization aid or an early exposure prior?

This script NEVER re-predicts, re-integrates or re-fits anything.  It is pure
post-processing of the out-of-fold predictions that Task 02-A2 already wrote:

    study/revision/Restricted_AUClast/restricted_auclast_oof.csv
    study/revision/Restricted_AUClast/restricted_auclast_observed.csv
    study/revision/Restricted_AUClast/restricted_auclast_cohort.csv
    study/revision/Restricted_AUClast/restricted_auclast_metrics.csv
    study/data/compound_meta.parquet        (Dose, name, fold_scaffold)

Endpoints (Task 02-A2 definitions, unchanged):
    Restricted AUClast = AUC(0 -> T_end),  T_end = max{t : 0 < t <= 72 h, C>0}
    Cmax(0-T_end)      = max C over 0 <= t <= T_end
    plus the dose-normalized versions, endpoint / Dose (post-processing only;
    NOT a newly trained dose-normalized target).

Analyses:
    1. Spearman rank correlation, pooled scaffold-OOF (primary) and per fold.
       Paired compound-level bootstrap, 3000 replicates, seed 42, the same
       resampled compound index applied to observed / direct / profile.
    2. Top and bottom quartile recovery, k = ceil(0.25 * N) = 227, against the
       random-selection expectation 100 * k / N.

Nothing outside study/revision/C1_Ranking_907/ is written.

Run:
    LD_LIBRARY_PATH=$CONDA_PREFIX/lib python study/revision/C1_Ranking_907/c1_ranking_907.py
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
A2 = STUDY / "revision" / "Restricted_AUClast"
sys.path.insert(0, str(STUDY))

import config as C      # noqa: E402  read-only

# --- analysis constants, fixed before any result is looked at --------------
N_BOOT = 3000                 # Task 02-A2 / build_09.py:121-127
BOOT_SEED = C.SEED            # 42
QUARTILE_FRAC = 0.25
SD_DDOF = 0                   # np.std default, as in build_09.py:169
NAVY = "#16324f"              # Direct regression
BLUE = C.PALETTE["primary"]   # #2c5f8a, profile-based prediction
GREY = C.PALETTE["grey"]

ENDPOINTS = [
    # key,            label,                         scale
    ("AUCrest",    "Restricted AUClast",             "absolute"),
    ("Cmaxrest",   "Cmax(0-T_end)",                  "absolute"),
    ("AUCrest_DN", "Restricted AUClast / Dose",      "dose_normalized"),
    ("Cmaxrest_DN", "Cmax(0-T_end) / Dose",          "dose_normalized"),
]
METHODS = ["direct", "profile"]

checks = []


def chk(name, ok, detail=""):
    checks.append({"check": name, "pass": bool(ok), "detail": str(detail)})
    print(f"  [{'ok ' if ok else 'FAIL'}] {name}  {detail}")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


# ===========================================================================
# 0. Inputs -- read-only, merged on compound_id (never on row order)
# ===========================================================================
print("0. inputs")

SRC = {
    "oof": A2 / "restricted_auclast_oof.csv",
    "observed": A2 / "restricted_auclast_observed.csv",
    "cohort": A2 / "restricted_auclast_cohort.csv",
    "metrics": A2 / "restricted_auclast_metrics.csv",
    "meta": STUDY / "data" / "compound_meta.parquet",
}
SRC_HASH_BEFORE = {k: sha256(v) for k, v in SRC.items()}

oof = pd.read_csv(SRC["oof"])
obs = pd.read_csv(SRC["observed"])
coh = pd.read_csv(SRC["cohort"])
a2met = pd.read_csv(SRC["metrics"])
cm = pd.read_parquet(SRC["meta"])
cm.index.name = "compound_id"

chk("Task 02-A2 OOF rows == 907", len(oof) == 907, len(oof))
chk("no duplicate compound_id in OOF", oof.compound_id.is_unique,
    f"{oof.compound_id.duplicated().sum()} duplicates")
chk("compound_meta rows == 907", len(cm) == 907, len(cm))
chk("cohort file reports 907 included compounds",
    int(coh.included.sum()) == 907, int(coh.included.sum()))
chk("OOF / observed / cohort / compound_meta share the same compound IDs",
    set(oof.compound_id) == set(obs.compound_id) == set(coh.compound_id)
    == set(cm.index), "")

# explicit ID-keyed merge; row order is never assumed
df = oof.merge(obs[["compound_id", "T_end_h", "AUCrest_obs", "Cmaxrest_obs",
                    "AUClast_original", "Cmax_original"]],
               on="compound_id", how="inner", suffixes=("", "_obsfile"),
               validate="one_to_one")
df = df.merge(coh[["compound_id", "name", "fold_scaffold",
                   "t_last_recorded_h", "t_last_quantifiable_h"]],
              on="compound_id", how="inner", suffixes=("", "_cohfile"),
              validate="one_to_one")
df = df.merge(cm[["Dose", "name", "fold_scaffold"]].reset_index()
                .rename(columns={"name": "name_meta",
                                 "fold_scaffold": "fold_meta"}),
              on="compound_id", how="inner", validate="one_to_one")
df = df.sort_values("compound_id").reset_index(drop=True)

chk("merge preserved 907 rows", len(df) == 907, len(df))
chk("fold assignment identical in OOF, cohort file and compound_meta",
    bool((df.fold_scaffold == df.fold_scaffold_cohfile).all()
         and (df.fold_scaffold == df.fold_meta).all()), "")
chk("compound names identical in cohort file and compound_meta",
    bool((df.name.astype(str) == df.name_meta.astype(str)).all()), "")
chk("fold sizes unchanged (182/182/181/181/181)",
    sorted(df.fold_scaffold.value_counts().tolist(), reverse=True)
    == [182, 182, 181, 181, 181],
    df.fold_scaffold.value_counts().sort_index().tolist())
chk("T_end identical in OOF and observed file (exact)",
    bool((df.T_end_h.values == df.T_end_h_obsfile.values).all()), "")
chk("observed endpoints identical in OOF and observed file (exact)",
    bool((df.AUCrest_obs.values == df.AUCrest_obs_obsfile.values).all()
         and (df.Cmaxrest_obs.values == df.Cmaxrest_obs_obsfile.values).all()), "")
chk("all Task 02-A2 validity flags are True",
    bool(df.AUCrest_valid.all() and df.Cmaxrest_valid.all()),
    f"AUC {int(df.AUCrest_valid.sum())}, Cmax {int(df.Cmaxrest_valid.sum())}")

# ---- dose: positive, finite, identical to the dose Task 02-A2 used --------
dose = df.Dose.astype(float).values
chk("every dose is finite and strictly positive",
    bool(np.isfinite(dose).all() and (dose > 0).all()),
    f"min {dose.min():.6g}, max {dose.max():.6g}")
raw = pd.read_csv(C.PROFILES_CSV)
raw = raw[raw.ID.isin(cm.index)]
dose_raw = raw.groupby("ID").DOSE.first().reindex(df.compound_id).values.astype(float)
chk("dose agrees with the raw profiles DOSE column (the dose Task 02-A2 used)",
    bool(np.array_equal(dose, dose_raw)), "")
chk("raw profiles carry exactly one distinct DOSE per compound",
    int(raw.groupby("ID").DOSE.nunique().max()) == 1,
    int(raw.groupby("ID").DOSE.nunique().max()))
chk("dose unit is the single unified mg scale of compound_meta (no per-compound unit column)",
    "Dose_unit" not in cm.columns and "DOSE_UNIT" not in raw.columns, "")

# ---- the stored endpoints are on the absolute scale, not already /dose ----
# Cmax(0-T_end) coincides with the frozen absolute compound_meta.Cmax for the
# compounds whose observed Tmax lies inside the window, and Restricted AUClast
# coincides with the frozen absolute compound_meta.AUClast for every compound
# the 72-h cap did not truncate.  Either identity is impossible if the stored
# values had already been divided by dose.
n_cmax_id = int(np.isclose(df.Cmaxrest_obs, cm.Cmax.reindex(df.compound_id)
                           .astype(float).values, rtol=1e-5).sum())
n_auc_id = int(np.isclose(df.AUCrest_obs, cm.AUClast.reindex(df.compound_id)
                          .astype(float).values, rtol=1e-5).sum())
chk("stored observed endpoints are absolute (match frozen absolute NCA values)",
    n_cmax_id > 900 and n_auc_id > 600,
    f"Cmax {n_cmax_id}/907 == compound_meta.Cmax, AUC {n_auc_id}/907 == compound_meta.AUClast")
# Compound 1169 (Blonanserin) has no original AUClast -- Task 02-A2 reported it
# as the single compound that only the restricted definition makes computable.
# It is compared only where the original value exists.
has_orig = np.isfinite(df.AUClast_original.values)
chk("exactly one compound has no original AUClast (the one Task 02-A2 newly computed)",
    int((~has_orig).sum()) == 1,
    f"compound_id {df.compound_id.values[~has_orig].tolist()}")
chk("no compound has Restricted AUClast above the original AUClast",
    bool((df.AUCrest_obs.values[has_orig]
          <= df.AUClast_original.values[has_orig] * (1 + 1e-9)).all()),
    f"max ratio {np.nanmax(df.AUCrest_obs.values[has_orig] / df.AUClast_original.values[has_orig]):.9f}")

# ===========================================================================
# 1. Endpoint matrices -- absolute values as stored, DN = value / Dose
# ===========================================================================
print("\n1. endpoints")
V = {}
for key, label, scale in ENDPOINTS:
    base = key[:-3] if scale == "dose_normalized" else key
    cols = {m: df[f"{base}_{m}"].astype(float).values
            for m in ["obs", "direct", "profile"]}
    if scale == "dose_normalized":
        cols = {m: v / dose for m, v in cols.items()}
    V[key] = cols
    chk(f"{label}: all values finite and strictly positive",
        bool(all(np.isfinite(v).all() and (v > 0).all() for v in cols.values())), "")

# dose normalization applied exactly once, and only where intended
for base in ["AUCrest", "Cmaxrest"]:
    for m in ["obs", "direct", "profile"]:
        # multiplying the dose back must restore the absolute value to within
        # float round-off; exact equality is unattainable because (v/d)*d is not
        # bit-identical to v.  A second, accidental division by the dose would
        # show up here as a relative error of order |dose - 1|, not 1e-16.
        rel = np.abs(V[f"{base}_DN"][m] * dose / V[base][m] - 1.0).max()
        chk(f"{base}_DN[{m}] == {base}[{m}] / Dose, applied exactly once",
            rel < 1e-12, f"max relative round-trip error {rel:.3e}")
        chk(f"{base}[{m}] left on the absolute scale (not divided by dose)",
            bool(np.array_equal(V[base][m], df[f"{base}_{m}"].astype(float).values)), "")

# ---- ties: the stored CSV holds 6 significant digits (float_format="%.6g") -
tie_rows = []
for key, label, _ in ENDPOINTS:
    for m in ["obs", "direct", "profile"]:
        v = V[key][m]
        tie_rows.append({"endpoint": key, "series": m,
                         "n_distinct": int(len(np.unique(v))),
                         "n_tied_values": int(len(v) - len(np.unique(v)))})
ties = pd.DataFrame(tie_rows)
print(ties.to_string(index=False))

# ===========================================================================
# 2. Analysis 1 -- Spearman rank correlation
# ===========================================================================
print("\n2. Spearman rank correlation (pooled scaffold OOF = primary)")
N = len(df)
fold = df.fold_scaffold.values
cid = df.compound_id.values

sp_rows, fold_rows = [], []
for key, label, scale in ENDPOINTS:
    o = V[key]["obs"]
    for m in METHODS:
        p = V[key][m]
        rho_pooled = spearmanr(o, p).statistic
        per_fold = {}
        for k in sorted(set(fold)):
            sel = fold == k
            per_fold[k] = spearmanr(o[sel], p[sel]).statistic
            fold_rows.append({"endpoint": key, "endpoint_label": label,
                              "scale": scale, "method": m, "fold": int(k),
                              "n": int(sel.sum()),
                              "spearman_rho": per_fold[k]})
        fv = np.array(list(per_fold.values()), float)
        sp_rows.append({"endpoint": key, "endpoint_label": label, "scale": scale,
                        "method": m, "n_compounds": N,
                        "spearman_rho_pooled": rho_pooled,
                        "spearman_rho_fold_mean": fv.mean(),
                        "spearman_rho_fold_sd_ddof0": float(np.std(fv, ddof=SD_DDOF)),
                        "spearman_rho_fold_min": fv.min(),
                        "spearman_rho_fold_max": fv.max(),
                        "n_folds": len(fv), "sd_method": "np.std, ddof=0"})
sp = pd.DataFrame(sp_rows)
fold_met = pd.DataFrame(fold_rows)

# independent re-implementation of Spearman = Pearson on average ranks
for key, _, _ in ENDPOINTS:
    for m in METHODS:
        ro = rankdata(V[key]["obs"], method="average")
        rp = rankdata(V[key][m], method="average")
        manual = np.corrcoef(ro, rp)[0, 1]
        stored = float(sp.query("endpoint == @key and method == @m")
                       .spearman_rho_pooled.iloc[0])
        chk(f"Spearman({key}, {m}) == Pearson on average ranks",
            abs(manual - stored) < 1e-12, f"{stored:.6f} vs {manual:.6f}")

# rank direction: lowest value is rank 1, same convention on both axes
for key, _, _ in ENDPOINTS:
    ro = rankdata(V[key]["obs"], method="average")
    chk(f"{key}: rank 1 is the lowest observed value",
        int(np.argmin(V[key]["obs"])) == int(np.argmin(ro))
        and abs(ro.min() - 1.0) < 1e-9, f"min rank {ro.min():.1f}")

chk("pooled and fold-mean Spearman are stored in separate columns",
    {"spearman_rho_pooled", "spearman_rho_fold_mean"}.issubset(sp.columns), "")

# ---- paired compound-level bootstrap ------------------------------------
print("\n3. paired compound-level bootstrap (3000 replicates, seed 42)")


def paired_boot_spearman(o, d, p, B=N_BOOT, seed=BOOT_SEED):
    """One resampled compound index per replicate, applied to all three series."""
    rng = np.random.RandomState(seed)
    rd = np.empty(B); rp = np.empty(B)
    n_undef = 0
    for i in range(B):
        s = rng.randint(0, len(o), len(o))
        os_ = o[s]
        a = spearmanr(os_, d[s]).statistic
        b = spearmanr(os_, p[s]).statistic
        if not (np.isfinite(a) and np.isfinite(b)):
            n_undef += 1
            a = np.nan if not np.isfinite(a) else a
            b = np.nan if not np.isfinite(b) else b
        rd[i] = a; rp[i] = b
    ok = np.isfinite(rd) & np.isfinite(rp)
    q = lambda v: np.percentile(v, [2.5, 97.5])
    diff = rp[ok] - rd[ok]
    return {"rd": q(rd[ok]), "rp": q(rp[ok]), "diff": q(diff),
            "diff_mean": float(diff.mean()),
            "n_undefined": n_undef, "n_used": int(ok.sum()),
            "p_two_sided": min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean()))}


# the resampled index must be shared; verify with an explicit replay
_r1 = np.random.RandomState(BOOT_SEED)
_r2 = np.random.RandomState(BOOT_SEED)
chk("bootstrap index stream is reproducible from seed 42",
    bool(np.array_equal(_r1.randint(0, N, N), _r2.randint(0, N, N))), "")

boot_rows = []
for key, label, scale in ENDPOINTS:
    o, d, p = V[key]["obs"], V[key]["direct"], V[key]["profile"]
    b = paired_boot_spearman(o, d, p)
    rd0 = spearmanr(o, d).statistic
    rp0 = spearmanr(o, p).statistic
    boot_rows.append({
        "endpoint": key, "endpoint_label": label, "scale": scale,
        "n_compounds": N, "n_bootstrap": N_BOOT, "seed": BOOT_SEED,
        "direct_rho": rd0, "direct_CI_lo": b["rd"][0], "direct_CI_hi": b["rd"][1],
        "profile_rho": rp0, "profile_CI_lo": b["rp"][0], "profile_CI_hi": b["rp"][1],
        "diff_profile_minus_direct": rp0 - rd0,
        "diff_CI_lo": b["diff"][0], "diff_CI_hi": b["diff"][1],
        "diff_bootstrap_mean": b["diff_mean"],
        "boot_p_two_sided": b["p_two_sided"],
        "n_undefined_replicates": b["n_undefined"],
        "n_replicates_used": b["n_used"],
        "ci_method": "percentile (2.5, 97.5), paired compound-level resampling",
    })
    print(f"  {label:28s} direct {rd0:.4f} [{b['rd'][0]:.4f},{b['rd'][1]:.4f}]  "
          f"profile {rp0:.4f} [{b['rp'][0]:.4f},{b['rp'][1]:.4f}]  "
          f"diff {rp0-rd0:+.4f} [{b['diff'][0]:+.4f},{b['diff'][1]:+.4f}]  p={b['p_two_sided']:.4f}")
boot = pd.DataFrame(boot_rows)

chk("every bootstrap replicate yielded a defined Spearman correlation",
    int(boot.n_undefined_replicates.sum()) == 0,
    f"{int(boot.n_undefined_replicates.sum())} undefined of {N_BOOT * len(ENDPOINTS)}")
chk("all bootstrap CIs bracket the point estimate",
    bool(((boot.direct_CI_lo <= boot.direct_rho) & (boot.direct_rho <= boot.direct_CI_hi)
          & (boot.profile_CI_lo <= boot.profile_rho)
          & (boot.profile_rho <= boot.profile_CI_hi)).all()), "")

# ===========================================================================
# 4. Analysis 2 -- top / bottom quartile recovery
# ===========================================================================
print("\n4. quartile recovery")
k = math.ceil(QUARTILE_FRAC * N)
random_pct = 100.0 * k / N
chk("quartile size k == ceil(0.25 * 907) == 227", k == 227, k)
print(f"  N = {N}, k = {k}, random expected recovery = {random_pct:.4f} %")


def quartiles(values, ids, kk):
    """Deterministic ordering: value ascending, compound_id ascending on ties."""
    order = np.lexsort((ids, values))
    return set(ids[order[:kk]]), set(ids[order[-kk:]]), order


def boundary_ties(values, ids, kk):
    """Compounds sharing the value that sits on a quartile cut."""
    order = np.lexsort((ids, values))
    v = values[order]
    lo_edge, hi_edge = v[kk - 1], v[-kk]
    return int((values == lo_edge).sum() - 1), int((values == hi_edge).sum() - 1)


qrows, memb = [], {}
for key, label, scale in ENDPOINTS:
    o_bot, o_top, _ = quartiles(V[key]["obs"], cid, k)
    memb[(key, "obs", "bottom")], memb[(key, "obs", "top")] = o_bot, o_top
    bt_lo, bt_hi = boundary_ties(V[key]["obs"], cid, k)
    for m in METHODS:
        p_bot, p_top, _ = quartiles(V[key][m], cid, k)
        memb[(key, m, "bottom")], memb[(key, m, "top")] = p_bot, p_top
        pt_lo, pt_hi = boundary_ties(V[key][m], cid, k)
        n_top = len(o_top & p_top)
        n_bot = len(o_bot & p_bot)
        qrows.append({
            "endpoint": key, "endpoint_label": label, "scale": scale, "method": m,
            "n_compounds": N, "quartile_size_k": k,
            "n_observed_top": len(o_top), "n_observed_bottom": len(o_bot),
            "n_predicted_top": len(p_top), "n_predicted_bottom": len(p_bot),
            "n_overlap_top": n_top, "n_overlap_bottom": n_bot,
            "top_recovery_pct": 100.0 * n_top / k,
            "bottom_recovery_pct": 100.0 * n_bot / k,
            "random_expected_pct": random_pct,
            "enrichment_top": (100.0 * n_top / k) / random_pct,
            "enrichment_bottom": (100.0 * n_bot / k) / random_pct,
            "n_observed_boundary_ties_bottom": bt_lo,
            "n_observed_boundary_ties_top": bt_hi,
            "n_predicted_boundary_ties_bottom": pt_lo,
            "n_predicted_boundary_ties_top": pt_hi,
            "tie_rule": "value ascending, compound_id ascending as secondary key",
        })
qr = pd.DataFrame(qrows)
print(qr[["endpoint", "method", "n_overlap_top", "top_recovery_pct",
          "n_overlap_bottom", "bottom_recovery_pct", "enrichment_top",
          "enrichment_bottom"]].to_string(index=False))

chk("observed and predicted quartiles all have exactly k members",
    bool(((qr.n_observed_top == k) & (qr.n_observed_bottom == k)
          & (qr.n_predicted_top == k) & (qr.n_predicted_bottom == k)).all()), "")
chk("top and bottom quartiles never overlap (k = 227, N = 907)",
    all(len(memb[(key, m, "top")] & memb[(key, m, "bottom")]) == 0
        for key, _, _ in ENDPOINTS for m in ["obs"] + METHODS), "")
chk("recovery == 100 * overlap / k for every row",
    bool(np.allclose(qr.top_recovery_pct, 100 * qr.n_overlap_top / k)
         and np.allclose(qr.bottom_recovery_pct, 100 * qr.n_overlap_bottom / k)), "")
chk("random baseline == 100 * k / N",
    abs(random_pct - 100.0 * 227 / 907) < 1e-12, f"{random_pct:.4f} %")
chk("enrichment factor == recovery / random baseline",
    bool(np.allclose(qr.enrichment_top, qr.top_recovery_pct / random_pct)
         and np.allclose(qr.enrichment_bottom, qr.bottom_recovery_pct / random_pct)), "")
chk("precision equals recall here (observed and predicted set sizes are equal)",
    bool((qr.n_observed_top == qr.n_predicted_top).all()
         and (qr.n_observed_bottom == qr.n_predicted_bottom).all()), "")

# ---------------------------------------------------------------------------
# 4b. Descriptive dose diagnostic.
# Section 8 of the task brief requires the report to say whether administered
# dose contributed to the absolute ranking.  This is the descriptive number that
# the statement rests on: no model, no fit, just the rank correlation between
# dose and each observed endpoint on the same 907 compounds.
# ---------------------------------------------------------------------------
dose_rows = []
for key, label, scale in ENDPOINTS:
    dose_rows.append({"endpoint": key, "endpoint_label": label, "scale": scale,
                      "spearman_dose_vs_observed": spearmanr(dose, V[key]["obs"]).statistic,
                      "spearman_dose_vs_direct": spearmanr(dose, V[key]["direct"]).statistic,
                      "spearman_dose_vs_profile": spearmanr(dose, V[key]["profile"]).statistic})
dose_diag = pd.DataFrame(dose_rows)
print("\n4b. dose diagnostic (descriptive)")
print(dose_diag.round(4).to_string(index=False))
print(f"  dose span: {dose.min():.6g} - {dose.max():.6g} mg "
      f"({np.log10(dose.max() / dose.min()):.2f} orders of magnitude)")

# ===========================================================================
# 5. Per-compound output
# ===========================================================================
print("\n5. per-compound output")
rows = []
for key, label, scale in ENDPOINTS:
    o, d, p = V[key]["obs"], V[key]["direct"], V[key]["profile"]
    ro = rankdata(o, method="average")
    rd = rankdata(d, method="average")
    rp = rankdata(p, method="average")
    blk = pd.DataFrame({
        "compound_id": cid,
        "name": df.name.values,
        "fold_scaffold": fold,
        "Dose": dose,
        "T_end_h": df.T_end_h.values,
        "endpoint": key,
        "endpoint_label": label,
        "scale": scale,
        "observed": o, "direct_pred": d, "profile_pred": p,
        "observed_rank": ro, "direct_rank": rd, "profile_rank": rp,
        "observed_top_quartile": np.isin(cid, list(memb[(key, "obs", "top")])),
        "observed_bottom_quartile": np.isin(cid, list(memb[(key, "obs", "bottom")])),
        "direct_top_quartile": np.isin(cid, list(memb[(key, "direct", "top")])),
        "direct_bottom_quartile": np.isin(cid, list(memb[(key, "direct", "bottom")])),
        "profile_top_quartile": np.isin(cid, list(memb[(key, "profile", "top")])),
        "profile_bottom_quartile": np.isin(cid, list(memb[(key, "profile", "bottom")])),
        "valid_evaluation": True,
    })
    rows.append(blk)
pc = pd.concat(rows, ignore_index=True)
chk("per-compound table holds 907 rows per endpoint (4 endpoints)",
    len(pc) == 4 * N and pc.groupby("endpoint").size().eq(N).all(), len(pc))
chk("every per-compound row is flagged as a valid evaluation",
    bool(pc.valid_evaluation.all()), int(pc.valid_evaluation.sum()))
chk("quartile membership counts in the per-compound table equal k",
    bool(all(pc.groupby("endpoint")[c].sum().eq(k).all() for c in
             ["observed_top_quartile", "observed_bottom_quartile",
              "direct_top_quartile", "direct_bottom_quartile",
              "profile_top_quartile", "profile_bottom_quartile"])), "")

# ===========================================================================
# 6. Figures
# ===========================================================================
print("\n6. figures")
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5,
                     "axes.labelsize": 9, "legend.fontsize": 8})

panels = [("AUCrest", "direct", "A", "Absolute AUC — direct"),
          ("AUCrest", "profile", "B", "Absolute AUC — profile-based"),
          ("AUCrest_DN", "direct", "C", "Dose-normalized AUC — direct"),
          ("AUCrest_DN", "profile", "D", "Dose-normalized AUC — profile-based")]

fig, axes = plt.subplots(2, 2, figsize=(7.6, 7.3))
for ax, (key, m, tag, title) in zip(axes.ravel(), panels):
    ro = rankdata(V[key]["obs"], method="average")
    rp = rankdata(V[key][m], method="average")
    col = NAVY if m == "direct" else BLUE
    ax.plot([1, N], [1, N], color=GREY, lw=1.0, ls="--", zorder=1,
            label="perfect ranking")
    ax.scatter(ro, rp, s=7, color=col, alpha=0.45, linewidths=0, zorder=2)
    rho = float(sp.query("endpoint == @key and method == @m").spearman_rho_pooled.iloc[0])
    ax.text(0.04, 0.955, f"Spearman $\\rho$ = {rho:.3f}\n$n$ = {N} compounds",
            transform=ax.transAxes, va="top", ha="left", fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.32", fc="white", ec=col, lw=0.7, alpha=0.9))
    ax.set_xlim(0, N + 8); ax.set_ylim(0, N + 8)
    ax.set_aspect("equal")
    ax.set_xlabel("Observed rank (1 = lowest exposure)")
    ax.set_ylabel("Predicted rank (1 = lowest exposure)")
    ax.set_title(f"({tag}) {title}", loc="left")
    ax.legend(loc="lower right", frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
fig.suptitle("Exposure ranking performance, 907 compounds, scaffold out-of-fold\n"
             "Restricted AUClast = AUC(0–$T_{end}$)", fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.955))
fig.savefig(HERE / "fig_c1_auc_ranking.png", dpi=C.DPI)
fig.savefig(HERE / "fig_c1_auc_ranking.pdf")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.9), sharey=True)
for ax, (key, title) in zip(axes, [("AUCrest", "(A) Absolute Restricted AUClast"),
                                   ("AUCrest_DN", "(B) Dose-normalized Restricted AUClast")]):
    sub = qr.query("endpoint == @key").set_index("method")
    bars = [("Direct\ntop", sub.loc["direct", "top_recovery_pct"], NAVY),
            ("Direct\nbottom", sub.loc["direct", "bottom_recovery_pct"], NAVY),
            ("Profile\ntop", sub.loc["profile", "top_recovery_pct"], BLUE),
            ("Profile\nbottom", sub.loc["profile", "bottom_recovery_pct"], BLUE)]
    x = np.arange(len(bars))
    ax.bar(x, [b[1] for b in bars], width=0.62,
           color=[b[2] for b in bars],
           edgecolor="white", linewidth=0.6, zorder=2)
    for xi, (_, val, _) in zip(x, bars):
        ax.text(xi, val + 1.2, f"{val:.1f}", ha="center", va="bottom", fontsize=8.5)
    ax.axhline(random_pct, color=C.PALETTE["magnitude"], lw=1.1, ls="--", zorder=3,
               label=f"random expectation ({random_pct:.1f} %)")
    ax.set_xticks(x); ax.set_xticklabels([b[0] for b in bars])
    ax.set_title(title, loc="left")
    ax.set_ylim(0, 100)
    ax.legend(loc="upper right", frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("Quartile recovery (%)")
fig.suptitle("Top / bottom quartile recovery, 907 compounds, "
             f"k = {k} per quartile", fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(HERE / "fig_c1_quartile_recovery.png", dpi=C.DPI)
fig.savefig(HERE / "fig_c1_quartile_recovery.pdf")
plt.close(fig)
print("  wrote fig_c1_auc_ranking.{png,pdf}, fig_c1_quartile_recovery.{png,pdf}")

# ===========================================================================
# 7. Preservation of existing work
# ===========================================================================
print("\n7. preservation")
chk("Task 02-A2 / compound_meta source files byte-identical after the run",
    all(sha256(v) == SRC_HASH_BEFORE[kk] for kk, v in SRC.items()), "")
chk("no new model was trained (no model file written by this script)",
    not any(p.suffix in {".txt", ".pkl", ".joblib"} for p in HERE.iterdir()), "")

man = json.load(open(STUDY / "results" / "manifest.json"))
drift = [p for p, meta in man["artifacts"].items()
         if not (STUDY / p).exists() or sha256(STUDY / p) != meta["sha256"]]
KNOWN = {"figures/fig02_benchmark.png", "figures/fig02_benchmark_gmfe.png",
         "figures/fig02_parity.png"}
chk("sealed manifest unchanged apart from the three long-known fig02 drifts",
    set(drift) == KNOWN, f"{len(man['artifacts'])} artifacts, drift {sorted(drift)}")

# PUBLIC-RELEASE MODIFICATION (2026-12-09): the superseded fixed-interval
# analysis folder was dropped from this list because it is not released.
for folder in ["C6", "Restricted_AUClast", "Data_Efficiency_907"]:
    d = STUDY / "revision" / folder
    if not d.exists():
        continue
    newest = max(p.stat().st_mtime for p in d.rglob("*") if p.is_file())
    chk(f"revision/{folder}: nothing written during this run",
        newest < Path(__file__).stat().st_mtime,
        pd.Timestamp(newest, unit="s").strftime("%Y-%m-%d %H:%M:%S"))

# Task 02-A2 GMFEs quoted in the report, read back from file rather than retyped
g = a2met.set_index("endpoint")
chk("Task 02-A2 GMFEs read back from file (context for the report)",
    True, f"AUCrest direct {g.loc['AUCrest','direct_GMFE']:.4f} / profile "
          f"{g.loc['AUCrest','profile_GMFE']:.4f}; Cmaxrest direct "
          f"{g.loc['Cmaxrest','direct_GMFE']:.4f} / profile "
          f"{g.loc['Cmaxrest','profile_GMFE']:.4f}")

# ===========================================================================
# 8. Write results
# ===========================================================================
print("\n8. writing results")
FMT = "%.12g"
pc.to_csv(HERE / "c1_ranking_percompound.csv", index=False, float_format=FMT)
sp.to_csv(HERE / "c1_spearman_metrics.csv", index=False, float_format=FMT)
fold_met.to_csv(HERE / "c1_spearman_fold_metrics.csv", index=False, float_format=FMT)
boot.to_csv(HERE / "c1_spearman_bootstrap.csv", index=False, float_format=FMT)
qr.to_csv(HERE / "c1_quartile_recovery.csv", index=False, float_format=FMT)
ties.to_csv(HERE / "c1_tie_diagnostics.csv", index=False)
dose_diag.to_csv(HERE / "c1_dose_diagnostics.csv", index=False, float_format=FMT)
ck = pd.DataFrame(checks)
ck.to_csv(HERE / "c1_ranking_checks.csv", index=False)

n_fail = int((~ck["pass"]).sum())
print(f"\n{len(ck)} checks, {n_fail} failed")
if n_fail:
    print(ck[~ck["pass"]].to_string(index=False))
    sys.exit(1)
print("done")
