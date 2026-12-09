"""
C6_verification.py — Task 01 (Reviewer 1, Comment 6)
Verify the pooled and per-fold scaffold OOF metrics of the original submission's
primary model (LightGBM, ECFP+Descriptors, 5-fold Bemis–Murcko scaffold CV).

No model is trained. Only the frozen OOF predictions written by the original
pipeline (build/build_02.py -> 02_predict.ipynb) are read.

Run (from anywhere):
    LD_LIBRARY_PATH=$CONDA_PREFIX/lib python study/revision/C6/C6_verification.py

Inputs (read-only, all under study/):
    results/point_oof_scaffold.parquet   OOF predictions (obs, pred_lgbm in log10(C/Dose))
    data/compound_meta.parquet           fold_scaffold (fold assignment used by build_02)
    data/profiles_clean.parquet          to re-derive the target (obs) independently
    results/table02_models.csv           originally reported pooled metrics
    results/manifest.json                SHA-256 seal of the frozen artifacts
    submit/Lee_Kim_JMC_Supplementary_Data.xlsx  released OOF sheet (cross-check)
Outputs (this folder only):
    C6_fold_metrics.csv, C6_pooled_metrics.csv, C6_checks.csv
"""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE  = Path(__file__).resolve().parent
STUDY = HERE.parents[1]                      # .../study
OUT   = HERE

F_OOF   = STUDY / "results/point_oof_scaffold.parquet"
F_META  = STUDY / "data/compound_meta.parquet"
F_PROF  = STUDY / "data/profiles_clean.parquet"
F_T02   = STUDY / "results/table02_models.csv"
F_MANI  = STUDY / "results/manifest.json"
F_XLSX  = STUDY / "submit/Lee_Kim_JMC_Supplementary_Data.xlsx"

LN10 = np.log(10.0)
checks: list[dict] = []


def check(name, ok, detail=""):
    checks.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 0. Provenance: input files are the sealed originals
# ---------------------------------------------------------------------------
mani = json.load(open(F_MANI))["artifacts"]
for f in (F_OOF, F_META, F_PROF, F_T02):
    rel = str(f.relative_to(STUDY))
    key = rel if rel in mani else f.name
    ent = mani.get(key)
    if ent is None:
        check(f"manifest sha256 {rel}", False, "not in manifest")
    else:
        check(f"manifest sha256 {rel}", sha256(f) == ent["sha256"], f"key={key}")

# ---------------------------------------------------------------------------
# 1. Load OOF and fold assignment
# ---------------------------------------------------------------------------
oof  = pd.read_parquet(F_OOF)
meta = pd.read_parquet(F_META)
oof["fold"] = oof["compound_id"].map(meta["fold_scaffold"])
check("OOF rows = 11,599", len(oof) == 11599, f"n={len(oof)}")
check("OOF compounds = 907", oof.compound_id.nunique() == 907, f"n={oof.compound_id.nunique()}")
check("every OOF compound has a scaffold fold", oof["fold"].notna().all())
check("all values finite", np.isfinite(oof[["obs", "pred_lgbm", "logdose"]].values).all())

# 1a. Target definition: re-derive obs = log10(CONC/Dose) with build_02's filter
prof = pd.read_parquet(F_PROF)
prof = prof[(prof.CONC > 0) & (prof.TIME > 0) & (prof.TIME <= 72.0) & (prof.ID.isin(meta.index))]
dose = prof.ID.map(meta["Dose"]).astype(float).values
y_rederived = np.log10(prof.CONC.values / dose)
same_order = (len(prof) == len(oof)) and np.array_equal(prof.ID.values, oof.compound_id.values)
check("re-derived target rows/order match OOF", same_order, f"profiles after filter={len(prof)}")
if same_order:
    d = np.max(np.abs(y_rederived - oof.obs.values))
    check("obs == log10(CONC/Dose) (dose-normalized log10)", d < 1e-12, f"max|diff|={d:.2e}")
    dl = np.max(np.abs(np.log10(dose) - oof.logdose.values))
    check("logdose == log10(Dose)", dl < 1e-12, f"max|diff|={dl:.2e}")
    dt = np.max(np.abs(np.log10(prof.TIME.values) - oof.logt.values))
    check("logt == log10(TIME)", dt < 1e-12, f"max|diff|={dt:.2e}")

# 1b. Fold assignment reproducible from SMILES with the original utils.scaffold_folds
try:
    sys.path.insert(0, str(STUDY))
    import utils as U  # noqa: E402  (original code, used read-only)
    refold = U.scaffold_folds(meta["SMILES"].tolist())
    check("fold_scaffold reproduced by utils.scaffold_folds", np.array_equal(refold, meta["fold_scaffold"].values))
except Exception as e:  # pragma: no cover
    U = None
    check("fold_scaffold reproduced by utils.scaffold_folds", False, f"could not run: {e!r}")

# 1c. Released XLSX OOF sheet matches the parquet
try:
    xl = pd.read_excel(F_XLSX, sheet_name="Pointwise_OOF_Scaffold")
    ok = (len(xl) == len(oof)
          and np.array_equal(xl.compound_id.values, oof.compound_id.values)
          and np.array_equal(xl.fold.values, oof.fold.values.astype(int))
          and np.allclose(xl.obs.values, oof.obs.values, rtol=0, atol=1e-12)
          and np.allclose(xl.pred_lgbm.values, oof.pred_lgbm.values, rtol=0, atol=1e-12))
    check("SI XLSX Pointwise_OOF_Scaffold == parquet (ids, fold, obs, pred)", ok)
except Exception as e:
    check("SI XLSX Pointwise_OOF_Scaffold == parquet", False, repr(e))

# ---------------------------------------------------------------------------
# 2. Metrics (implemented here, independently of utils.py)
#    Everything is computed on log10 values to avoid 10**x round-trips.
#      e  = log10(Cpred) - log10(Cobs)
#    Concentration scale : log10 C      = obs + logdose,  pred + logdose
#    Dose-normalized     : log10 (C/D)  = obs,            pred
#    e is identical on both scales (logdose cancels) -> GMFE, RMSLE, within-k-fold
#    are scale-invariant; only R2log (whose denominator is the variance of the
#    observed values) differs.
# ---------------------------------------------------------------------------
def metrics(lobs, lpred):
    e = lpred - lobs
    ss_res = np.sum(e ** 2)
    ss_tot = np.sum((lobs - lobs.mean()) ** 2)
    return {
        "R2log": 1 - ss_res / ss_tot,
        "GMFE": 10 ** np.mean(np.abs(e)),
        "RMSLE_ln": np.sqrt(np.mean((e * LN10) ** 2)),
        "RMSLE_log10": np.sqrt(np.mean(e ** 2)),
        "within2fold_pct": 100 * np.mean(np.abs(e) <= np.log10(2)),
        "within3fold_pct": 100 * np.mean(np.abs(e) <= np.log10(3)),
    }


SCALES = {
    "concentration":   (oof.obs + oof.logdose, oof.pred_lgbm + oof.logdose),
    "dose_normalized": (oof.obs, oof.pred_lgbm),
}

pooled_rows, fold_rows = [], []
for scale, (lo, lp) in SCALES.items():
    lo = lo.values; lp = lp.values
    pooled_rows.append({"scale": scale, "n_compounds": oof.compound_id.nunique(),
                        "n_obs": len(oof), **metrics(lo, lp)})
    for k in sorted(oof.fold.unique()):
        m = (oof.fold == k).values
        fold_rows.append({"scale": scale, "fold": int(k),
                          "n_compounds": oof.loc[m, "compound_id"].nunique(),
                          "n_obs": int(m.sum()), **metrics(lo[m], lp[m])})

pooled = pd.DataFrame(pooled_rows)
folds  = pd.DataFrame(fold_rows)

# fold mean / SD (ddof=1) appended as summary rows
summ = []
mcols = ["R2log", "GMFE", "RMSLE_ln", "RMSLE_log10", "within2fold_pct", "within3fold_pct"]
for scale, g in folds.groupby("scale", sort=False):
    summ.append({"scale": scale, "fold": "mean", "n_compounds": g.n_compounds.mean(),
                 "n_obs": g.n_obs.mean(), **g[mcols].mean().to_dict()})
    summ.append({"scale": scale, "fold": "sd_ddof1", "n_compounds": g.n_compounds.std(ddof=1),
                 "n_obs": g.n_obs.std(ddof=1), **g[mcols].std(ddof=1).to_dict()})
    summ.append({"scale": scale, "fold": "total", "n_compounds": g.n_compounds.sum(),
                 "n_obs": g.n_obs.sum(), **{c: np.nan for c in mcols}})
folds_out = pd.concat([folds.astype({"fold": object}), pd.DataFrame(summ)], ignore_index=True)

# ---------------------------------------------------------------------------
# 3. Cross-checks against the original code and the reported numbers
# ---------------------------------------------------------------------------
pc = pooled.set_index("scale").loc["concentration"]
t02 = pd.read_csv(F_T02)
r = t02[(t02.model == "LightGBM") & (t02.split == "scaffold")].iloc[0]
for ours, theirs in [("R2log", "R2_log"), ("GMFE", "GMFE"), ("RMSLE_ln", "RMSLE")]:
    check(f"table02 LightGBM/scaffold {theirs} == recomputed {ours}",
          abs(pc[ours] - r[theirs]) < 1e-9, f"{r[theirs]:.9f} vs {pc[ours]:.9f}")
check("table02 within2x == recomputed", abs(pc["within2fold_pct"] / 100 - r["within2x"]) < 1e-9,
      f"{r['within2x']:.9f} vs {pc['within2fold_pct']/100:.9f}")

if U is not None:  # original utils.py metric functions on the original scale
    yt = 10 ** (oof.obs + oof.logdose).values; yp = 10 ** (oof.pred_lgbm + oof.logdose).values
    check("utils.rmsle uses natural log (== RMSLE_ln)", abs(U.rmsle(yt, yp) - pc["RMSLE_ln"]) < 1e-9,
          f"utils.rmsle={U.rmsle(yt, yp):.6f}")

ref = {  # values to compare against (no data or code changed to match them)
    "manuscript R2log (0.633)": ("R2log", 0.633, 3),
    "manuscript GMFE (4.30)": ("GMFE", 4.30, 2),
    "manuscript RMSLE (1.93)": ("RMSLE_ln", 1.93, 2),
    "manuscript within 2-fold (33%)": ("within2fold_pct", 33, 0),
    "Excel pooled R2log (0.633124)": ("R2log", 0.633124, 6),
    "Excel pooled GMFE (4.298593)": ("GMFE", 4.298593, 6),
}
for name, (col, val, nd) in ref.items():
    check(f"concentration scale vs {name}", round(pc[col], nd) == round(val, nd), f"{pc[col]:.6f}")

fc = folds[folds.scale == "concentration"]
check("Excel fold mean R2log (0.632672)", round(fc.R2log.mean(), 6) == 0.632672, f"{fc.R2log.mean():.6f}")
check("Excel fold SD R2log ddof=1 (0.013019)", round(fc.R2log.std(ddof=1), 6) == 0.013019,
      f"{fc.R2log.std(ddof=1):.6f}")
check("fold n_obs sum = 11,599 and n_compounds sum = 907",
      fc.n_obs.sum() == 11599 and fc.n_compounds.sum() == 907)

# ---------------------------------------------------------------------------
# 4. Write
# ---------------------------------------------------------------------------
pooled.to_csv(OUT / "C6_pooled_metrics.csv", index=False, float_format="%.6f")
folds_out.to_csv(OUT / "C6_fold_metrics.csv", index=False, float_format="%.6f")
pd.DataFrame(checks).to_csv(OUT / "C6_checks.csv", index=False)

pd.set_option("display.width", 200)
print("\nPOOLED\n", pooled.round(6).to_string(index=False))
print("\nFOLDS\n", folds_out.round(6).to_string(index=False))
n_fail = sum(not c["pass"] for c in checks)
print(f"\n{len(checks)} checks, {n_fail} failed")
