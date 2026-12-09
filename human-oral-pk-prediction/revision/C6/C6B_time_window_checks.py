"""
C6B_time_window_checks.py — Task 01-B, read-only fact checks supporting
C6B_time_window_endpoint_audit.md. No model is trained, no NCA analysis is
re-run on predictions; only the stored inputs are inspected.

Run:  LD_LIBRARY_PATH=$CONDA_PREFIX/lib python study/revision/C6/C6B_time_window_checks.py
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
REPO = STUDY.parent
sys.path.insert(0, str(STUDY))
import config as C  # noqa: E402  (read-only)
import utils as U   # noqa: E402  (read-only; nca_from_curve used on OBSERVED data only)

pd.set_option("display.width", 200)
raw  = pd.read_csv(C.PROFILES_CSV)                    # pkr input = digitized source
pc   = pd.read_parquet(C.PROFILES_CLEAN)              # after BLQ floor (build_01.py:97)
cm   = pd.read_parquet(C.COMPOUND_META)
oof  = pd.read_parquet(STUDY / "results/point_oof_scaffold.parquet")
grid = pd.read_parquet(C.GRID_WIDE)
nca  = pd.read_csv(C.NCA_LINEAR).set_index("ID")


def hdr(s): print(f"\n=== {s}")


# ---------------------------------------------------------------------------
hdr("1. Row counts and time ranges at each stage (907 compounds)")
ids = cm.index
r907 = raw[raw.ID.isin(ids)]
pc907 = pc[pc.ID.isin(ids)]
pool = pc907[(pc907.CONC > 0) & (pc907.TIME > 0) & (pc907.TIME <= C.QC_MAX_TIME_H)]
for name, d in [("raw profiles.csv (907)", r907), ("profiles_clean (907)", pc907),
                ("analysis pool 0<t<=72, C>0", pool)]:
    print(f"{name:30s} rows={len(d):6d} cmpd={d.ID.nunique():4d} "
          f"tmin={d.TIME.min():.6g} tmax={d.TIME.max():.6g} "
          f"n(t<=0)={int((d.TIME<=0).sum())} n(t>72)={int((d.TIME>72).sum())} n(C<=0)={int((d.CONC<=0).sum())}")
print("profiles_clean total (all compounds):", len(pc), pc.ID.nunique())
same = len(pool) == len(oof) and np.array_equal(pool.ID.values, oof.compound_id.values)
print("pool == OOF rows in order:", same)

# OOF time window counts: exact TIME vs 10**logt round-trip
t_exact = pool.TIME.values
t_rt = 10 ** oof.logt.values
for lab, t in [("exact TIME", t_exact), ("10**logt (OOF file)", t_rt)]:
    a = (t < 0.25).sum(); b = ((t >= 0.25) & (t <= 24)).sum(); c = (t > 24).sum()
    print(f"OOF window [{lab:20s}] <0.25: {a}  0.25-24: {b}  >24: {c}  total {a+b+c}  "
          f"min={t.min():.6g} max={t.max():.6g}")
print("points with TIME exactly 24.0:", int((t_exact == 24.0).sum()),
      "| of these, 10**logt > 24:", int(((t_exact == 24.0) & (t_rt > 24)).sum()))
print("points with TIME exactly 0.25:", int((t_exact == 0.25).sum()))

# per-fold training/evaluation time range
fold_pt = pool.ID.map(cm.fold_scaffold).values
for k in range(5):
    tr = pool[fold_pt != k]; te = pool[fold_pt == k]
    print(f"fold {k}: train n={len(tr)} t=[{tr.TIME.min():.4g}, {tr.TIME.max():.4g}] | "
          f"test n={len(te)} t=[{te.TIME.min():.4g}, {te.TIME.max():.4g}]")

# ---------------------------------------------------------------------------
hdr("2. Near-zero positive times")
small = pool[pool.TIME < 0.05].copy()
cmax_raw = r907.groupby("ID").CONC.max()
small["C_over_Cmax"] = small.CONC / small.ID.map(cmax_raw)
small["first_in_profile"] = [t == pool[pool.ID == i].TIME.min() for i, t in zip(small.ID, small.TIME)]
print(f"points with 0<t<0.05 h: {len(small)} in {small.ID.nunique()} compounds; "
      f"t<0.01 h: {int((pool.TIME<0.01).sum())}")
print(small.sort_values("TIME").head(15).to_string(index=False))
print("share that are the first point of their profile:", small.first_in_profile.mean().round(3))
print("raw TIME==0 rows (907):", int((r907.TIME == 0).sum()), "| negative:", int((r907.TIME < 0).sum()))

# ---------------------------------------------------------------------------
hdr("3. Per-compound observation end time vs the 24 h grid")
tlast_raw = r907.groupby("ID").TIME.max()
tlast_pool = pool.groupby("ID").TIME.max()
for lab, s in [("raw (pkr input)", tlast_raw), ("analysis pool", tlast_pool)]:
    print(f"{lab:16s} tlast<24: {(s<24).sum()}  ==24: {(s==24).sum()}  24<tlast<=72: {((s>24)&(s<=72)).sum()}  "
          f">72: {(s>72).sum()}  max={s.max():.4g}")
# last finite grid node
G = grid.reindex(ids)
last_node = G.apply(lambda r: C.TIME_GRID[np.where(np.isfinite(r.values))[0].max()], axis=1)
first_node = G.apply(lambda r: C.TIME_GRID[np.where(np.isfinite(r.values))[0].min()], axis=1)
print("grid: compounds with all 12 nodes finite:", int(np.isfinite(G.values).all(1).sum()))
print("grid: last finite node value counts:\n", last_node.value_counts().sort_index().to_string())
print("grid: first finite node value counts:\n", first_node.value_counts().sort_index().to_string())

# ---------------------------------------------------------------------------
hdr("4. Observed AUClast/Cmax/Tmax (cm, from pkr nca_linear.csv) — what range/method")
print("cm.AUClast == nca_linear AUCLST:", np.allclose(cm.AUClast, nca.loc[ids, "AUCLST"], equal_nan=True))
print("cm.Cmax == nca_linear CMAX:", np.allclose(cm.Cmax, nca.loc[ids, "CMAX"], equal_nan=True))


def auc_variants(t, c):
    o = np.argsort(t); t = t[o]; c = c[o]
    # pkr AUCLST: last measurable (positive) concentration
    pos = np.where(c > 0)[0]; t, c = t[:pos.max() + 1], c[:pos.max() + 1]
    tt = np.r_[0.0, t] if t[0] > 0 else t
    cc = np.r_[0.0, c] if t[0] > 0 else c
    lin = np.trapz(cc, tt)
    lin_no0 = np.trapz(c, t)
    lud = U.nca_from_curve(t, c)["AUClast"]          # linear-up/log-down + 0->t1 triangle
    return lin, lin_no0, lud, t[-1]


rows = []
for cid in ids:
    d = r907[r907.ID == cid]
    lin, lin_no0, lud, tl = auc_variants(d.TIME.values.astype(float), d.CONC.values.astype(float))
    rows.append((cid, cm.at[cid, "AUClast"], lin, lin_no0, lud, tl))
A = pd.DataFrame(rows, columns=["ID", "cm_AUClast", "lin_with0", "lin_no0", "linup_logdown", "tlast"]).set_index("ID")
for col in ["lin_with0", "lin_no0", "linup_logdown"]:
    rel = np.abs(A[col] / A.cm_AUClast - 1)
    print(f"cm.AUClast vs {col:14s}: median rel diff {np.nanmedian(rel):.2e}, "
          f"share within 1e-6 = {(rel < 1e-6).mean():.3f}, max {np.nanmax(rel):.3g}")
# Cmax / Tmax from raw points
print("cm.Cmax == max(raw CONC):", np.allclose(cm.Cmax, cmax_raw.reindex(ids)))
tmax_raw = r907.loc[r907.groupby("ID").CONC.idxmax()].set_index("ID").TIME.reindex(ids)
print("cm.Tmax == argmax-time(raw):", np.allclose(cm.Tmax, tmax_raw))
print(f"observed Tmax <0.25 h: {(cm.Tmax<0.25).sum()}  >24 h: {(cm.Tmax>24).sum()}")

# How much of observed AUClast lies beyond 24 h (observed data only, linear trapezoid, pkr-style)
def auc_upto(t, c, tcut):
    o = np.argsort(t); t = t[o]; c = c[o]
    tt = np.r_[0.0, t]; cc = np.r_[0.0, c]
    if tcut < tt[-1]:
        cc_cut = np.interp(tcut, tt, cc); keep = tt < tcut
        tt = np.r_[tt[keep], tcut]; cc = np.r_[cc[keep], cc_cut]
    return np.trapz(cc, tt)
frac = []
for cid in ids:
    d = r907[r907.ID == cid]
    t, c = d.TIME.values.astype(float), d.CONC.values.astype(float)
    if t.max() > 24:
        frac.append(1 - auc_upto(t, c, 24.0) / A.at[cid, "lin_with0"])
frac = np.array(frac)
print(f"compounds with raw tlast>24 h: {len(frac)}; share of their observed AUClast after 24 h "
      f"(linear trapezoid): median {np.median(frac):.3f}, IQR [{np.percentile(frac,25):.3f}, "
      f"{np.percentile(frac,75):.3f}], max {frac.max():.3f}")

# ---------------------------------------------------------------------------
hdr("5. Magnitude m_i: number of points per compound and window")
npts = pool.groupby("ID").size()
print(f"points per compound in pool: median {npts.median():.0f}, range {npts.min()}-{npts.max()}")
m_true = np.load(STUDY / "results/exposure_scalar_true.npy")
m_chk = pool.assign(y=np.log10(pool.CONC / pool.ID.map(cm.Dose).astype(float))).groupby("ID").y.mean().reindex(ids).values
print("exposure_scalar_true == mean log10(C/D) over pool points (0<t<=72):", np.allclose(m_true, m_chk))
print("PCA uses grid rows with all 12 nodes finite:", int(G.dropna().shape[0]))
