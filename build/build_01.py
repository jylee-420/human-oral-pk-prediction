"""build_01.py -> 01_dataset.ipynb

Clean dataset construction for the STUDY. Reads the corrected shared sources
(profiles.csv, nca_linear.csv, mmpk_graph_extract.xlsx), standardizes NCA on
AUClast, excludes >5-fold literature discrepancies (digitization/unit errors),
applies the BLQ floor, interpolates onto the common grid, and writes
compound_meta / profiles_clean / grid_profiles with random & scaffold folds.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _nb import md, code, write_nb

CELLS = []

CELLS.append(md(r"""# 01 · Human oral concentration–time dataset

We assemble a curated set of digitized **human oral** concentration–time profiles,
standardize their non-compartmental (NCA) parameters with `pkr::NCA`, remove
residual digitization/unit errors by literature cross-check, and build the
per-compound table, the point-level profiles, and the common-grid profile matrix
used throughout the study. Concentrations are already unit-unified to ng/mL and
the four historical unit-error compounds have been corrected at source."""))

CELLS.append(code(r"""import sys, os, json, warnings
sys.path.insert(0, os.path.abspath(".."))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import config as C, utils as U
U.set_style(); np.random.seed(C.SEED)

prof = pd.read_csv(C.PROFILES_CSV)                      # ID, TIME, CONC(ng/mL), DOSE, FORM
meta = pd.read_excel(C.META_XLSX).set_index("Compound ID")
nca  = pd.read_csv(C.NCA_LINEAR).set_index("ID").rename(
        columns={"CMAX":"Cmax","TMAX":"Tmax","AUCLST":"AUClast","AUCIFO":"AUCinf","LAMZHL":"t_half"})
print(f"raw: {prof.ID.nunique()} compounds, {len(prof)} points | NCA status:",
      nca["status"].value_counts().to_dict())
"""))

CELLS.append(md(r"""## 1 · Extraction quality vs the literature (type-matched)

We compare the pkr::NCA values (from the digitized curves) with the curated
literature values, matching the AUC integration type. Large disagreements are
**digitization/unit errors**, not NCA artifacts; we quantify quality before and
after removing them."""))

CELLS.append(code(r"""auc_type = meta["AUC Type"].astype(str).str.strip().str.lower()
is_last  = auc_type.str.startswith("last")

df = pd.DataFrame(index=nca.index)
df["Cmax_pkr"]  = nca["Cmax"];   df["Cmax_lit"]  = meta["Cmax [ng/mL]"]
df["Tmax_pkr"]  = nca["Tmax"];   df["Tmax_lit"]  = meta["Tmax [h]"]
df["thalf_pkr"] = nca["t_half"]; df["thalf_lit"] = meta["t1/2 [h]"]
df["AUC_pkr"]   = np.where(df.index.map(is_last).fillna(False), nca["AUClast"], nca["AUCinf"])
df["AUC_lit"]   = meta["AUC [ng*h/mL]"]
fe = lambda a, b: np.maximum(a/b, b/a)
df["Cmax_FE"] = fe(df.Cmax_pkr, df.Cmax_lit)
df["AUC_FE"]  = fe(df.AUC_pkr,  df.AUC_lit)

def quality(mask):
    rows = []
    for name, a, b in [("Cmax", df.Cmax_pkr[mask], df.Cmax_lit[mask]),
                       ("AUC (type-matched)", df.AUC_pkr[mask], df.AUC_lit[mask]),
                       ("Tmax", df.Tmax_pkr[mask], df.Tmax_lit[mask]),
                       ("t1/2", df.thalf_pkr[mask], df.thalf_lit[mask])]:
        rows.append({"param": name, **U.metric_block(b, a)})
    return pd.DataFrame(rows).set_index("param")

bad = ((df.Cmax_FE > C.QC_DISCREPANCY_FOLD) | (df.AUC_FE > C.QC_DISCREPANCY_FOLD)).fillna(False)
qpre  = quality(pd.Series(True, index=df.index))
qpost = quality(~bad)
qpost.round(3).to_csv(C.RESULTS / "table01_extraction_quality.csv")
qpre.round(3).to_csv(C.RESULTS / "table01_extraction_quality_preQC.csv")
print("PRE-QC (incl. errors):"); print(qpre[["GMFE","within2x","n"]].round(3))
print("\nPOST-QC (retained) — headline:"); print(qpost[["GMFE","RMSLE","within2x","n"]].round(3))
"""))

CELLS.append(md(r"""## 2 · QC exclusion and coverage

Remove compounds whose Cmax **or** type-matched AUC differs from the literature
by more than 5-fold, then require at least 4 usable grid nodes in 0.25–24 h."""))

CELLS.append(code(r"""excl = df[bad].join(meta[["Compound Name"]]).assign(
    Cmax_profile=df.Cmax_pkr[bad], Cmax_lit=df.Cmax_lit[bad],
    AUC_profile=df.AUC_pkr[bad], AUC_lit=df.AUC_lit[bad])[
    ["Compound Name","Cmax_profile","Cmax_lit","Cmax_FE","AUC_profile","AUC_lit","AUC_FE"]
    ].sort_values("Cmax_FE", ascending=False)
excl.round(3).to_csv(C.RESULTS / "table01_excluded.csv")
keep_ids = [i for i in nca.index if not bad.get(i, False)]
print(f"excluded by >5-fold literature discrepancy: {int(bad.sum())}  ->  {len(keep_ids)} remain")
"""))

CELLS.append(code(r"""# BLQ floor + grid interpolation on the retained compounds
prof_keep = prof[prof.ID.isin(keep_ids)].copy()
cmax_by_id = prof_keep.groupby("ID").CONC.transform("max")
n0 = len(prof_keep)
prof_keep = prof_keep[prof_keep.CONC >= C.QC_FLOOR_FRAC * cmax_by_id].copy()
print(f"BLQ floor ({C.QC_FLOOR_FRAC:g}x Cmax): dropped {n0-len(prof_keep)} of {n0} points "
      f"({100*(n0-len(prof_keep))/n0:.1f}%)")

grid_rows, ok_ids = [], []
for cid, g in prof_keep.groupby("ID"):
    g = g[(g.TIME > 0) & (g.TIME <= C.QC_MAX_TIME_H) & (g.CONC > 0)]
    if g.TIME.nunique() < C.QC_MIN_POINTS: continue
    yv = U.interp_to_grid(g.TIME.values, g.CONC.values)
    if np.isfinite(yv).sum() < C.QC_MIN_GRID_COVER: continue
    grid_rows.append(yv); ok_ids.append(cid)
grid = pd.DataFrame(grid_rows, index=ok_ids, columns=[f"t{t:g}" for t in C.TIME_GRID])
grid.index.name = "compound_id"
print(f"final analysis set: {len(ok_ids)} compounds x {grid.shape[1]} grid nodes")
print(f"CONSORT: {prof.ID.nunique()} - {int(bad.sum())} (discrepancy) "
      f"- {len(keep_ids)-len(ok_ids)} (coverage) = {len(ok_ids)}")
"""))

CELLS.append(md(r"""## 3 · Per-compound table, descriptors, mechanistic flags, and CV folds

We assemble `compound_meta` with SMILES, interpretable physicochemical
descriptors, standardized NCA parameters, literature bioavailability (F), the
prodrug flag, and two frozen compound-level 5-fold split policies: random and
scaffold (Bemis–Murcko, the stricter generalization test)."""))

CELLS.append(code(r"""mcols = {"SMILES":"SMILES","Compound Name":"name","Dose [mg]":"Dose",
         "MW":"MW","cLogP":"cLogP","HBD":"HBD","HBA":"HBA","TPSA":"TPSA","nRotB":"nRotB",
         "F [%]":"F_pct","Prodrug":"Prodrug","Formulation":"Formulation","Category":"Category",
         "PMID":"PMID","Publication Year":"Year"}
cm = meta.loc[ok_ids, [c for c in mcols if c in meta.columns]].rename(columns=mcols)
for col in ["Cmax","Tmax","AUClast","AUCinf","t_half"]:
    cm[col] = nca.loc[ok_ids, col].values
cm["AUC_type"] = np.where(pd.Series(ok_ids).map(is_last).fillna(False).values, "last", "inf")
cm["Cmax_lit"] = meta.loc[ok_ids, "Cmax [ng/mL]"].values
cm["AUC_lit"]  = meta.loc[ok_ids, "AUC [ng*h/mL]"].values
cm.index.name = "compound_id"

smiles = cm["SMILES"].tolist()
cm["fold_random"]   = U.random_folds(len(cm))
cm["fold_scaffold"] = U.scaffold_folds(smiles)
cm["is_prodrug"]    = cm["Prodrug"].notna() & (cm["Prodrug"].astype(str).str.lower() != "none")
cm["low_F"]         = cm["F_pct"] < C.LOW_F_THRESHOLD
cm["mech_flag"]     = cm["is_prodrug"] | cm["low_F"]
n_scaf = pd.Series([U.murcko_scaffold(s) for s in smiles]).nunique()
print(f"{len(cm)} compounds | {n_scaf} scaffolds | prodrug {int(cm.is_prodrug.sum())} | "
      f"low-F {int(cm.low_F.sum())} | mech-flag {int(cm.mech_flag.sum())}")
print("random fold sizes:", np.bincount(cm.fold_random)); print("scaffold fold sizes:", np.bincount(cm.fold_scaffold))
"""))

CELLS.append(code(r"""prof_keep.to_parquet(C.PROFILES_CLEAN)
grid.to_parquet(C.GRID_WIDE)
cm.to_parquet(C.COMPOUND_META)
print("saved:", C.PROFILES_CLEAN.name, C.GRID_WIDE.name, C.COMPOUND_META.name)
print(f"  {len(cm)} compounds, {len(prof_keep)} points, grid {grid.shape[1]} nodes")
"""))

CELLS.append(md("## 4 · Dataset overview"))
CELLS.append(code(r"""fig, ax = plt.subplots(2, 2, figsize=(11, 8))
npts = prof_keep.groupby("ID").size()
ax[0,0].hist(npts, bins=30, color=C.PALETTE["primary"], alpha=0.85)
ax[0,0].set_xlabel("Sampling points per compound"); ax[0,0].set_ylabel("Compounds"); ax[0,0].set_title("Profile density")
ax[0,1].hist(prof_keep.TIME.clip(upper=48), bins=40, color=C.PALETTE["light"])
ax[0,1].set_xlabel("Sampling time (h)"); ax[0,1].set_ylabel("Points"); ax[0,1].set_title("Time coverage")
ax[1,0].hist(np.log10(cm.Dose.astype(float).clip(lower=0.1)), bins=30, color=C.PALETTE["primary"], alpha=0.85)
ax[1,0].set_xlabel("log10 Dose (mg)"); ax[1,0].set_ylabel("Compounds"); ax[1,0].set_title("Dose range")
for cid in cm.sample(min(40, len(cm)), random_state=C.SEED).index:
    g = prof_keep[prof_keep.ID == cid].sort_values("TIME")
    ax[1,1].plot(g.TIME, g.CONC, color=C.PALETTE["primary"], alpha=0.15)
ax[1,1].set_yscale("log"); ax[1,1].set_xlim(0, 24)
ax[1,1].set_xlabel("Time (h)"); ax[1,1].set_ylabel("Conc (ng/mL)"); ax[1,1].set_title("Example profiles (n=40)")
fig.suptitle("Human oral concentration–time dataset", y=1.01, fontweight="bold")
fig.tight_layout(); fig.savefig(C.FIGURES / "fig01_overview.png"); plt.show()
"""))

write_nb(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "01_dataset.ipynb"), CELLS)
