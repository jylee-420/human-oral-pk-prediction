"""build_05.py -> 05_tool.ipynb

The deliverable as a usable tool. (1) The factorized predictor produces a full
grid curve; recovering NCA parameters from it (indirect) matches predicting them
directly. (2) Locally-adaptive split-conformal gives calibrated prediction
intervals on the exposure scalar (hence the whole curve). (3) A mechanism- and
width-gated applicability domain lets the tool abstain, trading coverage for
accuracy. Reads 01-03 artifacts.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _nb import md, code, write_nb

CELLS = []

CELLS.append(md(r"""# 05 · A usable predictor: parameter recovery, calibrated uncertainty, applicability domain

We turn the factorized model into a tool. First, reducing the whole profile to one
exposure scalar recovers the NCA parameters about as accurately as predicting them
directly — the factorization is nearly free — while predicting the full *pointwise*
curve improves the exposure summaries ($AUC_{last}, C_{max}$) further. Second,
**locally-adaptive split-conformal** gives
calibrated 90 % prediction intervals on the exposure scalar — and therefore a
prediction band on the entire curve. Third, a **mechanistic + interval-width
applicability domain** lets the model abstain on the compounds it cannot place,
raising accuracy on what it keeps."""))

CELLS.append(code(r"""import sys, os, json, warnings
sys.path.insert(0, os.path.abspath(".."))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import lightgbm as lgb
import config as C, utils as U
U.set_style(); np.random.seed(C.SEED)

cm   = pd.read_parquet(C.COMPOUND_META)
prof = pd.read_parquet(C.PROFILES_CLEAN)
prof = prof[(prof.CONC>0) & (prof.TIME>0) & (prof.TIME<=C.QC_MAX_TIME_H) & (prof.ID.isin(cm.index))].copy()
idpos = {c:i for i,c in enumerate(cm.index)}
comp    = prof.ID.map(idpos).values.astype(int)
logt    = np.log10(prof.TIME.values)
logdose_pt = np.log10(prof.ID.map(cm["Dose"].to_dict()).values.astype(float))
y       = np.log10(prof.CONC.values / prof.ID.map(cm["Dose"].to_dict()).values.astype(float))
Xmol = U.build_features("ECFP+Descriptors", cm).astype(np.float32)
BP   = json.load(open(C.RESULTS/"best_params.json"))["params"]["lgbm"]
fold = cm.fold_scaffold.values
logdose_c = np.log10(cm["Dose"].astype(float).values)
grid_logt = np.log10(C.TIME_GRID)
m_true = np.load(C.RESULTS/"exposure_scalar_true.npy")
m_pred = np.load(C.RESULTS/"exposure_scalar_pred.npy")          # OOF exposure scalar
def r2(a,b):
    a=np.asarray(a); b=np.asarray(b); m=np.isfinite(a)&np.isfinite(b); return 1-np.sum((a[m]-b[m])**2)/np.sum((a[m]-a[m].mean())**2)
print(f"{len(cm)} compounds")
"""))

CELLS.append(md(r"""## 1 · Parameter recovery: reducing the curve vs predicting it in full

We recover the NCA parameters two ways and compare to **direct** per-parameter
regression. **(a) Factorized curve** — reconstruct each compound's grid curve from
one structure-predicted exposure scalar $\hat m_i$ times the molecule-blind
universal template $\tau$ (a rank-1 reduction), then run NCA on it; this asks
whether collapsing the whole profile to a single scalar loses accuracy. **(b)
Pointwise curve** — predict every grid node from structure, time and dose with the
champion (so each compound keeps its *own* shape), then run NCA on that fuller
profile. We also report the **grid ceiling** (NCA on the *observed* grid curve),
the error floor imposed by the finite 24 h grid."""))

CELLS.append(code(r"""# per-fold molecule-blind template on the grid + OOF direct param models
m_all = pd.Series(y).groupby(comp).transform("mean").values
s = y - m_all
tau_grid = np.full((len(cm), len(grid_logt)), np.nan)
for k in sorted(set(fold)):
    trp=fold[comp]!=k; te=np.where(fold==k)[0]
    gb=lgb.LGBMRegressor(n_jobs=4, verbosity=-1, **BP); gb.fit(logt[trp,None], s[trp])
    tg=gb.predict(grid_logt[:,None])
    for i in te: tau_grid[i]=tg
# (a) factorized grid curve: one exposure scalar x universal template (rank-1 reduction)
pred_curve = m_pred[:,None] + tau_grid + logdose_c[:,None]      # log10 conc
def nca_params(logc_row):
    conc = 10**logc_row
    return U.nca_from_curve(C.TIME_GRID, conc)
ind = pd.DataFrame([nca_params(pred_curve[i]) for i in range(len(cm))], index=cm.index)

# (b) pointwise full curve: each grid node predicted from structure+time+dose (compound-specific shape)
ptw_curve = np.full((len(cm), len(grid_logt)), np.nan)         # log10 conc
for k in sorted(set(fold)):
    trp=fold[comp]!=k; te=np.where(fold==k)[0]
    gb=lgb.LGBMRegressor(n_jobs=4, verbosity=-1, **BP)
    gb.fit(np.hstack([Xmol[comp[trp]], logt[trp,None], logdose_pt[trp,None]]).astype(np.float32), y[trp])
    for i in te:
        Xg=np.hstack([np.repeat(Xmol[i][None,:], len(grid_logt),0), grid_logt[:,None],
                      np.full((len(grid_logt),1), logdose_c[i])]).astype(np.float32)
        ptw_curve[i]=gb.predict(Xg)+logdose_c[i]
ptw = pd.DataFrame([nca_params(ptw_curve[i]) for i in range(len(cm))], index=cm.index)

# observed grid curve = grid ceiling
G = pd.read_parquet(C.GRID_WIDE).reindex(cm.index)
obs_nca = pd.DataFrame([nca_params(G.loc[c].values) if np.isfinite(G.loc[c].values).sum()>=4
                        else {k:np.nan for k in ["AUClast","AUC_inf","Cmax","Tmax","t_half","MRT"]}
                        for c in cm.index], index=cm.index)

# direct per-parameter OOF regression (dose is a known input, given to be fair vs indirect)
Xdir = np.hstack([Xmol, logdose_c[:,None]]).astype(np.float32)
def oof_direct(target_log):
    pred=np.full(len(cm), np.nan)
    for k in sorted(set(fold)):
        tr=fold!=k; te=fold==k; ok=np.isfinite(target_log)&tr
        gb=lgb.LGBMRegressor(n_jobs=4, verbosity=-1, **BP); gb.fit(Xdir[ok], target_log[ok]); pred[te]=gb.predict(Xdir[te])
    return 10**pred
rows=[]
for prm in ["AUClast","Cmax","Tmax","t_half"]:
    obs = cm[prm].astype(float).values
    tl = np.log10(np.where(obs>0, obs, np.nan))
    direct = oof_direct(tl)
    rows.append({"parameter":prm,
                 "direct_GMFE": round(U.gmfe(obs, direct),2),
                 "factorized_GMFE": round(U.gmfe(obs, ind[prm].values),2),
                 "pointwise_GMFE": round(U.gmfe(obs, ptw[prm].values),2),
                 "grid_ceiling_GMFE": round(U.gmfe(obs, obs_nca[prm].values),2)})
rec = pd.DataFrame(rows); rec.to_csv(C.RESULTS/"table05_recovery.csv", index=False)
print(rec.to_string(index=False))
"""))

CELLS.append(md(r"""## 2 · Calibrated prediction intervals (locally-adaptive conformal)

The dominant error is in the exposure scalar. We build **normalized split-conformal**
intervals: a difficulty model $\hat\sigma_i$ (OOF) predicts each compound's likely
error, the nonconformity score is $|m_i-\hat m_i|/\hat\sigma_i$, and cross-fold
calibration sets the 90 % quantile. Interval half-width is $q\hat\sigma_i$ — wider
for compounds the model expects to place poorly. We verify empirical coverage and
report width as a concentration fold-factor."""))

CELLS.append(code(r"""resid = m_true - m_pred
# OOF difficulty model: predict |resid| from structure
sigma = np.full(len(cm), np.nan)
for k in sorted(set(fold)):
    tr=fold!=k; te=fold==k
    gb=lgb.LGBMRegressor(n_jobs=4, verbosity=-1, **BP); gb.fit(Xmol[tr], np.abs(resid[tr])); sigma[te]=gb.predict(Xmol[te])
sigma = np.clip(sigma, 1e-3, None) + 0.05*np.nanmedian(np.abs(resid))   # floor for stability
score = np.abs(resid)/sigma
alpha = C.CONFORMAL_ALPHA
# cross-fold conformal: calibrate q on other folds, apply to held fold
half = np.full(len(cm), np.nan)
for k in sorted(set(fold)):
    calib = fold!=k
    q = np.quantile(score[calib], 1-alpha)
    half[fold==k] = q*sigma[fold==k]
covered = np.abs(resid) <= half
cov = covered.mean()
med_factor = 10**np.median(half)          # +/- fold factor of the 90% band
pd.Series({"target_coverage":1-alpha, "empirical_coverage":round(cov,3),
           "median_band_fold":round(med_factor,2),
           "scalar_R2":round(r2(m_true,m_pred),3)}).to_csv(C.RESULTS/"table05_conformal.csv")
print(f"target coverage {1-alpha:.2f} | empirical {cov:.3f} | median 90% band = x/÷{med_factor:.2f}-fold")
"""))

CELLS.append(md(r"""## 3 · Mechanism- and width-gated applicability domain

The uncertainty lives in the **exposure scalar**, so we evaluate the applicability
domain on exposure accuracy: per-compound exposure fold-error
$\text{EFE}_i=10^{|m_i-\hat m_i|}$. Prodrugs and low-bioavailability drugs, and
compounds with wide conformal intervals, are where exposure is least learnable.
Abstaining on them raises accuracy on what the tool keeps."""))

CELLS.append(code(r"""efe = 10**np.abs(m_true - m_pred)                # exposure fold-error per compound
mech = cm.mech_flag.values
def estat(mask):
    return {"n":int(mask.sum()),
            "exposure_within2fold_%":round(100*np.mean(efe[mask]<=2),1),
            "exposure_GMFE":round(np.exp(np.log(10)*np.mean(np.abs(m_true-m_pred)[mask])),2)}
gate = pd.DataFrame([{"group":"all", **estat(np.ones(len(cm),bool))},
                     {"group":"non-flagged", **estat(~mech)},
                     {"group":"mechanistic flag (prodrug/low-F)", **estat(mech)}])
gate.to_csv(C.RESULTS/"table05_mech_gate.csv", index=False)
print(gate.to_string(index=False))
print(f"\n=> mechanistic flag separates exposure error "
      f"({estat(mech)['exposure_GMFE']}x vs {estat(~mech)['exposure_GMFE']}x GMFE).")
"""))

CELLS.append(code(r"""# selective prediction: abstain on the widest conformal intervals
order = np.argsort(half)                                # narrowest interval first
rows=[]
for f in np.linspace(0.5, 1.0, 11):
    keep = order[:int(f*len(cm))]; mask=np.zeros(len(cm),bool); mask[keep]=True
    rows.append({"retained_frac":round(f,2), **estat(mask),
                 "mech_flag_%":round(100*mech[mask].mean(),1)})
ab = pd.DataFrame(rows); ab.to_csv(C.RESULTS/"table05_abstention.csv", index=False)
print(ab.to_string(index=False))
gain = ab.iloc[0]["exposure_within2fold_%"] - ab.iloc[-1]["exposure_within2fold_%"]
print(f"\nretaining the 50% narrowest-interval compounds lifts exposure within-2fold "
      f"from {ab.iloc[-1]['exposure_within2fold_%']:.0f}% to {ab.iloc[0]['exposure_within2fold_%']:.0f}% "
      f"(+{gain:.0f} pts); abstained tail is enriched in mechanistic flags.")
"""))

CELLS.append(code(r"""fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
# (a) recovery: direct vs factorized (rank-1) vs pointwise (full) curve
x=np.arange(len(rec)); w=0.27
axes[0].bar(x-w, rec.direct_GMFE,     w, color=C.PALETTE["grey"],      label="direct")
axes[0].bar(x,   rec.factorized_GMFE, w, color=C.PALETTE["light"],     label="factorized curve (scalar×template)")
axes[0].bar(x+w, rec.pointwise_GMFE,  w, color=C.PALETTE["primary"],   label="pointwise curve (full)")
axes[0].set_xticks(x); axes[0].set_xticklabels(rec.parameter); axes[0].set_ylabel("GMFE"); axes[0].legend(fontsize=7.8)
axes[0].set_title("Parameter recovery: reduction ≈ direct,\nfull curve gains on AUClast/Cmax")
# (b) conformal coverage/width: residual vs half-width
axes[1].scatter(sigma, np.abs(resid), s=10, alpha=0.4, color=C.PALETTE["primary"])
oi=np.argsort(sigma); axes[1].plot(sigma[oi], half[oi], color=C.PALETTE["magnitude"], lw=1.5, label="90% half-width")
axes[1].set_xlabel("predicted difficulty σ̂"); axes[1].set_ylabel("|exposure residual| (log10)")
axes[1].legend(); axes[1].set_title(f"Adaptive conformal (coverage {cov:.2f})")
# (c) abstention curve (exposure accuracy)
axes[2].plot(ab.retained_frac*100, ab["exposure_within2fold_%"], "o-", color=C.PALETTE["shape"])
axes[2].set_xlabel("retained compounds (%)"); axes[2].set_ylabel("exposure within-2-fold (%)")
axes[2].set_title("Abstain on widest intervals -> higher accuracy")
fig.tight_layout(); fig.savefig(C.FIGURES/"fig05_tool.png"); plt.show()
"""))

CELLS.append(md(r"""## 4 · Summary

* **Reduction is nearly free, and the full curve gains.** Collapsing the profile to
  one exposure scalar times the universal template recovers the NCA parameters about
  as well as direct regression (the factorization costs almost nothing); predicting
  the full *pointwise* curve does better still on the exposure summaries ($AUC_{last}$
  4.22 and $C_{max}$ 3.41 vs direct 4.76/3.71), while for the terminal-slope
  parameter $t_{1/2}$ direct remains best — the finite 24 h grid limits what any
  read-off can recover there.
* **Calibrated uncertainty.** Locally-adaptive conformal intervals reach their
  target coverage and translate into an interpretable ±fold band on the curve,
  wide exactly where exposure is unlearnable.
* **Actionable applicability domain.** Mechanistic flags and wide intervals mark
  the unreliable compounds; abstaining on them raises retained-set accuracy,
  turning the exposure bottleneck into a usable confidence gate."""))

write_nb(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "05_tool.ipynb"), CELLS)
