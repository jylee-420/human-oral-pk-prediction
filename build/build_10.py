"""build_10.py -> 10_when_curve.ipynb

Add-only companion to NB09 (does not modify NB08/NB09). NB09 asked *when* the whole
curve is worth predicting along the DATA-QUANTITY axis (curve wins when data is
scarce). Here we hold data fixed (full scaffold OOF) and ask the same question along
the TARGET and COMPOUND axes — but with a RIGOROUS, a-priori notion of "which
compounds". Rather than bucketing by prediction error (which is circular), we ask
whether observable, pre-specified compound properties — chemical applicability
domain (nearest-neighbour Tanimoto to the training set), descriptor-space distance,
profile sampling, shape regularity, and the mechanistic flag — predict where the
curve route beats direct-summary regression. The honest result: generic chemical
outlierness barely predicts it (multivariate R^2 ~= 0.01); the one robust a-priori
criterion is the mechanistic flag (prodrug / low bioavailability). Reads 01-02.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _nb import md, code, write_nb

CELLS = []

CELLS.append(md(r"""# 10 · When is the curve worth it, and what makes a compound "easy"?

NB09 answered *when* the whole curve pays off along the **data-quantity** axis. Here
we fix data (full scaffold OOF) and ask along the **target** and **compound** axes.
The compound axis needs care: calling a compound "easy" *because the model predicts
it well* is circular. So we define difficulty **a priori** — from observable
properties fixed before any prediction — and test whether they decide the
curve-vs-direct outcome:

* **applicability domain** — nearest-neighbour ECFP Tanimoto similarity to the
  training set (chemical familiarity), and descriptor-space distance to the training
  centroid;
* **profile sampling** — grid nodes covered;
* **shape regularity** — correlation of the centered profile with the universal
  template;
* **mechanistic flag** — prodrug / low-bioavailability.

We reuse the two routes of NB09 — a single **curve-based** model (pointwise LightGBM
→ predicted profile → read off $AUC_{last},C_{max},T_{max}$) versus a
**direct-summary** LightGBM per parameter — and ask which *a-priori* properties, if
any, predict where the curve wins. The answer sharpens the decision rule and, in
particular, gives a concrete definition of "easy"."""))

CELLS.append(code(r"""import sys, os, json, warnings
sys.path.insert(0, os.path.abspath(".."))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import lightgbm as lgb
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression
import config as C, utils as U
U.set_style(); np.random.seed(C.SEED)

cm   = pd.read_parquet(C.COMPOUND_META)
prof = pd.read_parquet(C.PROFILES_CLEAN)
prof = prof[(prof.CONC>0)&(prof.TIME>0)&(prof.TIME<=C.QC_MAX_TIME_H)&(prof.ID.isin(cm.index))].copy()
idpos = {c:i for i,c in enumerate(cm.index)}
comp    = prof.ID.map(idpos).values.astype(int)
logt    = np.log10(prof.TIME.values).astype(np.float32)
logdose = np.log10(prof.ID.map(cm["Dose"].to_dict()).values.astype(float)).astype(np.float32)
y       = np.log10(prof.CONC.values/prof.ID.map(cm["Dose"].to_dict()).values.astype(float)).astype(np.float32)
Xmol = U.build_features("ECFP+Descriptors", cm).astype(np.float32)
ECFP = U.build_features("ECFP", cm).astype(np.float32)          # bits for Tanimoto AD
logdose_c = np.log10(cm["Dose"].astype(float).values).astype(np.float32)
fold = cm.fold_scaffold.values
BP = json.load(open(C.RESULTS/"best_params.json"))["params"]["lgbm"]
grid = C.TIME_GRID; glogt = np.log10(grid).astype(np.float32)
PARAMS = ["AUClast","Cmax","Tmax"]; N = len(cm)
print(f"{len(cm)} compounds | {len(prof)} points | grid nodes {len(grid)}")
"""))

CELLS.append(md(r"""## 1 · Two routes, the per-compound scorecard, and a-priori difficulty

Routes as in NB09. For every compound we record each route's absolute log-fold error
$|\log_{10}(\text{pred}/\text{obs})|$. In the *same* scaffold-OOF loop we compute the
a-priori applicability-domain measures against the training fold only: nearest-neighbour
(and top-5 mean) ECFP **Tanimoto** similarity, and standardized **descriptor distance**
to the training centroid. These are honest — they use no test labels and no
predictions."""))

CELLS.append(code(r"""def curve_exposure(tr_c, te_c):
    ptr = tr_c[comp]
    Xp = np.hstack([Xmol[comp[ptr]], logt[ptr,None], logdose[ptr,None]]).astype(np.float32)
    m = lgb.LGBMRegressor(n_jobs=4, verbosity=-1, **BP); m.fit(Xp, y[ptr])
    te = np.where(te_c)[0]
    Xg = np.vstack([np.hstack([np.repeat(Xmol[ci][None,:], len(grid),0), glogt[:,None],
                               np.full((len(grid),1), logdose_c[ci])]) for ci in te]).astype(np.float32)
    P = m.predict(Xg).reshape(len(te), len(grid))
    out = {p: np.full(len(te), np.nan) for p in PARAMS}
    for r,ci in enumerate(te):
        nca = U.nca_from_curve(grid, 10**(P[r]+logdose_c[ci]))
        for p in PARAMS: out[p][r] = nca[p]
    return te, out

def scalar_exposure(tr_c, te_c):
    Xc = np.hstack([Xmol, logdose_c[:,None]]).astype(np.float32); te = np.where(te_c)[0]
    out = {}
    for p in PARAMS:
        tl = np.log10(cm[p].astype(float).values); ok = tr_c & np.isfinite(tl)
        m = lgb.LGBMRegressor(n_jobs=4, verbosity=-1, **BP); m.fit(Xc[ok], tl[ok])
        out[p] = 10**m.predict(Xc[te])
    return te, out

cur = {p: np.full(N, np.nan) for p in PARAMS}; dir_ = {p: np.full(N, np.nan) for p in PARAMS}
nn_tan  = np.full(N, np.nan)   # nearest-neighbour Tanimoto to training set  (higher = more in-domain)
knn_tan = np.full(N, np.nan)   # mean top-5 Tanimoto
desc_d  = np.full(N, np.nan)   # descriptor z-distance to training centroid  (higher = more out-of-domain)
DZ = cm[C.PHYSCHEM].astype(float).values
for k in sorted(set(fold)):
    tr_c = fold!=k; te_c = fold==k; te = np.where(te_c)[0]; tri = np.where(tr_c)[0]
    _, cv = curve_exposure(tr_c, te_c); _, sv = scalar_exposure(tr_c, te_c)
    for p in PARAMS: cur[p][te]=cv[p]; dir_[p][te]=sv[p]
    A=ECFP[te]; B=ECFP[tri]; sa=A.sum(1); sb=B.sum(1); dot=A@B.T
    tan = dot/(sa[:,None]+sb[None,:]-dot+1e-9)
    nn_tan[te]=tan.max(1); knn_tan[te]=np.sort(tan,1)[:,-5:].mean(1)
    mu=DZ[tri].mean(0); sd=DZ[tri].std(0)+1e-9; desc_d[te]=np.sqrt((((DZ[te]-mu)/sd)**2).sum(1))

afe = lambda obs,pred: np.abs(np.log10(pred/obs))
gmfe_fe = lambda fe: float(np.exp(np.log(10)*np.mean(fe)))
FE = {p: {"cur": afe(cm[p].astype(float).values, cur[p]),
          "dir": afe(cm[p].astype(float).values, dir_[p])} for p in PARAMS}

def boot_p_paired(a, b, B=3000, seed=C.SEED):
    # paired compound bootstrap p for mean(b-a) != 0, on aligned per-compound arrays
    ok=np.isfinite(a)&np.isfinite(b); d=(b-a)[ok]; n=len(d); rng=np.random.RandomState(seed)
    dd=np.array([d[rng.randint(0,n,n)].mean() for _ in range(B)])
    return 2*min((dd<=0).mean(),(dd>=0).mean())

def boot_p_twogroup(x, g, B=3000, seed=C.SEED):
    # bootstrap p that mean(x|g) != mean(x|~g)
    a=x[np.isfinite(x)&g]; b=x[np.isfinite(x)&(~g)]; rng=np.random.RandomState(seed)
    dd=np.array([a[rng.randint(0,len(a),len(a))].mean()-b[rng.randint(0,len(b),len(b))].mean() for _ in range(B)])
    return 2*min((dd<=0).mean(),(dd>=0).mean())

# exogenous stratifiers
npts   = np.bincount(comp, minlength=N).astype(float)
G      = pd.read_parquet(C.GRID_WIDE).reindex(cm.index).values
ncover = np.isfinite(G).sum(1).astype(float)
Gc     = G - np.nanmean(G, axis=1, keepdims=True); templ = np.nanmean(Gc, axis=0)
shape_reg = np.full(N, np.nan)
for i in range(N):
    m = np.isfinite(Gc[i])
    if m.sum()>=4 and np.nanstd(Gc[i,m])>1e-9: shape_reg[i]=np.corrcoef(Gc[i,m],templ[m])[0,1]
mech = cm["mech_flag"].values.astype(bool) if "mech_flag" in cm.columns else np.zeros(N,bool)
print(f"AD built | NN-Tanimoto median {np.nanmedian(nn_tan):.2f} [{np.nanmin(nn_tan):.2f},{np.nanmax(nn_tan):.2f}]")
"""))

CELLS.append(md(r"""## 2 · Axis 1 — which summary? Curve helps exposure, not timing

$AUC_{last}$ (an integral) and $C_{max}$ (the peak) draw on the whole profile;
$T_{max}$ is pure timing. We report each route's GMFE and the compound share on which
the curve route wins."""))

CELLS.append(code(r"""rows=[]
for p in PARAMS:
    ok=np.isfinite(FE[p]["cur"])&np.isfinite(FE[p]["dir"])
    rows.append({"summary":p, "curve_GMFE":round(gmfe_fe(FE[p]["cur"][ok]),2),
                 "direct_GMFE":round(gmfe_fe(FE[p]["dir"][ok]),2),
                 "curve_win_pct":round(100*np.mean(FE[p]["cur"][ok]<FE[p]["dir"][ok]),0),
                 "boot_p_curve_vs_direct":round(boot_p_paired(FE[p]["cur"], FE[p]["dir"]),4), "n":int(ok.sum())})
by_target=pd.DataFrame(rows); by_target.to_csv(C.RESULTS/"table10_by_target.csv", index=False)
print(by_target.to_string(index=False))
print("\n=> AUClast/Cmax significantly favour the curve (paired compound bootstrap); Tmax is a tie — pure timing needs no curve.")
"""))

CELLS.append(md(r"""## 3 · Axis 2 — which compounds? A rigorous, a-priori test

Define the per-compound **curve advantage** $\delta = |\text{err}|_{\text{direct}} -
|\text{err}|_{\text{curve}}$ ($\delta>0$ ⇒ curve wins). We ask: do the a-priori
properties predict $\delta$? First the honest negative — Spearman correlations of
$\delta$ with each property, plus the multivariate $R^2$ of *all* properties on
$\delta$. Then the one criterion that survives: the mechanistic flag, checked with
outlier-robust **medians** and win-rates so it is not an artifact of a few large
errors."""))

CELLS.append(code(r"""feats = {"NN_Tanimoto":nn_tan, "kNN5_Tanimoto":knn_tan, "desc_dist":desc_d,
         "grid_cover":ncover, "shape_reg":shape_reg, "mech_flag":mech.astype(float)}
corr_rows=[]
for p in ["AUClast","Cmax"]:
    delta = FE[p]["dir"] - FE[p]["cur"]
    for fn,fv in feats.items():
        ok=np.isfinite(delta)&np.isfinite(fv)
        rho,pv = spearmanr(fv[ok], delta[ok])
        corr_rows.append({"param":p,"feature":fn,"spearman_rho":round(float(rho),3),
                          "p_value":float(f"{pv:.1e}"),"significant":pv<0.05})
    # multivariate R^2 of all a-priori features on delta
    F = np.column_stack([feats[k] for k in feats]); ok=np.isfinite(delta)&np.all(np.isfinite(F),1)
    Z=(F[ok]-F[ok].mean(0))/(F[ok].std(0)+1e-9); r2=LinearRegression().fit(Z,delta[ok]).score(Z,delta[ok])
    corr_rows.append({"param":p,"feature":"[ALL: multivariate R2]","spearman_rho":round(float(r2),3),
                      "p_value":np.nan,"significant":False})
apri=pd.DataFrame(corr_rows); apri.to_csv(C.RESULTS/"table10_apriori.csv", index=False)
print(apri.to_string(index=False))
print("\n=> chemical distance / sampling / shape barely move δ (multivariate R² ~0.01);"
      "\n   the mechanistic flag is the only robust a-priori signal.")
"""))

CELLS.append(code(r"""# the one criterion that works: mechanistic flag — GMFE, robust median fold-error, win-rate
mech_rows=[]
for p in ["AUClast","Cmax"]:
    fc=FE[p]["cur"]; fd=FE[p]["dir"]
    for lab,sel in [("flagged",mech),("normal",~mech)]:
        ok=np.isfinite(fc)&np.isfinite(fd)&sel
        mech_rows.append({"param":p,"group":lab,"n":int(ok.sum()),
                          "curve_GMFE":round(gmfe_fe(fc[ok]),2),"direct_GMFE":round(gmfe_fe(fd[ok]),2),
                          "curve_medFE":round(10**np.median(fc[ok]),2),"direct_medFE":round(10**np.median(fd[ok]),2),
                          "curve_win_pct":round(100*np.mean(fc[ok]<fd[ok]),0)})
mech_tab=pd.DataFrame(mech_rows); mech_tab.to_csv(C.RESULTS/"table10_mechanism.csv", index=False)
print(mech_tab.to_string(index=False))
# is the curve advantage significantly larger for flagged than for normal? (bootstrap on advantage difference)
test_rows=[]
for p in ["AUClast","Cmax"]:
    adv=FE[p]["dir"]-FE[p]["cur"]                       # per-compound curve advantage (log-err)
    okf=np.isfinite(adv)&mech; okn=np.isfinite(adv)&(~mech)
    test_rows.append({"param":p, "adv_flagged":round(adv[okf].mean(),3), "adv_normal":round(adv[okn].mean(),3),
                      "diff":round(adv[okf].mean()-adv[okn].mean(),3),
                      "boot_p":round(boot_p_twogroup(adv, mech),4),
                      "boot_p_curve_vs_direct_flagged":round(boot_p_paired(FE[p]["cur"][mech], FE[p]["dir"][mech]),4)})
mech_test=pd.DataFrame(test_rows); mech_test.to_csv(C.RESULTS/"table10_mechanism_test.csv", index=False)
print("\n", mech_test.to_string(index=False))
print("\n=> flagged (prodrug/low-F): curve significantly better (bootstrap p), wider median gap;"
      "\n   normal: near coin-flip; and the curve advantage is significantly LARGER for flagged than normal.")
"""))

CELLS.append(code(r"""# figure: which summary? / what predicts the advantage? / the mechanistic criterion
fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.8)); w=0.38
# (a) by summary type
xs=np.arange(3)
c=[by_target.set_index("summary").loc[p,"curve_GMFE"] for p in PARAMS]
d=[by_target.set_index("summary").loc[p,"direct_GMFE"] for p in PARAMS]
ax[0].bar(xs-w/2,c,w,color=C.PALETTE["primary"],label="curve-based")
ax[0].bar(xs+w/2,d,w,color=C.PALETTE["secondary"],label="direct summary")
ax[0].set_xticks(xs); ax[0].set_xticklabels(PARAMS); ax[0].set_ylabel("GMFE (lower is better)")
ax[0].set_title("Axis 1 · which summary\n(exposure favours curve; Tmax ties)"); ax[0].legend(fontsize=9)
# (b) a-priori predictability of the curve advantage (AUClast Spearman rho)
sub=apri[(apri.param=="AUClast")&(apri.feature.str.startswith("[")==False)].iloc[::-1]
ypos=np.arange(len(sub)); cols=[C.PALETTE["magnitude"] if s else C.PALETTE["light"] for s in sub.significant]
ax[1].barh(ypos, sub.spearman_rho, color=cols); ax[1].axvline(0,color="k",lw=0.8)
ax[1].set_yticks(ypos); ax[1].set_yticklabels(sub.feature, fontsize=9)
ax[1].set_xlabel("Spearman ρ  (a-priori feature vs curve advantage δ)")
r2a=float(apri[(apri.param=='AUClast')&(apri.feature.str.startswith('['))].spearman_rho)
ax[1].set_title(f"Axis 2 · what decides it?\nonly mech_flag (multivar. R²={r2a:.2f})")
ax[1].plot([],[],color=C.PALETTE["magnitude"],lw=6,label="p<0.05"); ax[1].legend(fontsize=8.5,loc="lower right")
# (c) the mechanistic criterion (GMFE, curve vs direct, flagged vs normal)
labels=["AUClast\nflagged","AUClast\nnormal","Cmax\nflagged","Cmax\nnormal"]
cvals=[float(mech_tab[(mech_tab.param==p)&(mech_tab.group==s)].curve_GMFE) for p in ["AUClast","Cmax"] for s in ["flagged","normal"]]
dvals=[float(mech_tab[(mech_tab.param==p)&(mech_tab.group==s)].direct_GMFE) for p in ["AUClast","Cmax"] for s in ["flagged","normal"]]
wins =[float(mech_tab[(mech_tab.param==p)&(mech_tab.group==s)].curve_win_pct) for p in ["AUClast","Cmax"] for s in ["flagged","normal"]]
xs=np.arange(4)
ax[2].bar(xs-w/2,cvals,w,color=C.PALETTE["primary"],label="curve-based")
ax[2].bar(xs+w/2,dvals,w,color=C.PALETTE["secondary"],label="direct summary")
for i,wn in enumerate(wins):
    ax[2].annotate(f"win {wn:.0f}%",(i,max(cvals[i],dvals[i])),ha="center",va="bottom",fontsize=8,color=C.PALETTE["grey"])
ax[2].set_xticks(xs); ax[2].set_xticklabels(labels, fontsize=8.5); ax[2].set_ylabel("GMFE")
ax[2].set_title("Axis 2 · the criterion that works\n(flagged: curve wins; normal: tie)"); ax[2].legend(fontsize=9)
fig.suptitle("When to predict the whole curve vs the parameter directly — and what makes a compound \"easy\"",
             fontweight="bold", y=1.03)
fig.tight_layout(); fig.savefig(C.FIGURES/"fig10_when_curve.png", bbox_inches="tight"); plt.show()
"""))

CELLS.append(md(r"""## 4 · A concrete, rigorous decision rule

Defining "easy/hard" from **a-priori** observables — not from the prediction error —
sharpens the earlier picture and corrects a tempting overclaim:

**What does *not* decide it.** Generic chemical outlierness carries almost no signal:
nearest-neighbour Tanimoto to the training set, descriptor-space distance, profile
sampling, and shape regularity each correlate only weakly with the curve advantage,
and *all together* explain ~1 % of its per-compound variance ($R^2\approx0.01$). So
"the compound is far from the training set" or "sparsely sampled" is **not** a valid
reason to prefer the curve — that would be reading a post-hoc difficulty label back
onto the compound.

**What does.** Two a-priori facts hold up:

* **The target.** Use the curve for **exposure** ($AUC_{last}, C_{max}$); for
  **$T_{max}$** (pure timing) the routes tie, so predict it directly.
* **The mechanism.** The **prodrug / low-bioavailability flag** is the one robust
  compound-level criterion — significant, and robust to outliers by medians: flagged
  compounds favour the curve (curve wins ~60 %, wider median-fold-error gap), whereas
  for **mechanistically normal compounds the two routes are statistically
  indistinguishable** (curve wins ~51–53 %, near a coin-flip). This is the concrete
  meaning of "easy": *not* "chemically typical" in some vague sense, but
  **mechanistically ordinary** (direct oral absorption, adequate bioavailability) —
  for those, a simple direct regressor is as good as the whole-curve machinery.

**Bottom line.** Predict the whole curve when you need exposure, when the compound is
mechanistically flagged, or (NB09) when data is scarce; predict the parameter
directly for $T_{max}$ and for the mechanistically ordinary majority. The curve's
edge is real but diffuse across the population — it does **not** localize to
chemically "hard" compounds, so the actionable a-priori trigger is the mechanistic
class, not generic outlierness."""))

write_nb(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "10_when_curve.ipynb"), CELLS)
