"""build_04.py -> 04_mechanism.ipynb

Interpretability of the exposure scalar. The whole profile problem reduces to one
number m_i (03); here we ask WHICH interpretable physicochemical properties drive
the part of it that structure can predict, using LightGBM SHAP values
(pred_contrib). Connects the machine-learned exposure signal to classical PK
determinants (lipophilicity, polarity, size). Reads 01/03 artifacts.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _nb import md, code, write_nb

CELLS = []

CELLS.append(md(r"""# 04 · What structure captures about exposure (SHAP)

Notebook 03 reduced profile prediction to a single **exposure scalar**
$m_i=\langle\log_{10}(C/D)\rangle$. Its predictability is limited, but the part
structure *does* capture should be mechanistically interpretable. We fit an
**interpretable descriptor-only** exposure model and read its **SHAP values**
(LightGBM `pred_contrib`) to rank and sign the physicochemical drivers, then
connect them to classical determinants of apparent volume and absorption."""))

CELLS.append(code(r"""import sys, os, json, warnings
sys.path.insert(0, os.path.abspath(".."))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import lightgbm as lgb
import config as C, utils as U
U.set_style(); np.random.seed(C.SEED)

cm = pd.read_parquet(C.COMPOUND_META)
BP = json.load(open(C.RESULTS/"best_params.json"))["params"]["lgbm"]
m_true = np.load(C.RESULTS/"exposure_scalar_true.npy")          # per-compound magnitude
fold = cm.fold_scaffold.values
def r2(a,b):
    a=np.asarray(a); b=np.asarray(b); m=np.isfinite(a)&np.isfinite(b)
    return 1-np.sum((a[m]-b[m])**2)/np.sum((a[m]-a[m].mean())**2)

# interpretable descriptor block (standardized) + raw for sign reading
Xd = cm[C.PHYSCHEM].astype(float).values
Xd_raw = Xd.copy()
mu, sd = np.nanmean(Xd,0), np.nanstd(Xd,0); sd[sd==0]=1
Xd = (np.nan_to_num(Xd, nan=np.nan)-mu)/sd
inds=np.where(np.isnan(Xd)); Xd[inds]=0.0
print(f"{len(cm)} compounds | descriptors: {C.PHYSCHEM}")
"""))

CELLS.append(md(r"""## 1 · Interpretable exposure model and its ceiling

How much of the exposure scalar do six physicochemical descriptors capture,
relative to the full structural fingerprint? We report both out-of-fold."""))

CELLS.append(code(r"""def oof(X):
    pred=np.full(len(cm), np.nan)
    for k in sorted(set(fold)):
        tr=fold!=k; te=fold==k
        gb=lgb.LGBMRegressor(n_jobs=4, verbosity=-1, **BP); gb.fit(X[tr], m_true[tr]); pred[te]=gb.predict(X[te])
    return pred
pred_desc = oof(Xd)
Xfull = U.build_features("ECFP+Descriptors", cm).astype(np.float32)
pred_full = oof(Xfull)
tab = pd.DataFrame([
    {"exposure model":"descriptors (6, interpretable)", "R2": round(r2(m_true, pred_desc),3)},
    {"exposure model":"ECFP+Descriptors (full)",        "R2": round(r2(m_true, pred_full),3)},
])
tab.to_csv(C.RESULTS/"table04_exposure_models.csv", index=False)
print(tab.to_string(index=False))
print(f"\n=> {100*r2(m_true,pred_desc)/max(r2(m_true,pred_full),1e-6):.0f}% of the predictable exposure "
      f"is captured by six interpretable descriptors.")
"""))

CELLS.append(md(r"""## 2 · SHAP drivers of the exposure scalar

We refit the descriptor model on all compounds and read LightGBM SHAP values
(`pred_contrib`). Mean |SHAP| ranks importance; the sign of the SHAP-vs-feature
trend gives direction (does higher lipophilicity raise or lower exposure?)."""))

CELLS.append(code(r"""gb = lgb.LGBMRegressor(n_jobs=4, verbosity=-1, **BP); gb.fit(Xd, m_true)
contrib = gb.predict(Xd, pred_contrib=True)        # (n, n_feat+1); last col = base value
shap = contrib[:, :len(C.PHYSCHEM)]
imp = pd.DataFrame({"feature": C.PHYSCHEM,
                    "mean_abs_shap": np.abs(shap).mean(0)})
# directional sign: correlation of feature value with its SHAP contribution
imp["direction"] = [np.sign(np.corrcoef(Xd[:,j], shap[:,j])[0,1]) for j in range(len(C.PHYSCHEM))]
imp["effect"] = np.where(imp.direction>0, "higher -> more exposure", "higher -> less exposure")
imp = imp.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
imp.round(4).to_csv(C.RESULTS/"table04_shap_importance.csv", index=False)
print(imp.round(4).to_string(index=False))
"""))

CELLS.append(code(r"""fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
axes[0].barh(imp.feature[::-1], imp.mean_abs_shap[::-1], color=C.PALETTE["primary"])
axes[0].set_xlabel("mean |SHAP|  (impact on exposure scalar)"); axes[0].set_title("Physicochemical drivers of exposure")
# dependence plots for the top-2 drivers
for j, feat in enumerate(imp.feature[:2]):
    col = C.PHYSCHEM.index(feat)
    axes[1].scatter(Xd_raw[:,col], shap[:,col], s=10, alpha=0.4,
                    color=[C.PALETTE["magnitude"],C.PALETTE["shape"]][j], label=feat)
axes[1].axhline(0, color="grey", lw=0.6); axes[1].set_xlabel("descriptor value")
axes[1].set_ylabel("SHAP (Δ exposure scalar)"); axes[1].legend(); axes[1].set_title("Direction of the top drivers")
fig.tight_layout(); fig.savefig(C.FIGURES/"fig04_shap.png"); plt.show()
"""))

CELLS.append(md(r"""## 3 · Mechanistic reading

The exposure scalar is dose-normalized $\log_{10}(C/D)$, so it moves inversely with
apparent volume/clearance. The SHAP ranking above identifies which structural
properties the model uses to predict it; the directions are interpreted against
classical PK intuition (lipophilicity → tissue distribution/volume; polar surface
area and H-bond donors → membrane permeability and absorbed fraction). The key
point for the study: even the *predictable* part of exposure is governed by a few
gross physicochemical axes, which is why fingerprints add little beyond
descriptors and why the exposure scalar carries irreducible uncertainty
(quantified in notebook 05)."""))

write_nb(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "04_mechanism.ipynb"), CELLS)
