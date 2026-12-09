"""build_02.py -> 02_predict.ipynb

Pointwise profile prediction: log10(C/Dose) = f(structure, log t, log dose).
Tunes the LightGBM champion (Optuna), benchmarks 5 molecular representations and
6 model families on scaffold/random CV, and saves the champion out-of-fold
predictions used by every downstream notebook.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _nb import md, code, write_nb

CELLS = []

CELLS.append(md(r"""# 02 · Predicting the full oral profile (pointwise)

Each observation is a point $(\text{molecule}, t, \text{dose}) \to \log_{10}(C/\text{Dose})$.
Modeling **time as an input** handles irregular sampling and lets the model learn
the conserved oral time-course. We tune a LightGBM champion, compare molecular
representations and model families, and export the champion's out-of-fold (OOF)
predictions. All metrics are on reconstructed concentration; splits are
compound-level (scaffold = the stricter test)."""))

CELLS.append(code(r"""import sys, os, json, time, warnings
sys.path.insert(0, os.path.abspath(".."))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import lightgbm as lgb, optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)
import config as C, utils as U, models as M
U.set_style(); np.random.seed(C.SEED)

cm   = pd.read_parquet(C.COMPOUND_META)
prof = pd.read_parquet(C.PROFILES_CLEAN)
prof = prof[(prof.CONC>0) & (prof.TIME>0) & (prof.TIME<=C.QC_MAX_TIME_H) & (prof.ID.isin(cm.index))].copy()
idpos = {c: i for i, c in enumerate(cm.index)}
comp    = prof.ID.map(idpos).values.astype(int)
logt    = np.log10(prof.TIME.values)
logdose = np.log10(prof.ID.map(cm["Dose"].to_dict()).values.astype(float))
y       = np.log10(prof.CONC.values / prof.ID.map(cm["Dose"].to_dict()).values.astype(float))
logconc = y + logdose
smiles  = cm["SMILES"].tolist()
fold_s  = cm.fold_scaffold.values; fold_r = cm.fold_random.values
print(f"{len(cm)} compounds | {len(prof)} points")
"""))

CELLS.append(md(r"""## 1 · Tune the LightGBM champion (Optuna, inner split)

Representation fixed to ECFP+Descriptors; time and dose are always in the feature
vector. We minimize inner-validation RMSLE on a held-out compound split."""))

CELLS.append(code(r"""Xc = U.build_features("ECFP+Descriptors", cm).astype(np.float32)
inner = U.random_folds(len(cm), n_splits=5, seed=C.SEED+1)     # independent inner split
tr_c = inner != 0; va_c = inner == 0
trp = tr_c[comp]; vap = va_c[comp]
Xp = np.hstack([Xc[comp], logt[:,None], logdose[:,None]]).astype(np.float32)

def objective(t):
    p = dict(n_estimators=t.suggest_int("n_estimators", 200, 600, step=50),
             learning_rate=t.suggest_float("learning_rate", 0.01, 0.1, log=True),
             num_leaves=t.suggest_int("num_leaves", 15, 63),
             min_child_samples=t.suggest_int("min_child_samples", 10, 60),
             subsample=t.suggest_float("subsample", 0.6, 1.0),
             colsample_bytree=t.suggest_float("colsample_bytree", 0.4, 1.0),
             reg_lambda=t.suggest_float("reg_lambda", 1e-2, 5.0, log=True))
    m = lgb.LGBMRegressor(n_jobs=4, verbosity=-1, **p); m.fit(Xp[trp], y[trp])
    pv = m.predict(Xp[vap])
    return U.rmsle(10**logconc[vap], 10**(pv+logdose[vap]))

study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=C.SEED))
study.optimize(objective, n_trials=30, show_progress_bar=False)
BP = study.best_params
json.dump({"best_rep":"ECFP+Descriptors", "params":{"lgbm":BP}, "inner_rmsle":study.best_value},
          open(C.RESULTS/"best_params.json","w"), indent=2)
print(f"tuned inner RMSLE={study.best_value:.3f}\nparams={BP}")
"""))

CELLS.append(md(r"""## 2 · Representation comparison (LightGBM champion)

Same tuned model, five molecular representations, scaffold and random CV."""))

CELLS.append(code(r"""def oof_lgbm(X, fold):
    Xp = np.hstack([X[comp], logt[:,None], logdose[:,None]]).astype(np.float32)
    pred = np.full(len(y), np.nan)
    for k in sorted(set(fold)):
        trp = fold[comp]!=k; tep = fold[comp]==k
        m = lgb.LGBMRegressor(n_jobs=4, verbosity=-1, **BP); m.fit(Xp[trp], y[trp]); pred[tep]=m.predict(Xp[tep])
    return pred

rows = []
for rep in C.REPRESENTATIONS:
    X = U.build_features(rep, cm).astype(np.float32)
    for split, fold in [("scaffold", fold_s), ("random", fold_r)]:
        p = oof_lgbm(X, fold)
        rows.append({"representation": rep, "split": split, **U.metric_block(10**logconc, 10**(p+logdose))})
reps = pd.DataFrame(rows); reps.to_csv(C.RESULTS/"table02_representations.csv", index=False)
print(reps[reps.split=="scaffold"][["representation","R2_log","RMSLE","GMFE","within2x"]].round(3).to_string(index=False))
"""))

CELLS.append(md(r"""## 3 · Model-family comparison (champion representation)

On ECFP+Descriptors: two baselines (population mean-curve, Tanimoto-NN), two
gradient-boosters (XGBoost, LightGBM), and two neural models (residual MLP,
time-query Transformer). The champion OOF predictions are saved for reuse."""))

CELLS.append(code(r"""Xmol = U.build_features("ECFP+Descriptors", cm).astype(np.float32)
model_names = ["mean","knn","xgb","lgbm","mlp","transformer"]
pretty = {"mean":"mean curve","knn":"Tanimoto-NN","xgb":"XGBoost","lgbm":"LightGBM",
          "mlp":"residual MLP","transformer":"time-query Transformer"}
rows = {}
for split, fold in [("scaffold", fold_s), ("random", fold_r)]:
    for name in model_names:
        params = BP if name=="lgbm" else {}
        t0=time.time()
        res = M.fit_predict_pointwise(name, Xmol, comp, logt, logdose, y, fold, params=params, smiles=smiles)
        p = res["point"]; sec=time.time()-t0
        rows[(split,name)] = {"model":pretty[name], "split":split, "sec":round(sec,1),
                              **U.metric_block(10**logconc, 10**(p+logdose))}
        if name=="lgbm":
            oof = pd.DataFrame({"compound_id": cm.index.values[comp], "obs": y, "pred_lgbm": p,
                               "logt": logt, "logdose": logdose})
            oof.to_parquet(C.RESULTS/f"point_oof_{split}.parquet")
        print(f"{split:8s} {pretty[name]:22s} R2log={rows[(split,name)]['R2_log']:.3f}  {sec:.0f}s")
models_tab = pd.DataFrame(rows.values()); models_tab.to_csv(C.RESULTS/"table02_models.csv", index=False)
"""))

CELLS.append(md(r"""## 3b · Performance by model and by input feature

Two companion figures summarize the benchmarks above for every model family (on
the champion representation) and every input representation (with the champion
model), under both scaffold and random CV, with the champion (LightGBM on
ECFP+Descriptors) highlighted: one in **$R^2_{log}$** (higher is better) and one in
**GMFE** (fold error, lower is better; 2-fold reference marked). Both rank the
methods identically."""))

CELLS.append(code(r"""mods = pd.read_csv(C.RESULTS/"table02_models.csv")
reps_df = pd.read_csv(C.RESULTS/"table02_representations.csv")

def benchmark_fig(metric, fname, xlabel, better_low, xanchor, vline, fmt, pad, suptitle):
    # lower-is-better metrics (GMFE) sort descending so the best sits at the TOP of barh
    mp = mods.pivot_table(index="model", columns="split", values=metric).sort_values("scaffold", ascending=better_low)
    rp = reps_df.pivot_table(index="representation", columns="split", values=metric).sort_values("scaffold", ascending=better_low)
    def gbh(a, df, title, champ):
        yv = np.arange(len(df)); h = 0.38
        sc = [C.PALETTE["magnitude"] if champ in str(i) else C.PALETTE["primary"] for i in df.index]
        a.barh(yv + h/2, df["scaffold"], h, color=sc, label="scaffold CV")
        a.barh(yv - h/2, df["random"],   h, color=C.PALETTE["light"], label="random CV")
        for yi, (s, r) in enumerate(zip(df["scaffold"], df["random"])):
            a.text(s + pad, yi + h/2, fmt.format(s), va="center", fontsize=8.5)
            a.text(r + pad, yi - h/2, fmt.format(r), va="center", fontsize=8.5, color=C.PALETTE["grey"])
        a.set_yticks(yv); a.set_yticklabels(df.index)
        for lbl in a.get_yticklabels():
            if champ in lbl.get_text(): lbl.set_fontweight("bold"); lbl.set_color(C.PALETTE["magnitude"])
        if vline: a.axvline(vline, color=C.PALETTE["shape"], ls=":", lw=1.3, zorder=0)
        a.set_xlim(xanchor, float(np.nanmax(df.values))*1.13); a.set_xlabel(xlabel); a.set_title(title)
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.2))
    gbh(ax[0], mp, "Model family (on ECFP + Descriptors)", "LightGBM")
    gbh(ax[1], rp, "Input representation (with LightGBM)", "ECFP+Descriptors")
    fig.suptitle(suptitle, fontweight="bold", fontsize=13.5, y=1.02)
    # one shared legend below both panels, outside the plotting area (no bar overlap)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=C.PALETTE["primary"], label="scaffold CV"),
               plt.Rectangle((0, 0), 1, 1, facecolor=C.PALETTE["light"],   label="random CV")]
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=10,
               frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(C.FIGURES/fname, bbox_inches="tight"); plt.show()
    return mp

mp = benchmark_fig("R2_log", "fig02_benchmark.png", "R² (log space, out-of-fold)",
                   True, 0.0, None, "{:.3f}", 0.006,
                   "Prediction performance by model and by input feature (pointwise profile, R²$_{log}$)")
benchmark_fig("GMFE", "fig02_benchmark_gmfe.png", "GMFE (fold error, out-of-fold — lower is better)",
              False, 1.0, 2.0, "{:.2f}", 0.05,
              "Prediction accuracy by model and by input feature (pointwise profile, GMFE)")
print("champion: LightGBM x ECFP+Descriptors | scaffold R2log =",
      round(float(mp.loc['LightGBM','scaffold']),3), "| GMFE =",
      round(float(mods[(mods.model=='LightGBM')&(mods.split=='scaffold')].GMFE.iloc[0]),2))
"""))

CELLS.append(code(r"""# champion parity
pt = pd.read_parquet(C.RESULTS/"point_oof_scaffold.parquet")
fig, ax = plt.subplots(figsize=(5.4, 5.0))
U.parity(ax, 10**(pt.obs+pt.logdose), 10**(pt.pred_lgbm+pt.logdose),
         "Champion pointwise fit (scaffold OOF)", "conc (ng/mL)")
fig.tight_layout(); fig.savefig(C.FIGURES/"fig02_parity.png"); plt.show()
print("scaffold champion R2log:", round(U.r2_log(10**logconc, 10**(pt.pred_lgbm.values+pt.logdose.values)),3))
"""))

CELLS.append(code(r"""# per-compound predicted vs observed profiles, one panel each, spanning the accuracy range
gm = pt.groupby("compound_id").apply(lambda d: np.exp(np.log(10)*np.mean(np.abs(d.pred_lgbm-d.obs))))
gm_sorted = gm.sort_values()
pcts = [4, 12, 20, 28, 37, 46, 55, 64, 73, 82, 90, 96]           # GMFE percentiles: good -> hard
pick = [gm_sorted.index[int(p/100*(len(gm_sorted)-1))] for p in pcts]
name = cm["name"].to_dict()
fig, axes = plt.subplots(3, 4, figsize=(15, 9.5))
for ax, cid in zip(axes.ravel(), pick):
    d = pt[pt.compound_id==cid].sort_values("logt")
    t = 10**d.logt.values; obs = 10**(d.obs+d.logdose).values; pred = 10**(d.pred_lgbm+d.logdose).values
    ax.plot(t, obs, "o", ms=5, color=C.PALETTE["primary"], label="observed")
    ax.plot(t, pred, "s--", ms=4, lw=1.4, color=C.PALETTE["secondary"], label="predicted")
    ax.set_yscale("log"); ax.set_xlim(0, 24)
    ax.set_title(f"{str(name[cid])[:24]}  (GMFE {gm[cid]:.1f})", fontsize=9.5)
    ax.set_xlabel("Time (h)"); ax.set_ylabel("Conc (ng/mL)")
axes.ravel()[0].legend(fontsize=8, loc="best")
fig.suptitle("Per-compound predicted vs observed oral profiles (scaffold out-of-fold, easy → hard)",
             y=1.005, fontweight="bold")
fig.tight_layout(); fig.savefig(C.FIGURES/"fig02_examples.png", bbox_inches="tight"); plt.show()
print("example compounds (GMFE):", {str(name[c])[:16]: round(gm[c],2) for c in pick})
"""))

CELLS.append(md(r"""## 4 · A gallery of well-predicted compounds

To show the predictor at its best, we select the **best-predicted, structurally
distinct** compounds (lowest per-compound GMFE, one per Bemis–Murcko scaffold,
$\geq 7$ sampling points). These span fast/slow absorption, mono- and bi-phasic
decline, and four orders of magnitude in concentration — the model reproduces the
whole curve, not just a summary parameter."""))

CELLS.append(code(r"""# well-predicted, structurally distinct showcase
gstat = pt.groupby("compound_id")
acc = pd.DataFrame({"gmfe": gstat.apply(lambda d: np.exp(np.log(10)*np.mean(np.abs(d.pred_lgbm-d.obs)))),
                    "n": gstat.size()})
acc["name"] = cm["name"].reindex(acc.index)
acc["scaf"] = [U.murcko_scaffold(s) for s in cm["SMILES"].reindex(acc.index)]
cand = acc[acc.n>=7].sort_values("gmfe"); pick, seen = [], set()
for cid, r in cand.iterrows():
    if r.scaf in seen: continue
    seen.add(r.scaf); pick.append(cid)
    if len(pick)==12: break
fig, axes = plt.subplots(3, 4, figsize=(15, 9.5))
for ax, cid in zip(axes.ravel(), pick):
    d = pt[pt.compound_id==cid].sort_values("logt")
    t=10**d.logt; obs=10**(d.obs+d.logdose); pred=10**(d.pred_lgbm+d.logdose)
    ax.plot(t, obs, "o", ms=6.5, color=C.PALETTE["primary"], label="observed", zorder=3)
    ax.plot(t, pred, "-", lw=2.0, color=C.PALETTE["secondary"], label="predicted", zorder=2)
    ax.set_yscale("log"); ax.set_xlim(0, 24)
    ax.set_title(f"{str(acc.loc[cid,'name'])[:24]}   (GMFE {acc.loc[cid,'gmfe']:.2f})", fontsize=10.5)
    ax.set_xlabel("Time (h)"); ax.set_ylabel("Conc (ng/mL)")
axes.ravel()[0].legend(fontsize=9, loc="best")
fig.suptitle("Well-predicted human oral profiles (scaffold out-of-fold, structurally distinct compounds)",
             y=1.005, fontweight="bold", fontsize=14)
fig.tight_layout(); fig.savefig(C.FIGURES/"fig02_best_cases.png", bbox_inches="tight"); plt.show()
print("best-cases GMFE:", {str(acc.loc[c,'name'])[:14]: round(float(acc.loc[c,'gmfe']),2) for c in pick})
"""))

CELLS.append(md(r"""## 5 · How representative are the well-predicted cases?

Per-compound accuracy across all compounds. The gallery above is the strong tail;
the median compound sits higher because the **exposure magnitude** (not the curve
shape) sets the spread — consistent with the factorization in NB03."""))

CELLS.append(code(r"""gmfe_all = acc.gmfe.values; gmfe_all = gmfe_all[np.isfinite(gmfe_all)]
med = np.median(gmfe_all); fr = {f: float(np.mean(gmfe_all<=f)) for f in (1.25,1.5,2.0,3.0)}
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
bins = np.logspace(0, np.log10(gmfe_all.max()*1.02), 40)
ax[0].hist(gmfe_all, bins=bins, color=C.PALETTE["primary"], alpha=0.85, edgecolor="white", linewidth=0.4)
ax[0].axvline(med, color=C.PALETTE["magnitude"], lw=2, ls="--", label=f"median GMFE = {med:.2f}")
ax[0].axvline(2.0, color=C.PALETTE["grey"], lw=1.4, ls=":", label="2-fold")
ax[0].set_xscale("log"); ax[0].set_xlabel("Per-compound GMFE"); ax[0].set_ylabel("Compounds")
ax[0].set_title(f"Prediction accuracy across all {len(gmfe_all)} compounds"); ax[0].legend()
xs = np.sort(gmfe_all); ys = np.arange(1, len(xs)+1)/len(xs)
ax[1].plot(xs, ys*100, color=C.PALETTE["primary"], lw=2.4)
for f, c in [(1.5, C.PALETTE["shape"]), (2.0, C.PALETTE["secondary"])]:
    ax[1].axvline(f, color=c, lw=1.4, ls=":")
    ax[1].annotate(f"{fr[f]*100:.0f}% within {f:g}-fold", (f, fr[f]*100),
                   textcoords="offset points", xytext=(8, -14), fontsize=10, color=c, fontweight="bold")
ax[1].set_xscale("log"); ax[1].set_xlim(1, xs.max()*1.02); ax[1].set_ylim(0, 100)
ax[1].set_xlabel("Per-compound GMFE (fold error)"); ax[1].set_ylabel("Cumulative % of compounds")
ax[1].set_title("Cumulative accuracy: shape is captured, exposure sets the spread")
fig.suptitle("How representative are the well-predicted cases?", y=1.02, fontweight="bold", fontsize=13)
fig.tight_layout(); fig.savefig(C.FIGURES/"fig02_accuracy_dist.png", bbox_inches="tight"); plt.show()
print(f"median per-compound GMFE={med:.2f} | within 1.5-fold {fr[1.5]*100:.0f}% | 2-fold {fr[2.0]*100:.0f}% | 3-fold {fr[3.0]*100:.0f}%")
"""))

write_nb(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "02_predict.ipynb"), CELLS)
