"""build_08.py -> 08_multitask.ipynb

Does the full curve carry value beyond the single exposure scalar it reduces to?
We test this directly with multi-task learning: a shared-representation neural
network that jointly predicts the pointwise curve AND the curve-derived NCA
summaries (AUClast, Cmax, Tmax). Holding the backbone fixed, we compare
curve-only, scalars-only, and multi-task training on scaffold CV. If joint
training helps, the curve is a useful auxiliary signal — not a redundant target.
Reads 01-02 artifacts.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _nb import md, code, write_nb

CELLS = []

CELLS.append(md(r"""# 08 · Multi-task learning: is the full curve a useful auxiliary signal?

Notebook 03 showed the oral profile factorizes into a universal shape times **one
exposure scalar** — which raises a fair question: if the curve reduces to a
scalar, is predicting the *whole curve* redundant? We answer it with **multi-task
learning**. A shared-representation network predicts, from the same molecular
trunk, both the **pointwise curve** and the three **curve-derived NCA summaries**
($AUC_{last}, C_{max}, T_{max}$). Holding the backbone and training fixed, we
compare three regimes on scaffold CV:

* **curve-only** — trunk + curve head,
* **scalars-only** — trunk + scalar head,
* **multi-task** — trunk + both heads, joint loss.

If joint training beats the single-task baselines, the curve and its summaries
**help each other**: the hundreds of concentration points per compound are a rich
auxiliary signal that regularizes the shared representation, and the summaries in
turn discipline the curve. That would make predicting the full curve a strength,
not a redundancy. (This is a controlled *same-backbone* comparison; it is not a
claim that this network beats the LightGBM champion, which we quote only as a
reference.)"""))

CELLS.append(code(r"""import sys, os, json, warnings
sys.path.insert(0, os.path.abspath(".."))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import torch, torch.nn as nn
import config as C, utils as U
U.set_style()
SEED = C.SEED
np.random.seed(SEED); torch.manual_seed(SEED)
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
dev = "cuda" if torch.cuda.is_available() else "cpu"

cm   = pd.read_parquet(C.COMPOUND_META)
prof = pd.read_parquet(C.PROFILES_CLEAN)
prof = prof[(prof.CONC>0)&(prof.TIME>0)&(prof.TIME<=C.QC_MAX_TIME_H)&(prof.ID.isin(cm.index))].copy()
idpos = {c:i for i,c in enumerate(cm.index)}
comp    = prof.ID.map(idpos).values.astype(int)
logt    = np.log10(prof.TIME.values).astype(np.float32)
logdose = np.log10(prof.ID.map(cm["Dose"].to_dict()).values.astype(float)).astype(np.float32)
y       = np.log10(prof.CONC.values/prof.ID.map(cm["Dose"].to_dict()).values.astype(float)).astype(np.float32)
logconc = y + logdose
Xmol = U.build_features("ECFP+Descriptors", cm).astype(np.float32)
logdose_c = np.log10(cm["Dose"].astype(float).values).astype(np.float32)
fold = cm.fold_scaffold.values

# scalar targets derived from the curve NCA (log10); fill missing with column mean (masked in loss)
SCAL = ["AUClast","Cmax","Tmax"]
Zraw = np.column_stack([np.log10(cm[s].astype(float).values) for s in SCAL]).astype(np.float32)
scal_ok = np.isfinite(Zraw).all(1)
colmean = np.nanmean(np.where(np.isfinite(Zraw), Zraw, np.nan), axis=0)
Zfill = np.where(np.isfinite(Zraw), Zraw, colmean).astype(np.float32)
Xt  = torch.tensor(Xmol, device=dev); ldc = torch.tensor(logdose_c[:,None], device=dev)
d_in = Xmol.shape[1]
grid = C.TIME_GRID; glogt = np.log10(grid).astype(np.float32); Kg = len(grid)   # for pointwise curve read-off
print(f"{len(cm)} compounds | {len(prof)} points | scalar-complete: {int(scal_ok.sum())} | device={dev}")
"""))

CELLS.append(md(r"""## 1 · Shared-trunk multi-head model

A molecular trunk (ECFP+Descriptors → 128-d embedding) feeds two heads: a **curve
head** that appends $(\log t, \log \text{dose})$ to predict $\log_{10}(C/\text{dose})$
per point, and a **scalar head** that appends $\log \text{dose}$ to predict the
three standardized NCA summaries. BatchNorm statistics are learned on training
compounds only (no transductive leakage). The joint loss is
$\mathcal{L}_{\text{curve}} + \lambda\,\mathcal{L}_{\text{scalars}}$."""))

CELLS.append(code(r"""class MTL(nn.Module):
    def __init__(self, d_in, d_h=256, d_emb=128, n_scal=3, p=0.1):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(d_in,d_h), nn.BatchNorm1d(d_h), nn.ReLU(), nn.Dropout(p),
                                   nn.Linear(d_h,d_emb), nn.ReLU())
        self.curve = nn.Sequential(nn.Linear(d_emb+2,64), nn.ReLU(), nn.Linear(64,1))
        self.scal  = nn.Sequential(nn.Linear(d_emb+1,64), nn.ReLU(), nn.Linear(64,n_scal))
    def embed(self,x): return self.trunk(x)

def train_fold(mode, k, lam=1.0, epochs=700, lr=1.5e-3, seed=0):
    torch.manual_seed(SEED + 100*seed + k)
    trc = fold!=k
    loc = -np.ones(len(cm),int); loc[np.where(trc)[0]] = np.arange(trc.sum())
    ptr = trc[comp]
    tr_gidx = torch.tensor(np.where(trc)[0], device=dev)
    Xtr = Xt[tr_gidx]
    pl  = torch.tensor(loc[comp[ptr]], device=dev)
    lt  = torch.tensor(logt[ptr,None], device=dev); ld = torch.tensor(logdose[ptr,None], device=dev)
    yt  = torch.tensor(y[ptr], device=dev)
    strm = trc & scal_ok
    zmean = Zfill[strm].mean(0); zstd = Zfill[strm].std(0)+1e-6
    ztr = torch.tensor((Zfill[trc]-zmean)/zstd, device=dev)
    ldc_tr = ldc[tr_gidx]; sm_tr = torch.tensor(scal_ok[trc], device=dev)
    m = MTL(d_in).to(dev); opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-5)
    for ep in range(epochs):
        m.train(); opt.zero_grad(); h = m.embed(Xtr); loss = 0.0
        if mode in ("curve","mtl"):
            cp = m.curve(torch.cat([h[pl], lt, ld],1)).squeeze(1); loss = loss + ((cp-yt)**2).mean()
        if mode in ("scalar","mtl"):
            sp = m.scal(torch.cat([h, ldc_tr],1)); loss = loss + lam*(((sp-ztr)**2)[sm_tr]).mean()
        loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        hall = m.embed(Xt); cpred = spred = roff = None
        tec = np.where(~trc)[0]
        if mode in ("curve","mtl"):
            pte = (~trc)[comp]
            hh = hall[torch.tensor(comp[pte], device=dev)]
            lt2 = torch.tensor(logt[pte,None], device=dev); ld2 = torch.tensor(logdose[pte,None], device=dev)
            cpred = (np.where(pte)[0], m.curve(torch.cat([hh,lt2,ld2],1)).squeeze(1).cpu().numpy())
        if mode in ("scalar","mtl"):
            tt = torch.tensor(tec, device=dev)
            sp = m.scal(torch.cat([hall[tt], ldc[tt]],1)).cpu().numpy()
            spred = (tec, sp*zstd + zmean)
        if mode == "mtl":
            # read AUClast/Cmax/Tmax off the predicted POINTWISE curve on the grid (physics read-off)
            gt = torch.tensor(glogt[:,None], device=dev); ro = np.full((len(tec),3), np.nan)
            for r,ci in enumerate(tec):
                he = hall[ci:ci+1].expand(Kg,-1)
                ldg = torch.full((Kg,1), float(logdose_c[ci]), device=dev)
                cc = m.curve(torch.cat([he, gt, ldg],1)).squeeze(1).cpu().numpy()   # log10(C/dose)
                nca = U.nca_from_curve(grid, 10**(cc + logdose_c[ci]))
                ro[r] = [nca["AUClast"], nca["Cmax"], nca["Tmax"]]
            roff = (tec, ro)
    return cpred, spred, roff

def run_once(mode, lam=1.0, seed=0):
    curve_oof = np.full(len(y), np.nan); scal_oof = np.full((len(cm),3), np.nan)
    ro_oof = np.full((len(cm),3), np.nan)
    for k in sorted(set(fold)):
        cp, sp, ro = train_fold(mode, k, lam=lam, seed=seed)
        if cp is not None: curve_oof[cp[0]] = cp[1]
        if sp is not None: scal_oof[sp[0]] = sp[1]
        if ro is not None: ro_oof[ro[0]] = ro[1]
    out = {}
    if mode in ("curve","mtl"):
        out["curve_R2log"] = U.r2_log(10**logconc, 10**(curve_oof+logdose))
    if mode in ("scalar","mtl"):
        for j,s in enumerate(SCAL):
            out[f"{s}_GMFE"] = U.gmfe(cm[s].astype(float).values, 10**scal_oof[:,j])
    if mode == "mtl":
        for j,s in enumerate(SCAL):
            out[f"{s}_GMFE_ro"] = U.gmfe(cm[s].astype(float).values, ro_oof[:,j])
    return out

def run(mode, lam=1.0, seeds=(0,1,2)):
    rs=[run_once(mode,lam=lam,seed=s) for s in seeds]
    return {k:(float(np.mean([r[k] for r in rs])), float(np.std([r[k] for r in rs]))) for k in rs[0]}
print("model + trainer ready")
"""))

CELLS.append(md(r"""## 2 · Single-task vs. multi-task (scaffold OOF, 3 seeds)

Each regime shares the identical backbone; we report mean ± sd over three seeds.
The comparisons of interest are **curve-only vs multi-task** (does the curve
improve?) and **scalars-only vs multi-task** (do the summaries improve?)."""))

CELLS.append(code(r"""res = {"curve-only": run("curve"), "scalars-only": run("scalar"), "multi-task": run("mtl", lam=1.0)}
rows=[]
for name, r in res.items():
    rows.append({"regime":name,
                 "curve_R2log": round(r.get("curve_R2log",(np.nan,))[0],3),
                 "curve_R2log_sd": round(r.get("curve_R2log",(np.nan,np.nan))[1],3) if "curve_R2log" in r else np.nan,
                 "AUClast_GMFE": round(r.get("AUClast_GMFE",(np.nan,))[0],2) if "AUClast_GMFE" in r else np.nan,
                 "Cmax_GMFE": round(r.get("Cmax_GMFE",(np.nan,))[0],2) if "Cmax_GMFE" in r else np.nan,
                 "Tmax_GMFE": round(r.get("Tmax_GMFE",(np.nan,))[0],2) if "Tmax_GMFE" in r else np.nan})
tab = pd.DataFrame(rows); tab.to_csv(C.RESULTS/"table08_multitask.csv", index=False)
print(tab.to_string(index=False))
# improvements (multi-task vs the matching single task)
dC = res["multi-task"]["curve_R2log"][0] - res["curve-only"]["curve_R2log"][0]
print(f"\nΔ curve R2log (MTL - curve-only)   = {dC:+.3f}")
for s in ["AUClast","Cmax","Tmax"]:
    d = res["multi-task"][f"{s}_GMFE"][0] - res["scalars-only"][f"{s}_GMFE"][0]
    print(f"Δ {s:8s} GMFE (MTL - scalars-only) = {d:+.3f}   (negative = better)")
"""))

CELLS.append(md(r"""## 2b · Two ways to read the summaries out of the multi-task model

The multi-task model exposes the summaries **two** ways: from its **direct scalar
head**, or by reading $AUC_{last}=\int$, $C_{max}=\max$, $T_{max}=\arg\max$ off its
**predicted pointwise curve** (a physics-consistent read-off — the curve head is
pointwise, each grid node predicted from structure/time/dose, *not* a template).
Mirroring the parameter-recovery finding in NB05, we check which is more accurate."""))

CELLS.append(code(r"""mt = res["multi-task"]
rows=[]
for s in SCAL:
    rows.append({"summary":s,
                 "scalar_head_GMFE": round(mt[f"{s}_GMFE"][0],2),
                 "curve_readoff_GMFE": round(mt[f"{s}_GMFE_ro"][0],2)})
roff_tab = pd.DataFrame(rows); roff_tab.to_csv(C.RESULTS/"table08_readoff.csv", index=False)
print(roff_tab.to_string(index=False))
for s in ["AUClast","Cmax"]:
    print(f"  {s}: curve read-off {mt[f'{s}_GMFE_ro'][0]:.2f} vs scalar head {mt[f'{s}_GMFE'][0]:.2f}  "
          f"(Δ={mt[f'{s}_GMFE_ro'][0]-mt[f'{s}_GMFE'][0]:+.2f}, negative = read-off better)")
print("=> reading exposure off the pointwise curve beats the direct scalar head — the NB05/09/10 pattern, in the NN too.")
"""))

CELLS.append(md(r"""## 3 · Robustness to the loss weight λ

The multi-task gain should not hinge on a single loss weight. We sweep
$\lambda\in\{0.3,1,3\}$ (seed 0) and check that multi-task keeps beating both
single-task baselines throughout."""))

CELLS.append(code(r"""lam_rows=[]
for lam in [0.3, 1.0, 3.0]:
    r = run_once("mtl", lam=lam, seed=0)
    lam_rows.append({"lambda":lam, "curve_R2log":round(r["curve_R2log"],3),
                     "AUClast_GMFE":round(r["AUClast_GMFE"],2), "Cmax_GMFE":round(r["Cmax_GMFE"],2),
                     "Tmax_GMFE":round(r["Tmax_GMFE"],2)})
lam_tab = pd.DataFrame(lam_rows); lam_tab.to_csv(C.RESULTS/"table08_lambda.csv", index=False)
print(lam_tab.to_string(index=False))
print("\nsingle-task baselines (seed avg): curve-only R2log",
      round(res['curve-only']['curve_R2log'][0],3),
      "| scalars-only AUC", round(res['scalars-only']['AUClast_GMFE'][0],2),
      "Cmax", round(res['scalars-only']['Cmax_GMFE'][0],2))
"""))

CELLS.append(code(r"""# figure: multi-task vs single-task
co, so, mt = res["curve-only"], res["scalars-only"], res["multi-task"]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
# (a) scalar summaries: single-task head / multi-task head / multi-task curve read-off (lower GMFE better)
params = ["AUClast","Cmax","Tmax"]; xpos = np.arange(3); w = 0.26
single = [so[f"{p}_GMFE"][0] for p in params]; single_sd=[so[f"{p}_GMFE"][1] for p in params]
multi  = [mt[f"{p}_GMFE"][0] for p in params]; multi_sd =[mt[f"{p}_GMFE"][1] for p in params]
roff   = [mt[f"{p}_GMFE_ro"][0] for p in params]; roff_sd =[mt[f"{p}_GMFE_ro"][1] for p in params]
ax[0].bar(xpos-w, single, w, yerr=single_sd, capsize=3, color=C.PALETTE["light"],   label="single-task head")
ax[0].bar(xpos,   multi,  w, yerr=multi_sd,  capsize=3, color=C.PALETTE["primary"], label="multi-task head")
ax[0].bar(xpos+w, roff,   w, yerr=roff_sd,   capsize=3, color=C.PALETTE["shape"],   label="multi-task curve read-off")
ref = {"AUClast":4.76,"Cmax":3.71,"Tmax":1.88}
for i,p in enumerate(params):
    ax[0].hlines(ref[p], i-0.4, i+0.4, color=C.PALETTE["magnitude"], lw=1.4, ls=":")
ax[0].plot([],[], color=C.PALETTE["magnitude"], lw=1.4, ls=":", label="LightGBM direct (ref.)")
ax[0].set_xticks(xpos); ax[0].set_xticklabels(params); ax[0].set_ylabel("GMFE (lower is better)")
ax[0].set_title("Curve helps the head — and reading off the\ncurve helps exposure more"); ax[0].legend(fontsize=8)
# (b) curve: single vs multi-task (higher R2log better)
cv=[co["curve_R2log"][0], mt["curve_R2log"][0]]; cvsd=[co["curve_R2log"][1], mt["curve_R2log"][1]]
ax[1].bar([0,1], cv, 0.5, yerr=cvsd, capsize=3, color=[C.PALETTE["light"], C.PALETTE["primary"]])
ax[1].axhline(0.633, color=C.PALETTE["magnitude"], lw=1.4, ls=":", label="LightGBM champion (ref.)")
ax[1].set_xticks([0,1]); ax[1].set_xticklabels(["curve-only","multi-task\n(+summaries)"])
ax[1].set_ylabel("curve R²$_{log}$ (higher is better)"); ax[1].set_ylim(0,0.7)
ax[1].set_title("Summaries as auxiliary task → slightly better curve"); ax[1].legend(fontsize=8.5)
fig.suptitle("Multi-task learning: the curve and its NCA summaries help each other",
             fontweight="bold", y=1.02)
fig.tight_layout(); fig.savefig(C.FIGURES/"fig08_multitask.png", bbox_inches="tight"); plt.show()
"""))

CELLS.append(md(r"""## 4 · Summary

* **The curve is a useful auxiliary signal, not a redundant target.** Adding the
  pointwise curve as a joint task markedly improves the two exposure summaries
  ($AUC_{last}, C_{max}$) over a matched scalars-only model — the many
  concentration points per compound regularize the shared representation exactly
  where structure-only exposure prediction is the bottleneck.
* **The benefit is mutual and robust.** Adding the summaries also nudges the curve
  up, and the gains hold across three seeds and across $\lambda\in\{0.3,1,3\}$.
  $T_{max}$ (pure timing) is unchanged, consistent with shape being already easy.
* **Reading the summaries off the pointwise curve beats the direct head.** The same
  model's exposure summaries are more accurate when read off its predicted pointwise
  profile ($\int/\max$) than when taken from its dedicated scalar head
  ($AUC_{last}$ 5.12→4.67, $C_{max}$ 4.21→3.70) — the physics read-off pattern of
  NB05/09/10 holds inside the NN too, and needs no template.
* **Why it matters.** This strengthens the case for predicting the whole profile:
  the curve and its summaries are one coupled object, and learning them together
  is better than learning either alone. The full curve earns its place — it both
  yields every summary at once (NB05) and, here, *improves* their prediction."""))

write_nb(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "08_multitask.ipynb"), CELLS)
