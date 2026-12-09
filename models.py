"""
models_profile.py — POINTWISE profile predictors for NB02.

A profile is modeled as a set of points: given a molecule's features, a sampling
time, and the dose, predict the log10 dose-normalized concentration
log10(C/Dose). Modeling time as an input (rather than fixed grid nodes) lets
every model learn the conserved oral time-course (the profile *shape*), handles
irregular sampling without interpolation, and reproduces the magnitude/shape
decomposition that is the paper's headline.

Shared interface
----------------
    res = fit_predict_pointwise(name, Xmol, comp, logt, logdose, y, fold,
                                params=None, grid_logt=None)
returns dict with
    'point' : (n_points,)  OOF predictions of log10(C/Dose)
    'grid'  : (n_comp, G)   OOF predictions at grid_logt for every compound
                            (None if grid_logt is None)
Folds are compound-level; no model sees a test compound while training.

Models
  mean        : molecule-agnostic population curve, poly(log t)   [shape only]
  knn         : Tanimoto nearest-neighbour profile (interpolated)
  lgbm / xgb  : gradient boosting on [mol features, log t, log dose]
  mlp         : residual MLP on [mol features, Fourier(log t), log dose]
  transformer : time-query transformer (molecule token conditions Fourier time
                tokens; attention decodes the whole profile jointly)
"""
from __future__ import annotations
import numpy as np
import config as C

MAXLEN = 32          # max observed points per compound (data max = 28)
N_FREQ = 6           # Fourier time-encoding frequencies


def _folds(fold):
    return sorted(set(int(k) for k in fold if k >= 0))


def fourier_time(logt, n_freq=N_FREQ):
    logt = np.asarray(logt, float).reshape(-1, 1)
    fr = np.arange(1, n_freq + 1, dtype=float).reshape(1, -1)
    return np.hstack([np.sin(logt * fr), np.cos(logt * fr)]).astype(np.float32)


# ----------------------------------------------------------------------------
# baselines
# ----------------------------------------------------------------------------
def _fit_mean(Xmol, comp, logt, logdose, y, fold, grid_logt):
    point = np.full(len(y), np.nan)
    grid = None if grid_logt is None else np.full((len(Xmol), len(grid_logt)), np.nan)
    for k in _folds(fold):
        trp = fold[comp] != k
        coef = np.polyfit(logt[trp], y[trp], 4)
        tep = fold[comp] == k
        point[tep] = np.polyval(coef, logt[tep])
        if grid is not None:
            gp = np.polyval(coef, grid_logt)
            for i in np.where(fold == k)[0]:
                grid[i] = gp
    return {"point": point, "grid": grid}


def _fit_knn(Xmol, comp, logt, logdose, y, fold, grid_logt, smiles=None, k_neigh=1):
    from rdkit import DataStructs
    import utils as U
    fps = [U.tanimoto_bitvect(s) for s in smiles]
    # per-compound observed (logt, y)
    prof = {}
    for i in range(len(Xmol)):
        m = comp == i
        prof[i] = (logt[m], y[m])
    point = np.full(len(y), np.nan)
    grid = None if grid_logt is None else np.full((len(Xmol), len(grid_logt)), np.nan)
    for k in _folds(fold):
        tr = np.where(fold != k)[0]; te = np.where(fold == k)[0]
        for i in te:
            sims = DataStructs.BulkTanimotoSimilarity(fps[i], [fps[j] for j in tr])
            nb = tr[int(np.argmax(sims))]
            tnb, ynb = prof[nb]
            o = np.argsort(tnb)
            def interp(q): return np.interp(q, tnb[o], ynb[o])
            point[comp == i] = interp(logt[comp == i])
            if grid is not None:
                grid[i] = interp(grid_logt)
    return {"point": point, "grid": grid}


# ----------------------------------------------------------------------------
# gradient boosting
# ----------------------------------------------------------------------------
def _fit_tree(Xmol, comp, logt, logdose, y, fold, grid_logt, kind="lgbm", params=None):
    params = params or {}
    Xp = np.hstack([Xmol[comp], logt[:, None], logdose[:, None]]).astype(np.float32)
    point = np.full(len(y), np.nan)
    grid = None if grid_logt is None else np.full((len(Xmol), len(grid_logt)), np.nan)
    for k in _folds(fold):
        trp = fold[comp] != k
        if kind == "lgbm":
            import lightgbm as lgb
            m = lgb.LGBMRegressor(
                n_estimators=params.get("n_estimators", 500),
                learning_rate=params.get("learning_rate", 0.05),
                num_leaves=params.get("num_leaves", 31),
                min_child_samples=params.get("min_child_samples", 20),
                subsample=params.get("subsample", 0.8),
                colsample_bytree=params.get("colsample_bytree", 0.8),
                reg_lambda=params.get("reg_lambda", 1.0), n_jobs=4, verbosity=-1)
        else:
            import xgboost as xgb
            m = xgb.XGBRegressor(
                n_estimators=params.get("n_estimators", 500),
                learning_rate=params.get("learning_rate", 0.05),
                max_depth=params.get("max_depth", 6),
                subsample=params.get("subsample", 0.8),
                colsample_bytree=params.get("colsample_bytree", 0.8),
                reg_lambda=params.get("reg_lambda", 1.0), n_jobs=4, verbosity=0)
        m.fit(Xp[trp], y[trp])
        tep = fold[comp] == k
        point[tep] = m.predict(Xp[tep])
        if grid is not None:
            te = np.where(fold == k)[0]
            for i in te:
                Xg = np.hstack([np.repeat(Xmol[i:i+1], len(grid_logt), 0),
                                grid_logt[:, None], np.full((len(grid_logt), 1), logdose[comp == i][0])]).astype(np.float32)
                grid[i] = m.predict(Xg)
    return {"point": point, "grid": grid}


# ----------------------------------------------------------------------------
# neural: shared train loop on (rows) for MLP, per-compound for transformer
# ----------------------------------------------------------------------------
def _torch():
    import torch
    return torch


def _fit_mlp(Xmol, comp, logt, logdose, y, fold, grid_logt, params=None):
    params = params or {}
    torch = _torch(); import torch.nn as nn
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ft = fourier_time(logt)
    Xp = np.hstack([Xmol[comp], ft, logdose[:, None]]).astype(np.float32)
    hidden = params.get("hidden", 256); depth = params.get("depth", 3)
    dropout = params.get("dropout", 0.1); lr = params.get("lr", 1e-3)
    wd = params.get("wd", 1e-4); epochs = params.get("epochs", 200)

    class ResBlock(nn.Module):
        def __init__(s, h, p):
            super().__init__()
            s.net = nn.Sequential(nn.Linear(h, h), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(p), nn.Linear(h, h))
            s.bn = nn.BatchNorm1d(h)
        def forward(s, x): return torch.nn.functional.gelu(s.bn(x + s.net(x)))

    class MLP(nn.Module):
        def __init__(s, d):
            super().__init__()
            s.inp = nn.Sequential(nn.Linear(d, hidden), nn.BatchNorm1d(hidden), nn.GELU())
            s.blocks = nn.ModuleList([ResBlock(hidden, dropout) for _ in range(depth)])
            s.out = nn.Linear(hidden, 1)
        def forward(s, x):
            h = s.inp(x)
            for b in s.blocks: h = b(h)
            return s.out(h).squeeze(-1)

    point = np.full(len(y), np.nan)
    grid = None if grid_logt is None else np.full((len(Xmol), len(grid_logt)), np.nan)
    for k in _folds(fold):
        torch.manual_seed(C.SEED); np.random.seed(C.SEED)
        comp_tr = np.where(fold != k)[0]
        rng = np.random.RandomState(C.SEED); perm = rng.permutation(len(comp_tr))
        nval = max(8, int(0.15 * len(comp_tr)))
        val_c = set(comp_tr[perm[:nval]].tolist())
        trp = np.array([(fold[comp[j]] != k) and (comp[j] not in val_c) for j in range(len(y))])
        vap = np.array([comp[j] in val_c for j in range(len(y))])
        mu = Xp[trp].mean(0); sd = Xp[trp].std(0); sd[sd == 0] = 1
        def nz(a): return (a - mu) / sd
        Xt = torch.tensor(nz(Xp[trp])).to(dev); yt = torch.tensor(y[trp], dtype=torch.float32).to(dev)
        Xv = torch.tensor(nz(Xp[vap])).to(dev); yv = torch.tensor(y[vap], dtype=torch.float32).to(dev)
        model = MLP(Xp.shape[1]).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
        best, best_state, bad = np.inf, None, 0; n = len(yt); bs = 512
        for ep in range(epochs):
            model.train(); idx = torch.randperm(n, device=dev)
            for b in range(0, n, bs):
                j = idx[b:b+bs]; opt.zero_grad()
                loss = ((model(Xt[j]) - yt[j]) ** 2).mean(); loss.backward(); opt.step()
            model.eval()
            with torch.no_grad():
                vloss = ((model(Xv) - yv) ** 2).mean().item()
            if vloss < best - 1e-4: best, best_state, bad = vloss, {kk: v.clone() for kk, v in model.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 30: break
        if best_state: model.load_state_dict(best_state)
        model.eval()
        tep = fold[comp] == k
        with torch.no_grad():
            point[tep] = model(torch.tensor(nz(Xp[tep])).to(dev)).cpu().numpy()
            if grid is not None:
                gft = fourier_time(grid_logt)
                for i in np.where(fold == k)[0]:
                    Xg = np.hstack([np.repeat(Xmol[i:i+1], len(grid_logt), 0), gft,
                                    np.full((len(grid_logt), 1), logdose[comp == i][0])]).astype(np.float32)
                    grid[i] = model(torch.tensor(nz(Xg)).to(dev)).cpu().numpy()
    return {"point": point, "grid": grid}


def _pack(Xmol, comp, logt, y, n_comp):
    """Pad per-compound sequences to MAXLEN. Returns times, targets, mask arrays."""
    T = np.zeros((n_comp, MAXLEN), np.float32)
    Y = np.zeros((n_comp, MAXLEN), np.float32)
    M = np.zeros((n_comp, MAXLEN), np.float32)
    for i in range(n_comp):
        idx = np.where(comp == i)[0][:MAXLEN]
        L = len(idx)
        T[i, :L] = logt[idx]; Y[i, :L] = y[idx]; M[i, :L] = 1.0
    return T, Y, M


def _fit_transformer(Xmol, comp, logt, logdose, y, fold, grid_logt, params=None):
    params = params or {}
    torch = _torch(); import torch.nn as nn
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    n_comp = len(Xmol)
    Tt, Yt, Mt = _pack(Xmol, comp, logt, y, n_comp)
    dm = params.get("d_model", 128); nh = params.get("n_heads", 4)
    nl = params.get("n_layers", 2); dropout = params.get("dropout", 0.1)
    lr = params.get("lr", 1e-3); wd = params.get("wd", 1e-4); epochs = params.get("epochs", 200)

    def fenc(Tarr):  # (B,L) logt -> (B,L,2*N_FREQ)
        fr = torch.arange(1, N_FREQ + 1, device=Tarr.device, dtype=torch.float32)
        x = Tarr.unsqueeze(-1) * fr
        return torch.cat([torch.sin(x), torch.cos(x)], -1)

    class TQT(nn.Module):
        def __init__(s, d):
            super().__init__()
            s.mol = nn.Sequential(nn.Linear(d, dm), nn.GELU())
            s.tproj = nn.Linear(2 * N_FREQ, dm)
            enc = nn.TransformerEncoderLayer(dm, nh, 2 * dm, dropout, batch_first=True, activation="gelu")
            s.tr = nn.TransformerEncoder(enc, nl)
            s.head = nn.Sequential(nn.Linear(dm, dm), nn.GELU(), nn.Linear(dm, 1))
        def forward(s, xmol, Tarr, key_pad):
            B, L = Tarr.shape
            mol = s.mol(xmol).unsqueeze(1)                       # (B,1,dm)
            tt = s.tproj(fenc(Tarr)) + mol                       # condition time tokens on molecule
            seq = torch.cat([mol, tt], 1)                        # (B,1+L,dm)
            pad = torch.cat([torch.zeros(B, 1, device=Tarr.device, dtype=torch.bool), key_pad], 1)
            h = s.tr(seq, src_key_padding_mask=pad)[:, 1:, :]
            return s.head(h).squeeze(-1)                         # (B,L)

    point = np.full(len(y), np.nan)
    grid = None if grid_logt is None else np.full((n_comp, len(grid_logt)), np.nan)
    Xstd = Xmol.astype(np.float32)
    for k in _folds(fold):
        torch.manual_seed(C.SEED); np.random.seed(C.SEED)
        tr = np.where(fold != k)[0]; te = np.where(fold == k)[0]
        rng = np.random.RandomState(C.SEED); perm = rng.permutation(len(tr))
        nval = max(8, int(0.15 * len(tr))); va = tr[perm[:nval]]; trr = tr[perm[nval:]]
        mu = Xstd[trr].mean(0); sd = Xstd[trr].std(0); sd[sd == 0] = 1
        def nz(a): return (Xstd[a] - mu) / sd
        def batch(ids):
            return (torch.tensor(nz(ids)).to(dev),
                    torch.tensor(Tt[ids]).to(dev),
                    torch.tensor(Yt[ids]).to(dev),
                    torch.tensor(Mt[ids]).to(dev),
                    torch.tensor(Mt[ids] == 0).to(dev))
        Xv, Tv, Yv, Mv, Pv = batch(va)
        model = TQT(Xstd.shape[1]).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
        best, best_state, bad = np.inf, None, 0; bs = 64
        for ep in range(epochs):
            model.train(); idx = np.random.permutation(trr)
            for b in range(0, len(idx), bs):
                ids = idx[b:b+bs]
                Xb, Tb, Yb, Mb, Pb = batch(ids)
                opt.zero_grad()
                pred = model(Xb, Tb, Pb)
                loss = (((pred - Yb) ** 2) * Mb).sum() / Mb.sum().clamp(min=1)
                loss.backward(); opt.step()
            model.eval()
            with torch.no_grad():
                pv = model(Xv, Tv, Pv)
                vloss = ((((pv - Yv) ** 2) * Mv).sum() / Mv.sum().clamp(min=1)).item()
            if vloss < best - 1e-4: best, best_state, bad = vloss, {kk: v.clone() for kk, v in model.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 30: break
        if best_state: model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            Xb, Tb, Yb, Mb, Pb = batch(te)
            pe = model(Xb, Tb, Pb).cpu().numpy()
        for n_i, i in enumerate(te):
            idx = np.where(comp == i)[0][:MAXLEN]
            point[idx] = pe[n_i, :len(idx)]
        if grid is not None:
            G = len(grid_logt)
            gt = np.tile(grid_logt.astype(np.float32), (len(te), 1))
            with torch.no_grad():
                Xg = torch.tensor(nz(te)).to(dev)
                Tg = torch.tensor(gt).to(dev)
                Pg = torch.zeros(len(te), G, dtype=torch.bool).to(dev)
                pg = model(Xg, Tg, Pg).cpu().numpy()
            for n_i, i in enumerate(te):
                grid[i] = pg[n_i]
    return {"point": point, "grid": grid}


# ----------------------------------------------------------------------------
# dispatch
# ----------------------------------------------------------------------------
def fit_predict_pointwise(name, Xmol, comp, logt, logdose, y, fold,
                          params=None, grid_logt=None, smiles=None):
    params = params or {}
    if name == "mean":
        return _fit_mean(Xmol, comp, logt, logdose, y, fold, grid_logt)
    if name == "knn":
        return _fit_knn(Xmol, comp, logt, logdose, y, fold, grid_logt, smiles=smiles)
    if name in ("lgbm", "xgb"):
        return _fit_tree(Xmol, comp, logt, logdose, y, fold, grid_logt, kind=name, params=params)
    if name == "mlp":
        return _fit_mlp(Xmol, comp, logt, logdose, y, fold, grid_logt, params=params)
    if name == "transformer":
        return _fit_transformer(Xmol, comp, logt, logdose, y, fold, grid_logt, params=params)
    raise ValueError(f"unknown model {name!r}")
