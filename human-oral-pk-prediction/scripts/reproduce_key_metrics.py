#!/usr/bin/env python3
"""
reproduce_key_metrics.py — recompute the headline endpoint-level numbers of the
paper from the stored per-compound predictions, and compare each one against
the summary table that the original analysis script wrote.

WHAT THIS IS
    A prediction-level reproduction.  No model is trained and no prediction is
    made here.  Every number below is recomputed from out-of-fold predictions
    that are already in this repository, then checked against the stored
    summary table.  This is the quickest way to confirm that a checkout is
    complete and that the reported metrics follow from the released
    predictions.

WHAT THIS IS NOT
    It does not re-derive the predictions, so it cannot detect a problem in
    model fitting, featurization or fold assignment.  For those, see
    docs/REPRODUCIBILITY.md: `revision/C6/C6_verification.py` re-derives the
    pointwise target and the scaffold folds from SMILES, and the analysis
    scripts under `revision/` refit the models.

NEW CODE
    This script was written for the public release (2026-12-09).  It is not
    part of the original analysis.  The metric definitions below are copied
    from the original implementations (`utils.gmfe`, `revision/C6/
    C6_verification.py:metrics`) so that the comparison is meaningful, but the
    script itself has no counterpart in the analysis that produced the paper.

USAGE
    python scripts/reproduce_key_metrics.py            # all blocks
    python scripts/reproduce_key_metrics.py --tol 1e-6 # tighter tolerance

EXIT CODE
    0 if every check passes, 1 otherwise.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
REV = ROOT / "revision"

CHECKS: list[dict] = []


def check(block: str, name: str, got, want, tol: float) -> None:
    if want is None or (isinstance(want, float) and not np.isfinite(want)):
        ok, detail = False, "no stored value to compare against"
    elif isinstance(want, (int, np.integer)) and isinstance(got, (int, np.integer)):
        ok, detail = got == want, f"recomputed {got} vs stored {want}"
    else:
        d = abs(float(got) - float(want))
        ok = d <= tol
        detail = f"recomputed {float(got):.9g} vs stored {float(want):.9g} (|d|={d:.2e})"
    CHECKS.append({"block": block, "check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {block} | {name}\n        {detail}")


# --- metric definitions, copied from the original implementations ------------
def gmfe(obs, pred):
    """10 ** mean|log10(pred/obs)|  (utils.gmfe, written on the natural log)."""
    obs = np.asarray(obs, float)
    pred = np.asarray(pred, float)
    m = np.isfinite(obs) & np.isfinite(pred) & (obs > 0) & (pred > 0)
    return float(10 ** np.mean(np.abs(np.log10(pred[m] / obs[m]))))


def mean_abs_log10fe(obs, pred):
    obs = np.asarray(obs, float)
    pred = np.asarray(pred, float)
    m = np.isfinite(obs) & np.isfinite(pred) & (obs > 0) & (pred > 0)
    return float(np.mean(np.abs(np.log10(pred[m] / obs[m]))))


# ============================================================================
# A. Restricted AUClast and Cmax(0-T_end): direct regression vs profile-based
#    recovery.  Manuscript Table 3 / Figure 5; SI Table S9.
# ============================================================================
def block_a(tol: float) -> None:
    oof = pd.read_csv(REV / "Restricted_AUClast" / "restricted_auclast_oof.csv")
    met = pd.read_csv(REV / "Restricted_AUClast" / "restricted_auclast_metrics.csv").set_index("endpoint")
    for ep in ("AUCrest", "Cmaxrest"):
        g = oof[oof[f"{ep}_valid"].astype(bool)]
        check("A restricted endpoints", f"{ep} n_valid", int(len(g)),
              int(met.loc[ep, "n_valid_compounds"]), tol)
        for route in ("direct", "profile"):
            check("A restricted endpoints", f"{ep} {route} GMFE",
                  gmfe(g[f"{ep}_obs"], g[f"{ep}_{route}"]),
                  float(met.loc[ep, f"{route}_GMFE"]), tol)
            check("A restricted endpoints", f"{ep} {route} mean|log10 FE|",
                  mean_abs_log10fe(g[f"{ep}_obs"], g[f"{ep}_{route}"]),
                  float(met.loc[ep, f"mean_log10FE_{route}"]), tol)


# ============================================================================
# B. Compound-level data efficiency: GMFE at each training fraction, averaged
#    over the 5 scaffold folds x 2 subsampling seeds.  Figure 6; SI Table S12.
# ============================================================================
def block_b(tol: float) -> None:
    d = pd.read_csv(REV / "Data_Efficiency_907" / "learning_curve_oof_predictions.csv")
    s = pd.read_csv(REV / "Data_Efficiency_907" / "learning_curve_summary.csv").set_index("frac")
    for frac, gf in d.groupby("frac"):
        for ep in ("AUCrest", "Cmaxrest"):
            for route in ("direct", "profile"):
                per_run = [
                    gmfe(gr["observed"], gr[f"{route}_pred"])
                    for _, gr in gf[gf.endpoint == ep].groupby(["seed", "fold_scaffold"])
                ]
                check("B learning curve", f"frac={frac:g} {ep} {route} mean GMFE over runs",
                      float(np.mean(per_run)),
                      float(s.loc[frac, f"{ep}_{route}_mean"]), tol)
                check("B learning curve", f"frac={frac:g} {ep} {route} SD over runs (ddof=0)",
                      float(np.std(per_run, ddof=0)),
                      float(s.loc[frac, f"{ep}_{route}_sd"]), tol)
        check("B learning curve", f"frac={frac:g} n_runs per endpoint",
              int(gf[gf.endpoint == "AUCrest"].groupby(["seed", "fold_scaffold"]).ngroups),
              int(s.loc[frac, "n_runs"]), tol)


# ============================================================================
# C. Rank ordering across compounds: pooled Spearman rho.  SI Table S20.
# ============================================================================
def block_c(tol: float) -> None:
    pc = pd.read_csv(REV / "C1_Ranking_907" / "c1_ranking_percompound.csv")
    sp = pd.read_csv(REV / "C1_Ranking_907" / "c1_spearman_metrics.csv")
    pc = pc[pc["valid_evaluation"].astype(bool)]
    for _, r in sp.iterrows():
        g = pc[(pc.endpoint == r.endpoint) & (pc.scale == r.scale)]
        col = {"direct": "direct_pred", "profile": "profile_pred"}[r.method]
        rho = spearmanr(g["observed"], g[col]).statistic
        check("C ranking", f"{r.endpoint_label} [{r.scale}] {r.method} pooled rho",
              float(rho), float(r.spearman_rho_pooled), tol)
        check("C ranking", f"{r.endpoint_label} [{r.scale}] {r.method} n_compounds",
              int(len(g)), int(r.n_compounds), tol)


# ============================================================================
# D. Terminal half-life recovered from a 24 h vs a 48 h prediction horizon.
#    SI Table S24.
# ============================================================================
def block_d(tol: float) -> None:
    p = pd.read_csv(REV / "C4_HalfLife" / "c4_paired_24h_48h_predictions.csv")
    m = pd.read_csv(REV / "C4_HalfLife" / "c4_paired_24h_48h_metrics.csv")
    by_h = m[m.kind == "by_horizon"].set_index("metric")
    paired = m[m.kind == "paired"].set_index("metric")["value"]
    for h in ("h24", "h48"):
        own = p[p[f"{h}_valid"].astype(bool)]
        check("D half-life horizon", f"{h} valid predicted half-life",
              int(len(own)), int(by_h.loc["Valid predicted half-life", h]), tol)
        check("D half-life horizon", f"{h} GMFE among own valid predictions",
              gmfe(own["obs_t_half"], own[f"{h}_t_half"]),
              float(by_h.loc["GMFE among own valid predictions", h]), tol)
    both = p[p["both_valid"].astype(bool)]
    check("D half-life horizon", "common-valid compound count", int(len(both)),
          int(by_h.loc["Common-valid compound count", "h24"]), tol)
    for h in ("h24", "h48"):
        check("D half-life horizon", f"{h} GMFE on the common-valid subset",
              gmfe(both["obs_t_half"], both[f"{h}_t_half"]),
              float(by_h.loc["GMFE on the common-valid subset", h]), tol)
        check("D half-life horizon", f"{h} mean|log10 FE| on the common-valid subset",
              mean_abs_log10fe(both["obs_t_half"], both[f"{h}_t_half"]),
              float(by_h.loc["Mean |log10 FE| on the common-valid subset", h]), tol)
    r24 = gmfe(both["obs_t_half"], both["h24_t_half"])
    r48 = gmfe(both["obs_t_half"], both["h48_t_half"])
    check("D half-life horizon", "GMFE ratio (24 h / 48 h), common-valid",
          r24 / r48, float(paired.loc["GMFE ratio (24 h / 48 h), common-valid"]), tol)


# ============================================================================
# E. Sensitivity to the resolution of the prediction grid.  SI Tables S25/S26.
# ============================================================================
def block_e(tol: float) -> None:
    pc = pd.read_csv(REV / "C5_Grid_Sensitivity" / "c5_grid_percompound.csv")
    met = pd.read_csv(REV / "C5_Grid_Sensitivity" / "c5_grid_metrics.csv")
    for _, r in met.iterrows():
        # The metrics table splits half-life into two evaluation sets; the
        # per-compound table carries one "Half-life" endpoint plus the
        # common_valid_member flag that selects the intersection across grids.
        ep, subset = r.endpoint, None
        if ep.startswith("Half-life"):
            ep, subset = "Half-life", r.endpoint.split("(")[1].rstrip(")")
        g = pc[(pc.endpoint == ep) & (pc.n_nodes == r.n_nodes) & pc["valid"].astype(bool)]
        if subset == "common-valid":
            g = g[g["common_valid_member"].fillna(False).astype(bool)]
        check("E grid resolution", f"{r.endpoint} @ {int(r.n_nodes)} nodes n_evaluated",
              int(len(g)), int(r.n_evaluated), tol)
        if np.isfinite(r.pooled_GMFE):
            check("E grid resolution", f"{r.endpoint} @ {int(r.n_nodes)} nodes pooled GMFE",
                  gmfe(g["observed"], g["predicted"]), float(r.pooled_GMFE), tol)


# ============================================================================
# F. The constant direct predictions at the 10 % training fraction.
#    Reported in README.md "Known limitations"; no stored summary table states
#    it, so this block prints the counts instead of comparing them.
# ============================================================================
def block_f(_tol: float) -> None:
    d = pd.read_csv(REV / "Data_Efficiency_907" / "learning_curve_oof_predictions.csv")
    rows = []
    for (frac, seed, ep, fold), g in d.groupby(["frac", "seed", "endpoint", "fold_scaffold"]):
        for route in ("direct", "profile"):
            v = g[f"{route}_pred"].dropna().to_numpy()
            rows.append({"frac": frac, "route": route,
                         "distinct": len(np.unique(np.round(v, 9))), "sd": float(np.std(v))})
    r = pd.DataFrame(rows)
    print("\n  distinct predicted values per run (5 folds x 2 seeds x 2 endpoints = 20 runs):")
    summ = (r.groupby(["frac", "route"])
             .agg(runs=("distinct", "size"), constant_runs=("distinct", lambda s: int((s == 1).sum())),
                  min_distinct=("distinct", "min"), max_distinct=("distinct", "max"),
                  max_sd_of_constant_runs=("sd", "max"))
             .reset_index())
    print(summ.to_string(index=False))
    n_const = int(summ[(summ.frac == 0.10) & (summ.route == "direct")]["constant_runs"].iloc[0])
    CHECKS.append({"block": "F constant predictions",
                   "check": "all 20 direct-regression runs at frac=0.10 are constant",
                   "pass": n_const == 20, "detail": f"{n_const}/20 runs constant"})
    print(f"\n[{'PASS' if n_const == 20 else 'FAIL'}] F constant predictions | "
          f"all 20 direct-regression runs at frac=0.10 are constant ({n_const}/20)")


BLOCKS = {"A": block_a, "B": block_b, "C": block_c, "D": block_d, "E": block_e, "F": block_f}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tol", type=float, default=1e-6,
                    help="absolute tolerance for a float comparison (default 1e-6)")
    ap.add_argument("--blocks", default="ABCDEF",
                    help="which blocks to run, e.g. AB (default all)")
    a = ap.parse_args()
    for key in a.blocks.upper():
        if key not in BLOCKS:
            print(f"unknown block {key!r}", file=sys.stderr)
            return 2
        print(f"\n{'=' * 78}\nBlock {key}\n{'=' * 78}")
        BLOCKS[key](a.tol)

    out = pd.DataFrame(CHECKS)
    n_fail = int((~out["pass"]).sum())
    print(f"\n{'=' * 78}\n{len(out)} checks, {len(out) - n_fail} passed, {n_fail} failed")
    if n_fail:
        print(out[~out["pass"]].to_string(index=False))
    dst = ROOT / "results" / "reproduce_key_metrics_checks.csv"
    out.to_csv(dst, index=False)
    print(f"wrote {dst.relative_to(ROOT)}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
