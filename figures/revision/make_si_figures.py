#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Draw the six Supporting Information figures from the stored analysis tables.

Nothing is recomputed from models or profiles: every number plotted is read from a
CSV written by the analysis that produced it.  Only presentation (colour, font,
axis labels, panel letters, legends) is set here.

  Figure S1  rank agreement, observed vs out-of-fold predicted
  Figure S2  quartile recovery
  Figure S3  terminal-sampling adequacy
  Figure S4  half-life by observation duration and by prediction horizon
  Figure S5  prediction-grid resolution sensitivity
  Figure S6  half-life coverage across grid resolutions
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# --- public-release modification (2026-12-09) -------------------------------
# The original script used the absolute paths of the authors' working tree.
# Only the three path statements below were changed; nothing else in this file
# was touched, and no number is recomputed here.  Regenerated figures are
# written to figures/revision/regenerated/ so that the released versions in
# figures/revision/ stay in place for comparison.
_HERE = Path(__file__).resolve().parent              # <repo>/figures/revision
REV = _HERE.parents[1] / "revision"                  # <repo>/revision
OUT = _HERE / "regenerated"
OUT.mkdir(parents=True, exist_ok=True)

DIRECT = "#8fb4d4"      # direct regression  (muted light blue)
PROFILE = "#17375e"     # profile-based route (dark navy)
GREY = "#808080"
EDGE = "#333333"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 9,
    "axes.linewidth": 0.8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "legend.frameon": False,
    "savefig.dpi": 600,
    "figure.dpi": 150,
})

written: list[tuple[str, str]] = []


def save(fig, stem: str) -> None:
    for ext in ("png", "pdf"):
        p = OUT / f"{stem}.{ext}"
        fig.savefig(p, bbox_inches="tight")
        written.append((stem, str(p)))
    plt.close(fig)


def panel_letter(ax, letter: str, x: float = -0.14) -> None:
    ax.text(x, 1.06, letter, transform=ax.transAxes,
            fontsize=10, fontweight="bold", va="bottom", ha="left")


# ===========================================================  Figure S1
def figure_s1() -> None:
    d = pd.read_csv(REV / "C1_Ranking_907" / "c1_ranking_percompound.csv")
    sp = pd.read_csv(REV / "C1_Ranking_907" / "c1_spearman_metrics.csv")
    rho = {(r.endpoint, r.method): r.spearman_rho_pooled for r in sp.itertuples()}

    rows = [("AUCrest", "Restricted AUC$_{last}$ (ng·h/mL)"),
            ("Cmaxrest", "C$_{max}$(0–T$_{end}$) (ng/mL)")]
    cols = [("direct_pred", "Direct regression", DIRECT),
            ("profile_pred", "Profile-based route", PROFILE)]

    fig, axes = plt.subplots(2, 2, figsize=(6.6, 6.4))
    for i, (ep, lab) in enumerate(rows):
        sub = d[d.endpoint == ep]
        lo = min(sub.observed.min(), sub.direct_pred.min(), sub.profile_pred.min())
        hi = max(sub.observed.max(), sub.direct_pred.max(), sub.profile_pred.max())
        lo, hi = lo * 0.5, hi * 2.0
        for j, (col, mlab, colour) in enumerate(cols):
            ax = axes[i][j]
            ax.plot([lo, hi], [lo, hi], color=GREY, lw=0.8, ls="--", zorder=1)
            ax.scatter(sub.observed, sub[col], s=7, alpha=0.55,
                       facecolor=colour, edgecolor="none", zorder=2)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_aspect("equal")
            r = rho.get((ep, col.replace("_pred", "")))
            if r is None:
                r = spearmanr(sub.observed, sub[col]).correlation
            ax.text(0.04, 0.94, f"Spearman $\\rho$ = {r:.3f}\nn = {len(sub)}",
                    transform=ax.transAxes, va="top", ha="left", fontsize=7.5)
            ax.set_title(mlab)
            ax.set_xlabel("Observed " + lab)
            if j == 0:
                ax.set_ylabel("Predicted " + lab)
            panel_letter(ax, "ABCD"[i * 2 + j])
    fig.tight_layout()
    save(fig, "figS1_rank_agreement")


# ===========================================================  Figure S2
def figure_s2() -> None:
    q = pd.read_csv(REV / "C1_Ranking_907" / "c1_quartile_recovery.csv")
    order = ["AUCrest", "Cmaxrest", "AUCrest_DN", "Cmaxrest_DN"]
    names = ["Restricted\nAUC$_{last}$", "C$_{max}$(0–T$_{end}$)",
             "Restricted\nAUC$_{last}$ / Dose", "C$_{max}$(0–T$_{end}$)\n/ Dose"]
    rand = float(q.random_expected_pct.iloc[0])

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.0), sharey=True)
    for k, (ax, which, title) in enumerate(zip(
            axes, ["top_recovery_pct", "bottom_recovery_pct"],
            ["Observed top quartile", "Observed bottom quartile"])):
        x = np.arange(len(order))
        w = 0.36
        for off, meth, colour in ((-w / 2, "direct", DIRECT),
                                  (w / 2, "profile", PROFILE)):
            v = [float(q[(q.endpoint == e) & (q.method == meth)][which].iloc[0])
                 for e in order]
            ax.bar(x + off, v, w, color=colour, edgecolor=EDGE, linewidth=0.5,
                   label="Direct regression" if meth == "direct"
                   else "Profile-based route")
            for xi, vi in zip(x + off, v):
                ax.text(xi, vi + 1.1, f"{vi:.1f}", ha="center", va="bottom",
                        fontsize=6.5)
        ax.axhline(rand, color=GREY, lw=0.9, ls="--")
        ax.text(-0.45, rand + 1.2, f"random expectation {rand:.1f}%",
                ha="left", va="bottom", fontsize=6.5, color="#444444")
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=7)
        ax.set_ylim(0, 88)
        ax.set_title(title)
        if k == 0:
            ax.set_ylabel("Compounds recovered (%)")
        panel_letter(ax, "AB"[k])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    save(fig, "figS2_quartile_recovery")


# ===========================================================  Figure S3
def figure_s3() -> None:
    flow = pd.read_csv(REV / "C4_HalfLife" / "c4_cohort_flow.csv")
    dist = pd.read_csv(REV / "C4_HalfLife" / "c4_terminal_points_distribution.csv")

    labels = {
        "included (adequate log-linear fit)": "Adequate trailing log-linear fit",
        "best adjusted R2 below 0.90": "Best adjusted $R^2$ < 0.90",
        "fewer than 3 valid observations after Tmax":
            "Fewer than 3 valid points after T$_{max}$",
        "no observation after Tmax": "No observation after T$_{max}$",
        "no candidate segment with a negative terminal slope":
            "No segment with a negative slope",
    }
    flow = flow.set_index("reason").reindex(labels.keys()).reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))

    ax = axes[0]
    y = np.arange(len(flow))[::-1]
    colours = [PROFILE] + [DIRECT] * (len(flow) - 1)
    ax.barh(y, flow.n_compounds, 0.6, color=colours, edgecolor=EDGE, linewidth=0.5)
    for yi, vi in zip(y, flow.n_compounds):
        ax.text(vi + 14, yi, f"{vi}  ({100 * vi / 907:.1f}%)", ha="left",
                va="center", fontsize=6.8)
    ax.set_yticks(y)
    ax.set_yticklabels([labels[r] for r in flow.reason], fontsize=7)
    ax.set_xlim(0, 1080)
    ax.set_xlabel("Compounds")
    ax.set_title("Observed terminal-phase adequacy (n = 907)", fontsize=8.5)
    panel_letter(ax, "A", x=-0.62)

    ax = axes[1]
    ax.bar(dist.n_terminal_points, dist.n_compounds, 0.8, color=PROFILE,
           edgecolor=EDGE, linewidth=0.4)
    ax.bar([3], [int(dist[dist.n_terminal_points == 3].n_compounds.iloc[0])], 0.8,
           color=DIRECT, edgecolor=EDGE, linewidth=0.4,
           label="minimum admissible length (3 points)")
    ax.set_xlabel("Observations in the terminal segment")
    ax.set_ylabel("Compounds")
    ax.set_ylim(0, 142)
    ax.set_title("Terminal-segment length (n = 783)", fontsize=8.5)
    ax.legend(loc="upper right", fontsize=6.8)
    panel_letter(ax, "B")

    fig.tight_layout()
    save(fig, "figS3_terminal_sampling_adequacy")


# ===========================================================  Figure S4
def figure_s4() -> None:
    g = pd.read_csv(REV / "C4_HalfLife" / "c4_group_halflife_metrics.csv")
    dur = pd.read_csv(REV / "C4_HalfLife" / "c4_observation_duration_groups.csv")
    pr = pd.read_csv(REV / "C4_HalfLife" / "c4_paired_24h_48h_metrics.csv")
    bs = pd.read_csv(REV / "C4_HalfLife" / "c4_paired_bootstrap.csv")

    order = ["short", "intermediate", "long"]
    gl = {"short": "≤ 24 h", "intermediate": "24–48 h", "long": "≥ 48 h"}
    g = g.set_index("group").reindex(order)
    dur = dur.set_index("group").reindex(order)

    def pv(metric, col="h24"):
        row = pr[pr.metric == metric]
        return float(row[col].iloc[0]) if row[col].notna().all() else float(
            row["value"].iloc[0])

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.1))

    ax = axes[0]
    x = np.arange(3)
    ax.bar(x, g.GMFE, 0.55, color=PROFILE, edgecolor=EDGE, linewidth=0.5)
    for xi, vi, n in zip(x, g.GMFE, g.n_both_valid):
        ax.text(xi, vi + 0.03, f"{vi:.2f}\nn = {n}", ha="center", va="bottom",
                fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels([gl[k] for k in order], fontsize=7.5)
    ax.set_xlabel("Observation end time T$_{end}$")
    ax.set_ylim(0, 2.45)
    ax.set_ylabel("Terminal half-life GMFE")
    ax.set_title("Accuracy by observation duration", fontsize=8.5)
    panel_letter(ax, "A")

    ax = axes[1]
    ax.bar(x - 0.19, dur.pct_sampling_ok, 0.36, color=DIRECT, edgecolor=EDGE,
           linewidth=0.5, label="≥ 3 valid points after T$_{max}$")
    ax.bar(x + 0.19, dur.pct_loglinear_ok, 0.36, color=PROFILE, edgecolor=EDGE,
           linewidth=0.5, label="log-linear criterion met")
    for xi, vi in zip(x - 0.19, dur.pct_sampling_ok):
        ax.text(xi, vi + 1.0, f"{vi:.1f}", ha="center", va="bottom", fontsize=6.5)
    for xi, vi in zip(x + 0.19, dur.pct_loglinear_ok):
        ax.text(xi, vi + 1.0, f"{vi:.1f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels([gl[k] for k in order], fontsize=7.5)
    ax.set_xlabel("Observation end time T$_{end}$")
    ax.set_ylim(0, 128)
    ax.set_ylabel("Compounds (%)")
    ax.set_title("Observed terminal adequacy", fontsize=8.5)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.01), fontsize=6.3)
    panel_letter(ax, "B")

    ax = axes[2]
    gm = [pv("GMFE on the common-valid subset", "h24"),
          pv("GMFE on the common-valid subset", "h48")]
    cov = [pv("Prediction coverage (%)", "h24"), pv("Prediction coverage (%)", "h48")]
    xx = np.arange(2)
    ci = [(float(bs[bs.statistic == k].CI_lo.iloc[0]),
           float(bs[bs.statistic == k].CI_hi.iloc[0]))
          for k in ("GMFE_24h", "GMFE_48h")]
    err = np.array([[g - lo for g, (lo, _) in zip(gm, ci)],
                    [hi - g for g, (_, hi) in zip(gm, ci)]])
    ax.bar(xx, gm, 0.5, color=[DIRECT, PROFILE], edgecolor=EDGE, linewidth=0.5,
           yerr=err, error_kw=dict(ecolor=EDGE, lw=0.8, capsize=2.5))
    for xi, vi, (_, hi) in zip(xx, gm, ci):
        ax.text(xi, hi + 0.04, f"{vi:.3f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(xx)
    ax.set_xticklabels(["24 h horizon", "48 h horizon"], fontsize=7.5)
    ax.set_ylim(0, 3.0)
    ax.set_ylabel("Terminal half-life GMFE")
    ax.set_title("Paired horizon comparison (n = 237)", fontsize=8.5)
    ax2 = ax.twinx()
    ax2.plot(xx, cov, color=GREY, marker="o", ms=4, lw=1.0, ls="-")
    for xi, vi in zip(xx, cov):
        ax2.text(xi, vi - 4.0, f"{vi:.1f}% coverage", ha="center", va="top",
                 fontsize=6.3, color="#444444")
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Prediction coverage (%)", color="#444444", fontsize=7.5)
    ax2.tick_params(axis="y", labelsize=7, colors="#444444")
    panel_letter(ax, "C")

    fig.tight_layout()
    save(fig, "figS4_halflife_duration_horizon")


# ===========================================================  Figure S5
def figure_s5() -> None:
    m = pd.read_csv(REV / "C5_Grid_Sensitivity" / "c5_grid_metrics.csv")
    rel = pd.read_csv(REV / "C5_Grid_Sensitivity" / "c5_grid_relative_change.csv")
    nodes = [8, 12, 16]

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9))

    ax = axes[0]
    for ep, lab, colour, mk in (("Restricted AUClast", "Restricted AUC$_{last}$",
                                 PROFILE, "o"),
                                ("Cmax", "C$_{max}$(0–T$_{end}$)", DIRECT, "s")):
        v = [float(m[(m.endpoint == ep) & (m.n_nodes == n)].pooled_GMFE.iloc[0])
             for n in nodes]
        ax.plot(nodes, v, color=colour, marker=mk, ms=4.5, lw=1.2, label=lab,
                markeredgecolor=EDGE, markeredgewidth=0.4)
        for n, vi in zip(nodes, v):
            ax.text(n, vi + 0.012, f"{vi:.3f}", ha="center", va="bottom", fontsize=6.3)
    ax.set_xticks(nodes)
    ax.set_xlabel("Nodes in the prediction grid")
    ax.set_ylabel("GMFE")
    ax.set_ylim(3.30, 3.82)
    ax.set_title("Exposure endpoints", fontsize=8.5)
    ax.legend(loc="center right", fontsize=6.8)
    panel_letter(ax, "A")

    ax = axes[1]
    v = [float(m[(m.endpoint == "Tmax") & (m.n_nodes == n)].pooled_GMFE.iloc[0])
         for n in nodes]
    e = [float(m[(m.endpoint == "Tmax") & (m.n_nodes == n)].median_abs_error_h.iloc[0])
         for n in nodes]
    ax.plot(nodes, v, color=PROFILE, marker="o", ms=4.5, lw=1.2,
            markeredgecolor=EDGE, markeredgewidth=0.4, label="GMFE (n = 904)")
    for n, vi, ha in zip(nodes, v, ("left", "center", "right")):
        ax.text(n, vi - 0.004, f"{vi:.3f}", ha=ha, va="top", fontsize=6.3)
    ax.set_xticks(nodes)
    ax.set_xlabel("Nodes in the prediction grid")
    ax.set_ylabel("T$_{max}$ GMFE")
    ax.set_ylim(1.88, 2.00)
    ax2 = ax.twinx()
    ax2.plot(nodes, e, color=GREY, marker="^", ms=4, lw=1.0, ls="--",
             label="median absolute error (n = 907)")
    ax2.set_ylabel("Median absolute error (h)", color="#444444", fontsize=7.5)
    ax2.tick_params(axis="y", labelsize=7, colors="#444444")
    ax2.set_ylim(0.80, 1.10)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=6.3)
    ax.set_title("T$_{max}$", fontsize=8.5)
    panel_letter(ax, "B")

    ax = axes[2]
    for ep, lab, colour, mk in (
            ("Half-life (own-valid)", "own-valid compounds", DIRECT, "s"),
            ("Half-life (common-valid)", "valid under all three grids", PROFILE, "o")):
        v = [float(m[(m.endpoint == ep) & (m.n_nodes == n)].pooled_GMFE.iloc[0])
             for n in nodes]
        nn = [int(m[(m.endpoint == ep) & (m.n_nodes == n)].n_evaluated.iloc[0])
              for n in nodes]
        ax.plot(nodes, v, color=colour, marker=mk, ms=4.5, lw=1.2, label=lab,
                markeredgecolor=EDGE, markeredgewidth=0.4)
        up = ep.endswith("(own-valid)")
        for n, vi, ni, ha in zip(nodes, v, nn, ("left", "center", "right")):
            ax.text(n, vi + (0.012 if up else -0.012), f"{vi:.3f}\nn = {ni}",
                    ha=ha, va="bottom" if up else "top", fontsize=6.3)
    ax.set_xticks(nodes)
    ax.set_xlabel("Nodes in the prediction grid")
    ax.set_ylabel("Terminal half-life GMFE")
    ax.set_ylim(1.66, 2.02)
    ax.set_title("Terminal half-life", fontsize=8.5)
    ax.legend(loc="upper left", fontsize=6.3)
    panel_letter(ax, "C")

    assert abs(float(rel[(rel.endpoint == "Restricted AUClast")
                        & (rel.n_nodes == 8)].GMFE_change_pct_vs_12.iloc[0])) < 0.4
    fig.tight_layout()
    save(fig, "figS5_grid_resolution_sensitivity")


# ===========================================================  Figure S6
def figure_s6() -> None:
    c = pd.read_csv(REV / "C5_Grid_Sensitivity" / "c5_grid_halflife_coverage.csv")
    nodes = list(c.n_nodes)

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0))

    ax = axes[0]
    x = np.arange(len(nodes))
    ax.bar(x - 0.19, c.prediction_coverage_pct, 0.36, color=DIRECT, edgecolor=EDGE,
           linewidth=0.5,
           label="recovery coverage: % of the 783 with an observed fit")
    ax.bar(x + 0.19, c.end_to_end_coverage_pct, 0.36, color=PROFILE, edgecolor=EDGE,
           linewidth=0.5, label="end-to-end coverage: % of all 907")
    for xi, vi in zip(x - 0.19, c.prediction_coverage_pct):
        ax.text(xi, vi + 1.0, f"{vi:.1f}", ha="center", va="bottom", fontsize=6.5)
    for xi, vi in zip(x + 0.19, c.end_to_end_coverage_pct):
        ax.text(xi, vi + 1.0, f"{vi:.1f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{n} nodes" for n in nodes])
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Compounds with both fits (%)")
    ax.set_title("Half-life recovery coverage")
    ax.legend(loc="upper left", fontsize=5.8, framealpha=0.0,
              borderpad=0.2, handlelength=1.4, labelspacing=0.35)
    panel_letter(ax, "A")

    ax = axes[1]
    bottom = np.zeros(len(nodes))
    parts = [("n_fail_adj_r2", "adjusted $R^2$ < 0.90", PROFILE),
             ("n_fail_too_few_points", "< 3 points in the segment", DIRECT),
             ("n_fail_no_post_tmax", "no point after T$_{max}$", "#c9d9e8"),
             ("n_fail_no_negative_slope", "no negative slope", GREY)]
    for col, lab, colour in parts:
        v = c[col].to_numpy(dtype=float)
        ax.bar(x, v, 0.5, bottom=bottom, color=colour, edgecolor=EDGE,
               linewidth=0.5, label=lab)
        bottom += v
    for xi, vi in zip(x, bottom):
        ax.text(xi, vi + 4, f"{int(vi)}", ha="center", va="bottom", fontsize=6.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{n} nodes" for n in nodes])
    ax.set_ylabel("Compounds without a predicted fit")
    ax.set_ylim(0, 390)
    ax.set_title("Reason the predicted fit failed")
    ax.legend(loc="upper right", fontsize=6.3)
    panel_letter(ax, "B")

    fig.tight_layout()
    save(fig, "figS6_halflife_coverage_grid")


if __name__ == "__main__":
    figure_s1()
    figure_s2()
    figure_s3()
    figure_s4()
    figure_s5()
    figure_s6()
    for stem, p in written:
        print("wrote", p)
