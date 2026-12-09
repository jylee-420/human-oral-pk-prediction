#!/usr/bin/env python3
"""
Task 07 — regeneration of the two manuscript figures that the author decided to
replace (FINAL_AUTHOR_DECISIONS.md, D6):

  Figure 5  Restricted AUClast and Cmax(0-T_end): direct regression vs
            profile-based recovery, with paired compound-level bootstrap 95% CI.
  Figure 6  Compound-level data efficiency of the two routes.

Nothing is recomputed here.  Every number is read from the stored result files
of Task 02-A2 and Task 02-B.  No existing figure file is overwritten: output
goes to  revision/Revised_Manuscript_Task07/figures/.

Source files
  revision/Restricted_AUClast/restricted_auclast_metrics.csv
  revision/Restricted_AUClast/restricted_auclast_bootstrap_results.csv
  revision/Data_Efficiency_907/learning_curve_summary.csv
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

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

# One colour convention across Figure 5 and Figure 6:
#   direct parameter regression  -> muted light blue / blue-grey
#   profile-based recovery       -> dark navy
DIRECT = "#8fb4d4"
PROFILE = "#17375e"
DARK = PROFILE
LIGHT = DIRECT

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 100,
})


def save(fig, stem):
    png = OUT / f"{stem}.png"
    pdf = OUT / f"{stem}.pdf"
    fig.savefig(png, dpi=600, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print("wrote", png, "and", pdf)


# ---------------------------------------------------------------- Figure 5
m = pd.read_csv(REV / "Restricted_AUClast" / "restricted_auclast_metrics.csv")
m = m.set_index("endpoint")

labels = ["Restricted AUClast", "Cmax (0–T$_{end}$)"]
keys = ["AUCrest", "Cmaxrest"]

direct = [m.loc[k, "direct_GMFE"] for k in keys]
d_lo = [m.loc[k, "direct_GMFE"] - m.loc[k, "direct_GMFE_CI_lo"] for k in keys]
d_hi = [m.loc[k, "direct_GMFE_CI_hi"] - m.loc[k, "direct_GMFE"] for k in keys]
prof = [m.loc[k, "profile_GMFE"] for k in keys]
p_lo = [m.loc[k, "profile_GMFE"] - m.loc[k, "profile_GMFE_CI_lo"] for k in keys]
p_hi = [m.loc[k, "profile_GMFE_CI_hi"] - m.loc[k, "profile_GMFE"] for k in keys]
ratio = [m.loc[k, "GMFE_ratio_direct_over_profile"] for k in keys]

boot = pd.read_csv(REV / "Restricted_AUClast" / "restricted_auclast_bootstrap_results.csv")
rb = boot[boot.statistic == "GMFE_ratio_direct_over_profile"].set_index("endpoint")

x = [0, 1]
w = 0.34
fig, ax = plt.subplots(figsize=(7.0, 4.6))
b1 = ax.bar([i - w / 2 for i in x], direct, w, color=DIRECT,
            label="Direct parameter regression")
b2 = ax.bar([i + w / 2 for i in x], prof, w, color=PROFILE,
            label="Recovered from predicted profile")
ax.errorbar([i - w / 2 for i in x], direct, yerr=[d_lo, d_hi], fmt="none",
            ecolor="0.25", capsize=4, lw=1.2)
ax.errorbar([i + w / 2 for i in x], prof, yerr=[p_lo, p_hi], fmt="none",
            ecolor="0.25", capsize=4, lw=1.2)

for i in x:
    ax.text(i - w / 2, direct[i] + d_hi[i] + 0.10, f"{direct[i]:.2f}",
            ha="center", va="bottom", fontsize=10)
    ax.text(i + w / 2, prof[i] + p_hi[i] + 0.10, f"{prof[i]:.2f}",
            ha="center", va="bottom", fontsize=10)
    lo = rb.loc[keys[i], "CI_lo"]
    hi = rb.loc[keys[i], "CI_hi"]
    top = max(direct[i] + d_hi[i], prof[i] + p_hi[i])
    ax.text(i, top + 0.55,
            f"direct/profile = {ratio[i]:.2f}  [{lo:.2f}, {hi:.2f}]",
            ha="center", va="bottom", fontsize=9.5, color="0.15")

ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("GMFE (lower is better)")
ax.set_title("Summary-parameter accuracy on a common endpoint definition (n = 907)")
ax.set_ylim(0, 6.9)
ax.legend(frameon=False, loc="upper right", fontsize=9.5)
ax.grid(axis="y", color="0.9", lw=0.8)
ax.set_axisbelow(True)
save(fig, "fig05_parameter_recovery_restricted")


# ---------------------------------------------------------------- Figure 6
lc = pd.read_csv(REV / "Data_Efficiency_907" / "learning_curve_summary.csv")
lc = lc.sort_values("frac")
pct = lc["frac"] * 100

panels = [
    ("AUCrest", "Restricted AUClast GMFE (lower is better)",
     "Restricted AUClast: data efficiency of the two routes"),
    ("Cmaxrest", "Cmax (0–T$_{end}$) GMFE (lower is better)",
     "Cmax (0–T$_{end}$): data efficiency of the two routes"),
]

fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.5))
for ax, (key, ylab, title) in zip(axes, panels):
    dm = lc[f"{key}_direct_mean"].values
    ds = lc[f"{key}_direct_sd"].values
    pm = lc[f"{key}_profile_mean"].values
    ps = lc[f"{key}_profile_sd"].values

    ax.plot(pct, pm, "-o", color=PROFILE, lw=2, ms=6,
            label="Recovered from predicted profile")
    ax.fill_between(pct, pm - ps, pm + ps, color=PROFILE, alpha=0.18, lw=0)
    ax.plot(pct, dm, "--s", color=DIRECT, lw=2.2, ms=6,
            label="Direct parameter regression")
    ax.fill_between(pct, dm - ds, dm + ds, color=DIRECT, alpha=0.30, lw=0)

    r = dm[0] / pm[0]
    ax.annotate(f"direct {r:.2f}× higher\nat 10% of training compounds",
                xy=(pct.iloc[0], dm[0]), xytext=(pct.iloc[0] + 18, dm[0] - 1.35),
                fontsize=9.5, color="0.15",
                arrowprops=dict(arrowstyle="->", color="0.35", lw=1.0))

    ax.set_xlabel("Training compounds used (%)")
    ax.set_ylabel(ylab)
    ax.set_title(title, fontsize=11.5)
    ax.set_xlim(0, 108)
    ax.grid(color="0.92", lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9.5, loc="upper right")

fig.suptitle("Full-profile modeling degrades more slowly than direct summary "
             "regression as training compounds are removed", fontsize=12.5)
fig.tight_layout(rect=(0, 0, 1, 0.94))
save(fig, "fig06_data_efficiency_revised")

# ---------------------------------------------------------------- echo
print("\nFigure 5 values used")
print(m[["n_valid_compounds", "direct_GMFE", "profile_GMFE",
         "GMFE_ratio_direct_over_profile"]].to_string())
print("\nFigure 6 values used")
cols = ["frac", "mean_n_train_compounds", "AUCrest_direct_mean", "AUCrest_profile_mean",
        "Cmaxrest_direct_mean", "Cmaxrest_profile_mean"]
print(lc[cols].to_string(index=False))
print("\nratio at frac=0.10  AUCrest %.4f   Cmaxrest %.4f" % (
    lc.iloc[0]["AUCrest_direct_mean"] / lc.iloc[0]["AUCrest_profile_mean"],
    lc.iloc[0]["Cmaxrest_direct_mean"] / lc.iloc[0]["Cmaxrest_profile_mean"]))
