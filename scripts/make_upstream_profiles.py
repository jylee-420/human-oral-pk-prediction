#!/usr/bin/env python3
"""
make_upstream_profiles.py — rebuild the upstream profile table
(`profiles.csv`) for the 907 released compounds from the Supplementary Data.

WHY THIS EXISTS
    Several scripts read `config.PROFILES_CSV`, the unit-harmonized digitized
    profile table of the original run.  That file is not redistributed here
    (see data/upstream/README.md).  Its content for the released cohort is
    published as the `Digitized_Profiles` table of the Supplementary Data, so
    it can be rebuilt from there.

NEW CODE
    This script was written for the public release (2026-12-09).  It is not
    part of the analysis that produced the paper, and no result in the paper
    depends on it.  See docs/CHANGES_FROM_ORIGINAL_CODE.md.

WHAT IT IS AND IS NOT IDENTICAL TO
    Verified by the authors on 2026-12-09 against the original
    `pkr_extract/profiles.csv`, restricted to the 907 released compounds:

        rows                12,862 == 12,862
        ID                  identical
        TIME                max |difference| 1.6e-30
        CONC (ng/mL)        max |difference| 3.6e-12   (CSV round-trip)
        DOSE                identical
        FORM                identical after stripping trailing blanks

    It is NOT identical to the original file as a whole.  The original holds
    13,719 rows over 967 candidate compounds; 857 rows over 60 compounds were
    removed by the compound-level exclusion criteria and are not released, so
    they cannot be rebuilt from the Supplementary Data.  Every downstream
    script filters to the 907-compound cohort in `data/compound_meta.parquet`
    and is unaffected, with one exception: `revision/C6/C6B_time_window_checks.py`
    compares the raw source layer against the cleaned layer and will report
    12,862 raw rows instead of 13,719.

USAGE
    python scripts/make_upstream_profiles.py \
        --supplementary /path/to/supplementary_data_csv \
        --out data/upstream/profiles.csv

    # confirm the rebuild against an original copy, if you have one
    python scripts/make_upstream_profiles.py \
        --supplementary /path/to/supplementary_data_csv \
        --out data/upstream/profiles.csv \
        --verify-against /path/to/pkr_extract/profiles.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SORT = ["ID", "TIME", "CONC"]


def build(sup: Path) -> pd.DataFrame:
    dp = pd.read_csv(sup / "Digitized_Profiles.csv")
    pm = pd.read_csv(sup / "Profile_Metadata.csv")
    form = pm.set_index("Compound_ID")["Formulation"]
    out = pd.DataFrame({
        "ID": dp["Compound_ID"],
        "TIME": dp["Time_h"],
        "CONC": dp["Concentration_ng_mL"],
        "DOSE": dp["Dose_mg"],
        "FORM": dp["Compound_ID"].map(form),
    })
    return out.sort_values(SORT, kind="stable").reset_index(drop=True)


def verify(rebuilt: pd.DataFrame, original_csv: Path) -> int:
    orig = pd.read_csv(original_csv)
    orig = orig[orig["ID"].isin(set(rebuilt["ID"]))].copy()
    orig = orig.sort_values(SORT, kind="stable").reset_index(drop=True)
    fails = 0

    def rep(name: str, ok: bool, detail: str) -> None:
        nonlocal fails
        fails += 0 if ok else 1
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    rep("row count", len(rebuilt) == len(orig), f"{len(rebuilt)} vs {len(orig)}")
    if len(rebuilt) != len(orig):
        return fails
    rep("ID sequence", np.array_equal(rebuilt.ID.values, orig.ID.values), "element-wise")
    for c in ("TIME", "CONC", "DOSE"):
        d = float(np.nanmax(np.abs(rebuilt[c].values - orig[c].values)))
        rep(f"{c}", d < 1e-9, f"max |difference| = {d:.3g}")
    f1 = rebuilt.FORM.fillna("").str.strip()
    f2 = orig.FORM.fillna("").str.strip()
    rep("FORM (blanks stripped)", bool((f1 == f2).all()), f"{int((f1 != f2).sum())} mismatches")
    print(f"\nrows of the original file left out (compounds excluded from the "
          f"released cohort): {len(pd.read_csv(original_csv)) - len(orig)}")
    return fails


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--supplementary", type=Path, required=True,
                    help="directory holding Digitized_Profiles.csv and Profile_Metadata.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "upstream" / "profiles.csv")
    ap.add_argument("--verify-against", type=Path, default=None,
                    help="an original pkr_extract/profiles.csv to compare against")
    a = ap.parse_args()

    df = build(a.supplementary)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"wrote {a.out}  ({len(df)} rows, {df.ID.nunique()} compounds)")

    if a.verify_against is not None:
        print()
        return 1 if verify(df, a.verify_against) else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
