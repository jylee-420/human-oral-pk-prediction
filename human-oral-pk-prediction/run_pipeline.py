#!/usr/bin/env python
"""
run_pipeline.py — the single frozen pipeline for the STUDY.

One command reproduces the entire paper deterministically (SEED=42):

    LD_LIBRARY_PATH=$CONDA/lib python run_pipeline.py

Steps, in strict dependency order:
  1. regenerate notebooks 01..07 from build/build_0N.py (build scripts are the
     source of truth);
  2. execute each notebook in order (01 creates the dataset artifacts, 02 the
     champion OOF, 03 the exposure scalars consumed by 04/05, ...);
  3. freeze the result: inventory every artifact with a SHA-256 checksum, record
     package versions and the headline numbers, and write results/manifest.json
     and results/MANIFEST.md.

Re-running on an unchanged tree reproduces identical checksums.
"""
import os, sys, json, time, hashlib, subprocess, platform
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent
PY   = sys.executable
JUP  = str(Path(PY).parent / "jupyter")     # anaconda's jupyter, NOT a PATH-resolved stray
ENV  = dict(os.environ, LD_LIBRARY_PATH=os.environ.get("LD_LIBRARY_PATH", ""))

# The frozen notebook set, in execution order.
NOTEBOOKS = [
    "01_dataset", "02_predict", "03_factorize", "04_mechanism",
    "05_tool", "06_robustness_SI", "07_mmp_series", "08_multitask", "09_dataefficiency",
    "10_when_curve",
]
NB_TIMEOUT = {"02_predict": 3000, "08_multitask": 2400, "09_dataefficiency": 1800}   # heavy: Optuna/model zoo; NN CV; LightGBM learning curves
DEFAULT_TIMEOUT = 1200


def sh(cmd, timeout):
    t0 = time.time()
    r = subprocess.run(cmd, cwd=ROOT, env=ENV, timeout=timeout,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return r.returncode, r.stdout, time.time() - t0


def sha256(path, blk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(blk), b""):
            h.update(chunk)
    return h.hexdigest()


def banner(msg):
    print("\n" + "=" * 72 + f"\n{msg}\n" + "=" * 72, flush=True)


# ---------------------------------------------------------------------------
# 1 · regenerate notebooks from build scripts
# ---------------------------------------------------------------------------
banner("STEP 1 · regenerate notebooks from build/build_0N.py")
for nb in NOTEBOOKS:
    n = nb.split("_")[0]
    rc, out, dt = sh([PY, f"build/build_{n}.py"], timeout=300)
    print(f"  build_{n}.py  ->  {out.strip().splitlines()[-1] if out.strip() else 'ok'}  ({dt:.1f}s)", flush=True)
    if rc != 0:
        print(out); sys.exit(f"FAILED to build {nb}")

# ---------------------------------------------------------------------------
# 2 · execute notebooks in strict order
# ---------------------------------------------------------------------------
banner("STEP 2 · execute notebooks 01 -> 10 (SEED=42)")
nb_status = []
for nb in NOTEBOOKS:
    to = NB_TIMEOUT.get(nb, DEFAULT_TIMEOUT)
    print(f"  executing {nb}.ipynb (timeout {to}s) ...", flush=True)
    rc, out, dt = sh([JUP, "nbconvert", "--to", "notebook", "--execute",
                      "--inplace", f"--ExecutePreprocessor.timeout={to}",
                      "--ExecutePreprocessor.kernel_name=python3", f"{nb}.ipynb"], timeout=to + 120)
    ok = rc == 0
    nb_status.append({"notebook": f"{nb}.ipynb", "ok": ok, "seconds": round(dt, 1)})
    print(f"    {'OK' if ok else 'FAILED'}  ({dt:.1f}s)", flush=True)
    if not ok:
        print(out); sys.exit(f"FAILED to execute {nb}")

# ---------------------------------------------------------------------------
# 3 · freeze — inventory, versions, headline numbers, manifest
# ---------------------------------------------------------------------------
banner("STEP 3 · freeze manifest")
import numpy as np, pandas as pd

def versions():
    mods = ["numpy", "pandas", "scipy", "sklearn", "lightgbm", "xgboost",
            "matplotlib", "rdkit", "optuna", "torch", "transformers"]
    v = {"python": platform.python_version(), "platform": platform.platform()}
    for m in mods:
        try:
            v[m] = __import__(m).__version__
        except Exception:
            v[m] = None
    return v

def inventory():
    files = {}
    for sub in ["", "figures", "results", "data", "models"]:
        d = ROOT / sub if sub else ROOT
        for p in sorted(d.glob("*")):
            if p.is_file() and (p.suffix in {".ipynb", ".png", ".csv", ".json", ".parquet", ".npy", ".npz"}):
                rel = str(p.relative_to(ROOT))
                if rel in ("results/manifest.json",):  # exclude self
                    continue
                files[rel] = {"bytes": p.stat().st_size, "sha256": sha256(p)}
    return files

def headline():
    R = ROOT / "results"; out = {}
    def grab(fn, how):
        try: return how(pd.read_csv(R / fn))
        except Exception: return None
    cm = pd.read_parquet(ROOT / "data/compound_meta.parquet")
    prof = pd.read_parquet(ROOT / "data/profiles_clean.parquet")
    out["n_compounds"] = int(len(cm))
    out["n_points"] = int(len(prof))
    q = grab("table01_extraction_quality.csv", lambda d: d.set_index(d.columns[0]))
    if q is not None:
        for k in ("Cmax", "AUC (type-matched)"):
            if k in q.index: out[f"extract_GMFE[{k}]"] = round(float(q.loc[k, "GMFE"]), 3)
    m = grab("table02_models.csv", lambda d: d)
    if m is not None:
        row = m[(m.model.str.contains("LightGBM")) & (m.split == "scaffold")]
        if len(row): out["champion_R2_log_scaffold"] = round(float(row.R2_log.iloc[0]), 3)
    c = grab("table05_conformal.csv", lambda d: dict(zip(d.iloc[:, 0], d.iloc[:, 1])))
    if c is not None:
        for key in ("empirical_coverage", "median_band_fold"):
            if key in c: out[key] = float(c[key])
    g = grab("table06_generalization.csv", lambda d: d)
    if g is not None:
        try: out["generalization_R2_log"] = {r[g.columns[0]]: round(float(r["R2_log"]), 3) for _, r in g.iterrows()}
        except Exception: pass
    return out

manifest = {
    "study": "structure -> human oral concentration-time curve",
    "frozen_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "seed": 42,
    "notebooks": nb_status,
    "versions": versions(),
    "headline": headline(),
    "artifacts": inventory(),
}
(ROOT / "results/manifest.json").write_text(json.dumps(manifest, indent=2))

# human-readable MANIFEST.md
h = manifest["headline"]; art = manifest["artifacts"]
lines = [
    "# FROZEN PIPELINE MANIFEST", "",
    f"- Frozen at: {manifest['frozen_at_utc']}  (SEED = 42)",
    f"- Notebooks (execution order): {' -> '.join(n['notebook'] for n in nb_status)}",
    f"- All notebooks executed successfully: {all(n['ok'] for n in nb_status)}",
    f"- Total execution time: {round(sum(n['seconds'] for n in nb_status)/60, 1)} min",
    "", "## Headline numbers", "",
    f"- Dataset: {h.get('n_compounds')} compounds, {h.get('n_points')} points",
    f"- Extraction quality (post-QC GMFE): Cmax {h.get('extract_GMFE[Cmax]')}, "
    f"AUC {h.get('extract_GMFE[AUC (type-matched)]')}",
    f"- Champion (ECFP+Descriptors LightGBM, scaffold): R2_log = {h.get('champion_R2_log_scaffold')}",
    f"- Conformal 90% coverage: {h.get('empirical_coverage')} | median band x/÷ {h.get('median_band_fold')}",
    f"- Generalization R2_log: {h.get('generalization_R2_log')}",
    "", "## Key versions", "",
]
for k in ("python", "numpy", "pandas", "scipy", "sklearn", "lightgbm", "xgboost", "rdkit", "optuna", "torch"):
    lines.append(f"- {k}: {manifest['versions'].get(k)}")
lines += ["", f"## Artifacts ({len(art)} files, SHA-256 in manifest.json)", ""]
for group in ("figures", "results", "data"):
    fs = [k for k in art if k.startswith(group + "/")]
    lines.append(f"- **{group}/**: {len(fs)} files")
lines.append(f"- **notebooks**: {sum(1 for k in art if k.endswith('.ipynb'))} files")
(ROOT / "results/MANIFEST.md").write_text("\n".join(lines) + "\n")

banner("PIPELINE FROZEN")
print(f"  {h.get('n_compounds')} compounds | champion R2_log={h.get('champion_R2_log_scaffold')} | "
      f"{len(art)} artifacts checksummed")
print(f"  wrote results/manifest.json and results/MANIFEST.md", flush=True)
