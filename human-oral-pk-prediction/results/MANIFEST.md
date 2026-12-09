# FROZEN PIPELINE MANIFEST

- Frozen at: 2026-08-02T10:34:12Z  (SEED = 42)
- Notebooks (execution order): 01_dataset.ipynb -> 02_predict.ipynb -> 03_factorize.ipynb -> 04_mechanism.ipynb -> 05_tool.ipynb -> 06_robustness_SI.ipynb -> 07_mmp_series.ipynb -> 08_multitask.ipynb -> 09_dataefficiency.ipynb -> 10_when_curve.ipynb
- All notebooks executed successfully: True
- Total execution time: 23.9 min

## Headline numbers

- Dataset: 907 compounds, 12548 points
- Extraction quality (post-QC GMFE): Cmax 1.192, AUC 1.153
- Champion (ECFP+Descriptors LightGBM, scaffold): R2_log = 0.633
- Conformal 90% coverage: 0.897 | median band x/÷ 20.8
- Generalization R2_log: {'scaffold': 0.633, 'random': 0.634, 'publication (GroupKFold)': 0.642, 'temporal (>2010)': 0.581}

## Key versions

- python: 3.11.3
- numpy: 1.26.3
- pandas: 2.2.3
- scipy: 1.16.3
- sklearn: 1.8.0
- lightgbm: 4.6.0
- xgboost: 1.7.3
- rdkit: 2025.03.2
- optuna: 4.7.0
- torch: 2.7.0+cu126

## Artifacts (66 files, SHA-256 in manifest.json)

- **figures/**: 15 files
- **results/**: 37 files
- **data/**: 4 files
- **notebooks**: 10 files
