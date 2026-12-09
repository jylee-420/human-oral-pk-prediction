# Human Oral Pharmacokinetic Profile Prediction

## Overview

This repository contains the analysis code associated with the manuscript:

**Prediction of Empirical Human Oral Concentration–Time Profiles from Molecular Structure Enables Data-Efficient Parameter Recovery**

This study investigates the prediction of empirical human oral concentration–time profiles using molecular representations, administered dose, and query time, and evaluates the recovery of pharmacokinetic parameters from predicted profiles.

## Dataset

The curated dataset consists of:

- 907 unique compounds
- 12,862 digitized source observations
- 12,499 cleaned concentration observations
- 11,599 primary pointwise modeling observations
- Five-fold scaffold-based validation

Data access instructions, variable definitions, and required input files are described in `data/README.md`.

## Main Analyses

- Molecular representation generation
- Concentration–time profile prediction
- Restricted AUClast and Cmax recovery
- Compound-level data-efficiency analysis
- Magnitude–shape decomposition
- Relative exposure ranking
- Terminal half-life estimation
- Prediction-grid resolution sensitivity

## Installation

The required computational environment and package versions are specified in the environment configuration files.

Follow the installation and execution instructions provided in the documentation.

## Reproducibility

This repository provides analysis scripts, model configurations, and instructions for reproducing the reported evaluations.

Recalculation of metrics from stored predictions is distinguished from full model retraining. The documentation identifies the workflows that have been tested and any remaining reproducibility limitations.

## Known Limitations

The reported comparisons should be interpreted within the evaluated model configurations.

At the smallest training fraction, the fixed minimum leaf-size setting resulted in constant predictions from the direct-regression models.

The two modeling approaches also differ in supervision-label counts, dose-normalization targets, and access to compound-specific observation-horizon information.

No independent external validation dataset was evaluated.

## Citation

Please cite the associated manuscript when using this repository.

Publication and DOI information will be updated when available.

## License

Code licensing and third-party data usage conditions are described in the accompanying documentation.
