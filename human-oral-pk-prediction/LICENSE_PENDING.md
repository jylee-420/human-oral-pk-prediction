# Licence status — not yet settled

**No licence has been applied to this repository yet.** Until one is, the
default position of copyright law applies: all rights are reserved, and a third
party has no permission to copy, modify or redistribute these files. Please do
not treat anything here as open source until this file is replaced.

Two candidate licence texts are prepared, and the choice is the authors' and
their institution's to make:

| Candidate | Would cover | File |
|---|---|---|
| MIT Licence | the source code (`*.py`, `*.ipynb`, `*.R`) | `docs/license_candidates/MIT-candidate.txt` |
| Creative Commons Attribution 4.0 International (CC BY 4.0) | the data, result tables and figures under `data/`, `results/`, `figures/` and `revision/` | `docs/license_candidates/CC-BY-4.0-data-candidate.txt` |

Code and data are separated deliberately: a code licence such as MIT is a poor
fit for data tables, and a data licence such as CC BY is a poor fit for source
code.

## To settle it

1. Confirm with the institution's technology-transfer or research-office
   contact that both choices are permitted for this work.
2. Copy `docs/license_candidates/MIT-candidate.txt` to `LICENSE` and
   `docs/license_candidates/CC-BY-4.0-data-candidate.txt` to `LICENSE-DATA`.
3. Add the `license:` field back to `CITATION.cff` (it is commented out there).
4. Delete this file.
5. Replace the "License and third-party data conditions" section of
   `README.md`, which currently points here.

## Third-party conditions that no licence here can override

The concentration–time observations underlying every data file in this
repository were digitized by the authors from figures in previously published
literature and then unit-harmonized and quality controlled. A licence granted
by the authors covers the curated and derived tables distributed here. It does
not, and cannot, extend to the original publications the observations were read
from. The source reference and PMID of every compound are reported in the
Supplementary Data accompanying the paper.

No third-party source code is vendored in this repository; all dependencies are
installed from their own distributions under their own licences.
