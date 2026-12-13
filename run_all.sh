#!/usr/bin/env bash
# Reproduce every result of the paper (about 2-3 h on one core). Data must be in data/ first.
set -euo pipefail
cd "$(dirname "$0")"
python scripts/01_extract_epochs.py --variants all
python scripts/02_internal_discrimination.py
python scripts/03_robustness.py
python scripts/05_fragility_reliability.py
python scripts/08_acquisition_design.py
python scripts/04_specification_curve.py
python scripts/06_nested_cv.py
python scripts/06_nested_cv.py --original-only
python scripts/07_simulation.py
python scripts/07_simulation.py --mode t
python scripts/07_simulation.py --mode spread
python scripts/10_clinical_relevance.py
python scripts/11_negative_controls.py
python scripts/12_relevance_extensions.py
python scripts/09_figures.py
python scripts/verify_results.py
