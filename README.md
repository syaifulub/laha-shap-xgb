# LAHA-SHAP-XGB: longitudinal EEG asymmetry and its quantified fragility

[![tests](https://github.com/syaifulub/laha-shap-xgb/actions/workflows/tests.yml/badge.svg)](https://github.com/syaifulub/laha-shap-xgb/actions/workflows/tests.yml)

Code for

> Anam S, Zarkasi A, Jamaluddin AH, Ginka MIAP, Dani ATR. *Internal discrimination and fragility of
> lesion-aligned longitudinal EEG asymmetry for active versus sham post-stroke brain stimulation.*
> Submitted to Medical & Biological Engineering & Computing (2026).

From the public raw EDF recordings of a randomized trial of active versus sham tDCS after stroke
(24 patients), the code builds a side-aligned change in hemispheric EEG asymmetry between baseline
(B) and post-treatment (T) sessions, learns a two-descriptor SHAP-ranked XGBoost marker under
patient-level validation, and measures how fragile that marker is:

- a **specification curve** of 100 defensible analysis choices against 500 permuted-label curves
  (SR<sub>70</sub>, the share of specifications reaching AUC 0.70);
- a **perturbation fragility index** FI<sub>p</sub> = (AUC<sub>0</sub> − median AUC after random removal of a fraction p of
  epochs) / (AUC<sub>0</sub> − 0.5);
- **epoch reliability** of the selected descriptors and the recording length it implies;
- **calibrated simulations** of how far internal AUC overstates true discrimination, and whether
  fragility separates weak from strong effects;
- a **design nomogram** (recording minutes versus patients) and a **two-electrode emulation**.

The marker is hypothesis-generating; the repository is meant to let others reproduce every step and
compute the same fragility measures for their own small-cohort EEG markers.

## Install

```bash
git clone https://github.com/syaifulub/laha-shap-xgb.git
cd laha-shap-xgb
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

Or with conda (`conda env create -f environment.yml`) or Docker
(`docker build -t laha .`, then
`docker run --rm -v "$PWD/data:/app/data" -v "$PWD/results:/app/results" laha ./run_all.sh`).

Python ≥ 3.10. The published results used the versions pinned in `requirements.txt` (Python 3.13),
with one thread (`--threads 1`, the default). Other XGBoost or scikit-learn versions can change
results in the last decimals.

## Data

Download `Raw_Data.zip` and `clinical_data.csv` from Zenodo
([10.5281/zenodo.14770480](https://doi.org/10.5281/zenodo.14770480)) into `data/` and unzip
`Raw_Data.zip` there; see [`data/README.md`](data/README.md). Nothing else is needed: every
feature is computed from the raw recordings.

## Reproduce the paper

Each step writes CSV files to `results/` and prints the numbers reported in the paper.

| Step | Script | What it gives | Time |
|---|---|---|---|
| 1 | `01_extract_epochs.py --variants all` | epoch band powers for the original pipeline and six variants | ~4 min |
| 2 | `02_internal_discrimination.py` | asymmetry-change matrix; repeated CV, LOSO, leave-pair-out; Table 2 controls | <1 min |
| 3 | `03_robustness.py` | preprocessing variants (Table S11), random-removal null, RMS trimming, patient deletion, band ablation | ~1 min |
| 4 | `04_specification_curve.py` | 100-specification curve, 500 null curves, global tests (Table S12) | ~1.5 h |
| 5 | `05_fragility_reliability.py` | perturbation fragility index, epoch reliability, recording requirement (Table S13) | ~2 min |
| 6 | `06_nested_cv.py` | nested selection of variant, k and classifier (25 repetitions) | ~3 min |
| 7 | `07_simulation.py` (and `--mode t`, `--mode spread`) | calibrated simulation (Tables S14–S15) | ~45 min + 2 × ~15 min |
| 8 | `08_acquisition_design.py` | design nomogram, two-electrode emulation (Table S16) | <1 min |
| 9 | `09_figures.py` | Figures 1–3 | <1 min |
| 10 | `10_clinical_relevance.py` | established indices (DAR, DTABR, BSI), reduced-channel average reference, compute time (Table S17) | ~2 min |
| 11 | `11_negative_controls.py` | within-session pseudo-changes through the full pipeline (Table S17) | ~1 min |
| 12 | `12_relevance_extensions.py` | per-patient score stability (epoch bootstrap), spectral pdBSI and directional BSI, all symmetric 8- and 12-channel average references (Table S17) | ~14 min |

Times were measured on one core of a recent x86 server; expect up to a few times longer on a laptop.

```bash
python scripts/01_extract_epochs.py --variants all
python scripts/02_internal_discrimination.py
python scripts/05_fragility_reliability.py
python scripts/04_specification_curve.py --stop 20       # quick look; drop --stop for all 500
python scripts/07_simulation.py --per-d 5                # quick look; drop --per-d for 150 per d
python scripts/09_figures.py
```

Or run everything with `./run_all.sh` (about 2.5–3.5 h).

Long steps can be resumed (specification-curve nulls and simulations are appended to their CSV) or
split across machines (`04_specification_curve.py --start 0 --stop 250`, `--start 250 --stop 500`).
Every script accepts `--data-dir` and `--out`.

`notebooks/walkthrough.ipynb` runs the core of steps 1, 2 and 5 on the real data and shows how to
compute SR<sub>70</sub>, FI and epoch reliability for another marker.

## Expected values

`results/expected/` holds the result tables behind the paper, mostly under the file names the scripts
produce (see `results/expected/README.md`), so that a rerun can be checked line by line. Key values:

| Quantity | Value | File |
|---|---|---|
| Epochs (accepted) | 5535 (5507) | `epochs/epochs_original.csv.gz` |
| Repeated four-fold AUC, SHAP2-XGBoost | 0.8245 ± 0.0634 | `internal_discrimination.csv` |
| LOSO AUC (fixed configuration) | 0.9371 | `internal_discrimination.csv` |
| Nested AUC, all analytical choices | 0.7154 ± 0.1116 | `nested_all_variants_by_seed.csv` |
| Specification curve: median AUC, SR<sub>70</sub> | 0.651, 0.39 | `specification_curve.csv` |
| SR<sub>70</sub> permutation p (500 curves) | 0.048 | `specification_curve_inference.csv` |
| FI at 2 / 5 / 10 / 20% epoch removal | 0.20 / 0.42 / 0.38 / 0.51 | `perturbation_summary.csv` |
| Split-half r, T7–T8 alpha / delta change | 0.55 / 0.55 (Spearman–Brown 0.71) | `epoch_reliability.csv` |
| Clean recording for reliability 0.8 | 5.8 min per session (87 epochs) | `recording_requirement.csv` |
| Two-electrode emulation (native reference, T7–T8) | repeated AUC 0.45 | `reduced_montage.csv` |
| Average reference from 16 / 12 / 8 / 4 channels (T7–T8) | 0.91 / 0.82 / 0.68 / 0.61 | `car_subsets.csv` |
| Change of DAR / DTABR / BSI | repeated AUC 0.54 / 0.61 / 0.35 | `standard_indices.csv` |
| Symmetric 12 / 8-channel average references, median AUC (T7–T8) | 0.75 (21 montages) / 0.68 (35) | `car_symmetric_subsets.csv` |
| Change of spectral pdBSI / directional BSI | repeated AUC 0.63 / 0.54 | `pdbsi.csv` |
| Per-patient flip rate under epoch bootstrap | median 0.13; > 0.2 in 10 of 24 | `patient_score_stability.csv` |
| CPU time to score one patient (B + T) | 0.27 s | `compute_time.csv` |
| Within-session pseudo-change (negative control) | repeated AUC 0.43–0.51 | `negative_controls.csv` |

After a rerun, `python scripts/verify_results.py` compares every output with `results/expected/`
(OK, PART for partial runs, or DIFF).

### Verification

The code was rerun from the raw archive before release. Steps 1, 2, 3, 5, 8, 10 and 11 reproduced the
tables in `results/expected/` exactly (largest difference 0; band powers identical to the archived
epoch table, asymmetry matrix within 6.2 × 10⁻⁷). For the long steps, the observed specification
curve, the first null curves, the first nested repetitions and the first simulated studies of each
effect size were checked and matched exactly; the remaining repetitions use the same seeds.

## Testing the frozen model on a new cohort

The configuration of the paper is frozen in `models/laha_frozen_v1.json` (XGBoost model on the
side-aligned T7–T8 alpha and delta changes) and `models/laha_frozen_v1_config.json`
(preprocessing and settings); `scripts/train_frozen_model.py` regenerates both. To test it
externally, without refitting or reselecting anything:

```bash
python scripts/score_new_cohort.py cohort.csv --out scores.csv
```

`cohort.csv` has one row per patient: `patient`, `side` (left/right lesion), `b_edf`, `t_edf`
(baseline and post-treatment resting EEG, 16-channel 10–20 montage incl. T7/T8 or T3/T4), and
optionally `group` (tDCS/Sham) to report the external AUC. The in-sample AUC of the frozen model is
optimistic; the nested estimate (0.72) is the most defensible expectation, and sessions with fewer
than about 87 clean 4-s epochs (5.8 min) give descriptors with reliability below 0.8.

## Repository layout

```
src/laha/            package
  config.py          montage, bands, model settings, validation schemes
  io.py              EDF/EDF+ reader, manifest, clinical table, cohort
  preprocessing.py   raw EDF -> epoch band powers (original pipeline and variants)
  features.py        session aggregation, side-aligned asymmetry change
  model.py           SHAP ranking, SHAP2-XGBoost, repeated CV, LOSO, leave-pair-out
  controls.py        single-session, unaligned, clinical and side-only controls
  fragility.py       variants, specification curve, permuted-label nulls, FI, trimming, deletion, nested CV
  reliability.py     split-half and bootstrap reliability, Spearman-Brown projection
  simulation.py      calibrated simulation analysed with the actual pipeline
  design.py          power-based design nomogram
  clinical.py        established qEEG indices (DAR, DTABR, band-level BSI)
  montage.py         common average reference from channel subsets
scripts/             numbered steps 01-11; train_frozen_model.py, score_new_cohort.py, verify_results.py; run_all.sh runs them in order
notebooks/           walkthrough
data/                file manifest and download instructions (data not included)
results/expected/    result tables of the paper
models/              frozen model and configuration for external testing
tests/               smoke tests (synthetic data, no download), run by GitHub Actions on every push
Dockerfile, environment.yml   reproducible environments
```

## Using the fragility measures on your own marker

```python
from laha.fragility import curve_inference, fragility_index
from laha.reliability import spearman_brown, epochs_needed

# specification curve: observed AUCs of your specifications vs curves under permuted labels
table = curve_inference(observed_aucs, null_auc_matrix)        # SR70, median, mean, rank-based p

# perturbation fragility index from your own random-removal reruns
fi = fragility_index(reference_auc, perturbed_aucs)

# epochs per session needed for reliability 0.8, given split-half r estimated from n_half epochs
n = epochs_needed(r_half=0.55, n_half=26, target=0.8)
```

## Notes on scope

- Analyses from earlier versions of the work that are cited in the paper but not re-implemented here
  (random-forest, RBF-SVM and ANOVA-selected benchmarks; McNemar comparisons; fixed-score bootstrap
  and permutation intervals) are provided as result tables in `results/expected/` only.
- The ECG-regression variant is evaluated in step 3 but is not part of the specification curve, as
  in the paper (ECG channels are missing for four patients).
- The side field and session T meanings are assumptions; see `data/README.md`.

## Citation

See `CITATION.cff`. Please also cite the original trial and the Zenodo dataset.

## Licence

Code: MIT (see `LICENSE`). Data: terms of the Zenodo record.
