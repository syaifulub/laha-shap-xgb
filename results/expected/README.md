# Expected results

Result tables behind the paper. Where the script output has another name, the mapping is:

| File here | Script output | Notes |
|---|---|---|
| `preprocessing_variants_V0-V8.csv`, `preprocessing_variants_ICA_OC.csv` | `preprocessing_variants.csv` | step 3; the paper's table was assembled in two runs |
| `specification_curve_null_500.csv` | `specification_curve_null.csv` | step 4; rows are permutations 0-499 (sorted curves), without the `perm` column |
| `simulation_sensitivity_runs.csv` | `simulation_t_runs.csv`, `simulation_spread_runs.csv` | step 7; column `mode` tells them apart |
| `rms_trimming.csv`, `patient_deletion.csv`, `band_ablation.csv` | same names | step 3; earlier column names (`AUC` for LOSO AUC) |
| `leave_pair_out_pairs.csv` | (printed by step 2) | pair-level scores of the leave-pair-out analysis |
| `classifier_benchmark_repeated_cv.csv` | none | random-forest, RBF-SVM and ANOVA-selected benchmarks from an earlier version of the analysis; not re-implemented here |

All other files have the same names as the script outputs.
