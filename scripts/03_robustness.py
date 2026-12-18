"""Step 3. Robustness to preprocessing, amplitude trimming, band exclusion and patient composition (~60 min).

Needs the epoch tables original, notch, ecg, altbands, ica and oc from step 1.

Outputs (results/):
  preprocessing_variants.csv, preprocessing_variants_by_seed.csv   one element changed at a time (Table S11)
  random_removal_null.csv          random removal of the same epoch fractions as the V5/V6 rules
  rms_trimming.csv                 LOSO AUC after removing the highest-RMS epochs (Fig. 2a)
  patient_deletion.csv             LOSO AUC with each patient deleted (Fig. 2b)
  band_ablation.csv                LOSO AUC with each band alone or excluded
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _common import load_core, load_epochs, parser, save, setup

from laha.config import BANDS, FEATURES
from laha.features import asymmetry_change
from laha.fragility import (epoch_rule_masks, patient_deletion, random_removal_null, rms_trimming,
                            variant_matrices)
from laha.model import evaluate, loso

p = parser(__doc__)
p.add_argument("--skip-null", action="store_true", help="skip the 40 random-removal refits")
args = p.parse_args(); setup(args)

T0, base, pts, y, D = load_core(args)
tables = {v: load_epochs(args, v) for v in ["original", "notch", "altbands", "ica", "oc"]}
Xs = variant_matrices(tables, base, pts)
Xs["V2 ECG regression"] = asymmetry_change(load_epochs(args, "ecg"), base, pts)[FEATURES].values
rows, per = [], {}
for name, X in Xs.items():
    r, a = evaluate(X, y, feature_names=FEATURES)
    rows.append(dict(variant=name, **r)); per[name] = a
    print(f"{name:20s} repeated AUC {r['rcv_mean']:.4f} +/- {r['rcv_sd']:.4f}  LOSO {r['loso']:.4f}  {r['top_pair']}")
save(pd.DataFrame(rows), args, "preprocessing_variants.csv")
save(pd.DataFrame(per), args, "preprocessing_variants_by_seed.csv")

if not args.skip_null:
    nul = random_removal_null(T0, base, pts, y, epoch_rule_masks(T0))
    nul.columns = ["random_emg", "random_slow"]          # muscle-like (V5) and slow-wave (V6) fractions
    print("random removal (mean repeated AUC):", nul.mean().round(4).to_dict())
    save(nul, args, "random_removal_null.csv")

rms = rms_trimming(T0, base, pts, y); print(rms.round(4).to_string(index=False))
save(rms, args, "rms_trimming.csv")

dele = patient_deletion(D.values, y, pts)
print(f"patient deletion: LOSO AUC {dele.AUC.min():.3f}-{dele.AUC.max():.3f}")
save(dele, args, "patient_deletion.csv")

rows = []
for band in BANDS:
    for mode in ["only", "exclude"]:
        mask = np.array([(f.split("_")[2] == band) == (mode == "only") for f in FEATURES])
        sc, _ = loso(D.values[:, mask], y)
        rows.append(dict(band=band, mode=mode, n_features=int(mask.sum()), LOSO_AUC=roc_auc_score(y, sc)))
save(pd.DataFrame(rows), args, "band_ablation.csv")
