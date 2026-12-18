"""Step 8. Acquisition constraints (Table S16): design nomogram and two-electrode emulation (~15 min).

Needs epoch tables original and native (step 1) and results/epoch_reliability.csv (step 5).

Outputs (results/):
  design_nomogram.csv, design_nomogram_curves.csv   patients per group for 80% power vs clean minutes
  reduced_montage.csv                               CAR vs native reference, 40 vs T7-T8 descriptors
  reduced_montage_split_half.csv
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import norm

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _common import load_core, load_epochs, parser, save, setup

from laha.config import FEATURES, SELECTED
from laha.design import nomogram, nomogram_curves
from laha.features import asymmetry_change
from laha.model import evaluate
from laha.reliability import epochs_per_session, spearman_brown, split_half_simple

args = parser(__doc__).parse_args(); setup(args)
T0, base, pts, y, D = load_core(args)

rel = pd.read_csv(os.path.join(args.out, "epoch_reliability.csv")).set_index("feature")
r_half = rel.loc[SELECTED, "split_half_r"].mean()
n_med = epochs_per_session(T0, pts).median(); n_half = n_med / 2
R_here = spearman_brown(r_half, n_half, n_med)
print(f"split-half r {r_half:.3f}; reliability at {n_med} epochs {R_here:.3f}; "
      f"d_true implied by nested AUC 0.72: {np.sqrt(2) * norm.ppf(0.72) / np.sqrt(R_here):.2f}")
tab = nomogram(r_half, n_half); print(tab.to_string(index=False))
save(tab, args, "design_nomogram.csv"); save(nomogram_curves(r_half, n_half), args, "design_nomogram_curves.csv")

TN = load_epochs(args, "native")
TN16 = TN.copy(); TN16["accepted"] = TN16.accepted_all
t78 = [c for c in FEATURES if c.startswith("T7_T8_")]
variants = {"CAR, 40 descriptors": asymmetry_change(T0, base, pts)[FEATURES],
            "CAR, T7-T8 only": asymmetry_change(T0, base, pts)[t78],
            "Native ref., 40 descriptors": asymmetry_change(TN16, base, pts)[FEATURES],
            "Native ref., T7-T8 only (T7/T8 rejection)": asymmetry_change(TN, base, pts)[t78]}
rows = []
for name, Dv in variants.items():
    r, _ = evaluate(Dv.values, y, feature_names=list(Dv.columns))
    rows.append(dict(variant=name, **r))
    print(f"{name:42s} repeated {r['rcv_mean']:.4f} +/- {r['rcv_sd']:.4f} | LOSO {r['loso']:.4f} | {r['top_pair']}")
save(pd.DataFrame(rows), args, "reduced_montage.csv")
sh = []
for name, T in [("CAR", T0), ("Native ref., T7/T8 rejection", TN)]:
    r = split_half_simple(T, base, pts, SELECTED)
    sh.append(dict(reference=name, alpha_split_half=r[0], delta_split_half=r[1]))
print(pd.DataFrame(sh).round(3).to_string(index=False))
save(pd.DataFrame(sh), args, "reduced_montage_split_half.csv")
