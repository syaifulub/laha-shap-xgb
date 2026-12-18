"""Step 12. Further clinical and engineering checks (Table S17; ~15 min):
per-patient score stability, the spectral pdBSI as comparator, and all symmetric 8- and 12-channel
average-reference montages.

Outputs (results/):
  patient_score_stability.csv   flip rate and 5-95% probability range per patient (epoch bootstrap)
  pdbsi.csv                     repeated-CV and LOSO AUC of the B-to-T change of pdBSI and aligned dBSI
  car_symmetric_subsets.csv     T7-T8 repeated AUC for every montage of T7/T8 + 3 or 5 other pairs
"""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from _common import load_core, parser, save, setup

from laha.clinical import pdbsi_change, session_psd
from laha.config import FEATURES, SELECTED
from laha.controls import rcv_fn
from laha.features import asymmetry_change
from laha.io import load_manifest
from laha.model import evaluate, make_clf
from laha.montage import car_subset_epochs, symmetric_subsets
from laha.reliability import patient_score_stability

p = parser(__doc__)
p.add_argument("--boot", type=int, default=200)
p.add_argument("--skip-montage", action="store_true")
args = p.parse_args(); setup(args)
T0, base, pts, y, D = load_core(args)
raw = os.path.join(args.data_dir, "Raw_Data")

# ---- 1. per-patient stability of the score
st = patient_score_stability(T0, base, pts, y, SELECTED, n_boot=args.boot)
print(f"flip rate: median {st.flip_rate.median():.2f}; patients with flip rate > 0.2: {(st.flip_rate > 0.2).sum()} of {len(st)}; "
      f"median 5-95% probability range {(st.p95 - st.p05).median():.2f}")
save(st, args, "patient_score_stability.csv")

# ---- 2. spectral pdBSI and aligned directional BSI


def lr_loso(X):
    sc = np.zeros(len(y))
    for i in range(len(y)):
        tr = np.delete(np.arange(len(y)), i)
        sc[i] = make_clf("LR").fit(X[tr], y[tr]).predict_proba(X[[i]])[0, 1]
    return roc_auc_score(y, sc)


B = pdbsi_change(session_psd(raw, load_manifest(), pts), base, pts)
rows = []
for name in ["pdBSI", "dBSI_aligned"]:
    X = B[[name]].values
    r = rcv_fn(lambda tr, te: make_clf("LR").fit(X[tr], y[tr]).predict_proba(X[te])[:, 1], y)[:, 0]
    rows.append(dict(index=name, rcv_mean=r.mean(), rcv_sd=r.std(ddof=1), loso=lr_loso(X),
                     median_active=B.loc[y == 1, name].median(), median_sham=B.loc[y == 0, name].median()))
pb = pd.DataFrame(rows); print(pb.round(4).to_string(index=False))
save(pb, args, "pdbsi.csv")

# ---- 3. every symmetric 8- and 12-channel montage
if not args.skip_montage:
    subsets = {**symmetric_subsets(3), **symmetric_subsets(5)}
    tabs = car_subset_epochs(raw, subsets)
    t78 = [f for f in FEATURES if f.startswith("T7_T8_")]
    rows = []
    for name, T in tabs.items():
        r, _ = evaluate(asymmetry_change(T, base, pts)[t78].values, y, with_loso=False)
        rows.append(dict(montage=name, channels=" ".join(subsets[name]), n_channels=len(subsets[name]),
                         t78_rcv=r["rcv_mean"], t78_rcv_sd=r["rcv_sd"]))
    cs = pd.DataFrame(rows)
    print(cs.groupby("n_channels").t78_rcv.describe().round(3).to_string())
    save(cs, args, "car_symmetric_subsets.csv")
