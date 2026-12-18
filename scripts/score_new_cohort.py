"""Score a new cohort with the frozen LAHA-SHAP-XGB model (no refitting, no reselection).

    python scripts/score_new_cohort.py cohort.csv --out scores.csv

cohort.csv columns: patient, side (left/right: hemisphere of the lesion), b_edf, t_edf
(paths to the baseline and post-treatment resting EEG in EDF/EDF+, 16 channels of the 10-20
system incl. T7/T8 or T3/T4) and optionally group (tDCS/Sham) to compute the external AUC.
Outputs the side-aligned T7-T8 alpha and delta changes and the probability of active stimulation.
"""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import argparse
import json

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from _common import ROOT

from laha.features import asymmetry_change
from laha.preprocessing import file_epochs

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("cohort"); ap.add_argument("--out", default="scores.csv")
ap.add_argument("--model", default=str(ROOT / "models" / "laha_frozen_v1"))
args = ap.parse_args()

cfg = json.load(open(args.model + "_config.json"))
model = XGBClassifier(); model.load_model(args.model + ".json")
C = pd.read_csv(args.cohort)
rows = []
for _, r in C.iterrows():
    for sess, path in [("B", r.b_edf), ("T", r.t_edf)]:
        ep, _ = file_epochs(path)
        for e in ep:
            e.update(source_file=path, Session=sess, Patient=r.patient)
        rows += ep
T = pd.DataFrame(rows); T["accepted"] = T.ptp <= cfg["preprocessing"]["reject_ptp_uv"]
base = C.set_index("patient").rename(columns={"side": "Side"})
pts = C.patient.values
D = asymmetry_change(T, base, pts)[cfg["features"]]
out = D.copy()
out["accepted_epochs_B"] = T[T.accepted & (T.Session == "B")].groupby("Patient").size().reindex(pts).values
out["accepted_epochs_T"] = T[T.accepted & (T.Session == "T")].groupby("Patient").size().reindex(pts).values
out["p_active"] = model.predict_proba(D.values)[:, 1]
out["predicted"] = np.where(out.p_active >= cfg["threshold"], "tDCS", "Sham")
if "group" in C:
    from sklearn.metrics import roc_auc_score
    yv = (C.set_index("patient").loc[pts, "group"] == "tDCS").astype(int).values
    if 0 < yv.sum() < len(yv):
        print(f"external AUC: {roc_auc_score(yv, out.p_active):.3f} (n = {len(yv)})")
low = (out[["accepted_epochs_B", "accepted_epochs_T"]].min(axis=1) < 87)
if low.any():
    print(f"note: {int(low.sum())} patient(s) have fewer than 87 clean epochs (~5.8 min) in a session; "
          "reliability of the descriptors is then below 0.8")
out.to_csv(args.out)
print(f"wrote {args.out}")
