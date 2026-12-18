"""Step 2. Side-aligned B-to-T asymmetry change, SHAP2-XGBoost under repeated four-fold CV, LOSO and
leave-pair-out validation, and the controls of Table 2 on the same partitions (~10 min).

Outputs (results/):
  asymmetry_change_matrix.csv        24 x 40 descriptors with group and side
  internal_discrimination.csv        repeated-CV, LOSO and LPO summaries
  repeated_cv_by_seed.csv            AUC of each of the 25 partitions
  loso_predictions.csv               out-of-fold LOSO probabilities (change and controls)
  controls_summary.csv, controls_by_seed.csv
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _common import load_core, parser, save, setup

from laha.config import FEATURES
from laha.controls import CLIN_CAT, CLIN_NUM, clinical_pipeline, run_controls
from laha.features import session_asymmetry, session_powers
from laha.model import evaluate, leave_pair_out, loso, repeated_cv, threshold_metrics

p = parser(__doc__)
p.add_argument("--skip-lpo", action="store_true", help="skip leave-pair-out (143 refits)")
args = p.parse_args(); setup(args)

T0, base, pts, y, D = load_core(args)
X = D.values
print(f"cohort: {len(pts)} patients ({y.sum()} active, {(1 - y).sum()} sham)")
out = D.copy(); out["Group"] = base.loc[pts, "Group"].values; out["Side"] = base.loc[pts, "Side"].values
save(out, args, "asymmetry_change_matrix.csv", index=True)

res, a = evaluate(X, y, feature_names=FEATURES)
sc, sel = loso(X, y, feature_names=FEATURES)
m = threshold_metrics(y, sc)
rows = [dict(scheme="repeated 4-fold (25 partitions)", AUC=res["rcv_mean"], SD=res["rcv_sd"]),
        dict(scheme="LOSO", AUC=m["AUC"], BA=m["BA"], MCC=m["MCC"], top_pair=res["top_pair"], top_folds=res["top_folds"])]
for clf in ["LR"]:
    aa = repeated_cv(X, y, clf=clf)
    rows.append(dict(scheme=f"repeated 4-fold, SHAP2-{clf}", AUC=aa.mean(), SD=aa.std(ddof=1)))
if not args.skip_lpo:
    lpo_auc, lpo = leave_pair_out(X, y)
    pair = lpo.features.value_counts()
    rows.append(dict(scheme="leave-pair-out (143 pairs)", AUC=lpo_auc,
                     top_pair="+".join(FEATURES[i].replace("_power_delta_AI", "") for i in pair.index[0]),
                     top_folds=int(pair.iloc[0])))
summary = pd.DataFrame(rows)
print(summary.round(4).to_string(index=False))
save(summary, args, "internal_discrimination.csv")
save(pd.DataFrame({"seed": range(len(a)), "AUC": a}), args, "repeated_cv_by_seed.csv")

# Controls on the same partitions (Table 2)
S = session_powers(T0)
XB = session_asymmetry(S, base, pts, "B").values
XT = session_asymmetry(S, base, pts, "T").values
ctl, per = run_controls(X, XB, XT, base, pts, y)
right = (base.loc[pts, "Side"] == "right").values           # refit within the 18 right-side patients
aR = repeated_cv(X[right], y[right])
ctl = pd.concat([ctl, pd.DataFrame([dict(config="Right side only, change aligned (SHAP2-XGB; n=18)",
                                         AUC_mean=aR.mean(), AUC_sd=aR.std(ddof=1))])], ignore_index=True)
print(ctl.round(4).to_string(index=False))
save(ctl, args, "controls_summary.csv"); save(per, args, "controls_by_seed.csv")

# LOSO probabilities for the ROC panel (change, single sessions, clinical, side)
C = base.loc[pts, CLIN_NUM + CLIN_CAT].reset_index(drop=True)
pred = {"Patient": pts, "actual": y, "EEG change": sc,
        "Session T EEG": loso(XT, y)[0], "Baseline EEG": loso(XB, y)[0]}
for name, cols in [("Clinical", (CLIN_NUM, CLIN_CAT)), ("Side", ([], ["Side"]))]:
    v = np.zeros(len(y))
    for i in range(len(y)):
        tr = np.delete(np.arange(len(y)), i)
        v[i] = clinical_pipeline(*cols).fit(C.iloc[tr], y[tr]).predict_proba(C.iloc[[i]])[0, 1]
    pred[name] = v
pred = pd.DataFrame(pred)
print("LOSO AUC:", {k: round(roc_auc_score(y, pred[k]), 3) for k in pred.columns[2:]})
save(pred, args, "loso_predictions.csv")
