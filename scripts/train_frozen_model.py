"""Freeze the published configuration for external testing.

Fits SHAP2-XGBoost once on all 24 patients (SHAP ranking on the full cohort selects the two
descriptors; settings as in the paper) and writes models/laha_frozen_v1.json (XGBoost model)
and models/laha_frozen_v1_config.json (features, preprocessing and model settings).
The frozen model must not be refitted on a new cohort: use scripts/score_new_cohort.py.
"""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from _common import ROOT, load_core, parser, setup

from laha import __version__
from laha.config import BANDPASS, BANDS, EPOCH_S, FEATURES, PTP_REJECT_UV, XGB_PARAMS
from laha.model import shap_rank

args = parser(__doc__).parse_args(); setup(args)
T0, base, pts, y, D = load_core(args)
idx = shap_rank(D.values, y)[:2]
feats = [FEATURES[i] for i in idx]
m = XGBClassifier(**XGB_PARAMS).fit(D.values[:, idx], y)
os.makedirs(ROOT / "models", exist_ok=True)
m.save_model(str(ROOT / "models" / "laha_frozen_v1.json"))
cfg = dict(version=__version__, features=feats, xgb_params=XGB_PARAMS, threshold=0.5,
           training=dict(patients=int(len(y)), active=int(y.sum()), sham=int((1 - y).sum()),
                         in_sample_auc=float(roc_auc_score(y, m.predict_proba(D.values[:, idx])[:, 1])),
                         repeated_cv_auc=0.8245, nested_auc=0.7154,
                         note="in-sample AUC is optimistic; expect about 0.72 or less on new patients"),
           preprocessing=dict(channels="16-channel 10-20, common average reference", bandpass_hz=list(BANDPASS),
                              epoch_s=EPOCH_S, reject_ptp_uv=PTP_REJECT_UV, psd="Welch, Hann 2 s, 50% overlap",
                              aggregation="median over accepted epochs", bands=BANDS,
                              representation="side-aligned B-to-T asymmetry change, d=+1 Side left, -1 right"))
with open(ROOT / "models" / "laha_frozen_v1_config.json", "w") as fh:
    json.dump(cfg, fh, indent=2)
print("frozen features:", feats, "| in-sample AUC", round(cfg["training"]["in_sample_auc"], 3))
