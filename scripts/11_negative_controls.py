"""Step 11. Negative controls (Table S17): the full SHAP2-XGBoost pipeline applied to within-session
pseudo-changes, i.e. the second minus the first half of the baseline (B) or post-treatment (T)
session, where no intervention separates the halves (~2 min).

Output: results/negative_controls.csv
"""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import numpy as np
import pandas as pd

from _common import load_core, parser, save, setup

from laha.config import FEATURES
from laha.fragility import pseudo_change
from laha.model import evaluate

p = parser(__doc__)
p.add_argument("--random-draws", type=int, default=10)
args = p.parse_args(); setup(args)
T0, base, pts, y, D = load_core(args)

rows = []
for s in ["B", "T"]:
    r, _ = evaluate(pseudo_change(T0, base, pts, s).values, y, feature_names=FEATURES)
    rows.append(dict(control=f"Session {s}, second minus first half (recording order)", **r))
    rng = np.random.default_rng(0 if s == "B" else 1); a = []
    for _ in range(args.random_draws):
        a.append(evaluate(pseudo_change(T0, base, pts, s, "random", rng).values, y, with_loso=False)[0]["rcv_mean"])
    rows.append(dict(control=f"Session {s}, random halves ({args.random_draws} draws)", rcv_mean=np.mean(a), rcv_sd=np.std(a, ddof=1)))
r, _ = evaluate(D.values, y, feature_names=FEATURES)
rows.append(dict(control="Real B-to-T change (reference)", **r))
out = pd.DataFrame(rows); print(out.round(4).to_string(index=False))
save(out, args, "negative_controls.csv")
