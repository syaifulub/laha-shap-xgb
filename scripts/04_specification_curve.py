"""Step 4. Specification curve (10 preprocessing variants x k in {1,2,3,5,10} x {XGBoost, logistic})
against permuted-label null curves, and its global tests (Table S12, Fig. 2c).

    python scripts/04_specification_curve.py                    # observed curve + 500 null curves (~1.5 h)
    python scripts/04_specification_curve.py --stop 20          # quick look: 20 null curves
    python scripts/04_specification_curve.py --start 0 --stop 250     # split runs: then --start 250 --stop 500

Null curves of each range go to results/spec_null_parts/ (resumable; ranges can run in parallel)
and are merged into results/specification_curve_null.csv.
Permutation i uses the seed schedule of fragility.permuted_labels, so the 500 curves of the paper
are reproduced exactly.
"""
import os

import numpy as np
import pandas as pd

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _common import load_core, load_epochs, parser, save, setup

from laha.fragility import curve_inference, null_curves, spec_curve, variant_matrices

p = parser(__doc__)
p.add_argument("--start", type=int, default=0)
p.add_argument("--stop", type=int, default=500)
p.add_argument("--skip-observed", action="store_true", help="reuse results/specification_curve.csv")
args = p.parse_args(); setup(args)

T0, base, pts, y, D = load_core(args)
tables = {v: load_epochs(args, v) for v in ["original", "notch", "altbands", "ica", "oc"]}
Xs = variant_matrices(tables, base, pts)

obs_csv = os.path.join(args.out, "specification_curve.csv")
if args.skip_observed and os.path.exists(obs_csv):
    S = pd.read_csv(obs_csv)
else:
    S = spec_curve(Xs, y).sort_values("auc").reset_index(drop=True)
    save(S, args, "specification_curve.csv")
print(f"observed: median AUC {S.auc.median():.3f} (IQR {S.auc.quantile(.25):.3f}-{S.auc.quantile(.75):.3f}), "
      f"SR70 {np.mean(S.auc >= 0.7):.2f}")

# each range writes its own part, so ranges can run in parallel; all parts are then merged
part = os.path.join(args.out, "spec_null_parts", f"null_{args.start}_{args.stop}.csv")
pdir = os.path.dirname(part); os.makedirs(pdir, exist_ok=True)
read_parts = lambda: [pd.read_csv(os.path.join(pdir, f)) for f in sorted(os.listdir(pdir)) if f.endswith(".csv")]
other = {i for P in read_parts() for i in P.perm} - (set(pd.read_csv(part).perm) if os.path.exists(part) else set())
null_curves(Xs, y, args.start, args.stop, part, skip=other)
parts = read_parts()
N = pd.concat(parts).drop_duplicates("perm").sort_values("perm")
save(N, args, "specification_curve_null.csv")
print(f"{len(N)} null curves in total")
null = N.drop(columns="perm").values
inf = curve_inference(S.auc.values, null)
print(inf.round(4).to_string())
save(inf, args, "specification_curve_inference.csv", index=True)
