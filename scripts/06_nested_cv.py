"""Step 6. Nested repeated cross-validation: preprocessing variant, feature count and classifier selected
in three-fold inner loops, refitted for the outer test patients (~1-2 h for 25 repetitions).

    python scripts/06_nested_cv.py                  # all ten variants (paper: 0.7154 +/- 0.1116)
    python scripts/06_nested_cv.py --original-only  # variant fixed to the original pipeline (paper: 0.7559)
    python scripts/06_nested_cv.py --repeats 5      # quick look
"""
import pandas as pd

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _common import load_core, load_epochs, parser, save, setup

from laha.config import VARIANTS
from laha.fragility import nested_seed, variant_matrices

p = parser(__doc__)
p.add_argument("--repeats", type=int, default=25)
p.add_argument("--original-only", action="store_true")
p.add_argument("--jobs", type=int, default=1)
args = p.parse_args(); setup(args)

T0, base, pts, y, D = load_core(args)
tables = {v: load_epochs(args, v) for v in ["original", "notch", "altbands", "ica", "oc"]}
Xs = variant_matrices(tables, base, pts)
variants = ["V0 original"] if args.original_only else VARIANTS
if args.jobs == 1:
    res = [nested_seed(s, Xs, y, variants) for s in range(args.repeats)]
else:
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=args.jobs)(delayed(nested_seed)(s, Xs, y, variants) for s in range(args.repeats))
auc = pd.DataFrame({"seed": range(args.repeats), "nested_auc": [r[0] for r in res]})
ch = pd.DataFrame([c for r in res for c in r[1]])
tag = "original_only" if args.original_only else "all_variants"
print(f"nested AUC {auc.nested_auc.mean():.4f} +/- {auc.nested_auc.std(ddof=1):.4f}")
print("most frequent outer feature sets:", ch.features.value_counts().head(3).to_dict())
save(auc, args, f"nested_{tag}_by_seed.csv"); save(ch, args, f"nested_{tag}_choices.csv")
