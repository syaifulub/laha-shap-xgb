"""Step 7. Calibrated simulation of 24-patient studies (Tables S14-S15, Fig. 3b,c).

    python scripts/07_simulation.py --per-d 5                   # quick look (~10 min)
    python scripts/07_simulation.py                             # paper: 150 studies per d (~6-8 h, resumable)
    python scripts/07_simulation.py --mode t --per-d 60         # heavy-tailed sensitivity
    python scripts/07_simulation.py --mode spread --per-d 60    # effect spread over six descriptors

Needs results/asymmetry_change_matrix.csv (step 2) and results/epoch_reliability.csv (step 5).
Also computes the observed fragility index under the simulation protocol (real random removal of
10% of epochs within every session, 10 draws x 5 partitions).
"""
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _common import load_core, parser, save, setup

from laha.config import FEATURES
from laha.features import asymmetry_change
from laha.simulation import Calibration, one_study, rcv, study_seed

p = parser(__doc__)
p.add_argument("--mode", choices=["gaussian", "t", "spread"], default="gaussian")
p.add_argument("--per-d", type=int, default=None, help="studies per effect size (paper: 150 base, 60 sensitivity)")
p.add_argument("--jobs", type=int, default=1)
args = p.parse_args(); setup(args)

ds = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5] if args.mode == "gaussian" else [0.0, 1.0, 1.5, 2.0]
per_d = args.per_d or (150 if args.mode == "gaussian" else 60)
D = pd.read_csv(os.path.join(args.out, "asymmetry_change_matrix.csv"), index_col=0)[FEATURES].values
rel = pd.read_csv(os.path.join(args.out, "epoch_reliability.csv")).set_index("feature").loc[FEATURES]
cal = Calibration(D, rel.sampling_sd.values)

out = os.path.join(args.out, f"simulation_{args.mode}_runs.csv")
rows = pd.read_csv(out).to_dict("records") if os.path.exists(out) else []
done = {(r["d"], r["seed"]) for r in rows}
t = time.time()
for d in ds:
    todo = [study_seed(d, s, args.mode) for s in range(per_d) if (d, study_seed(d, s, args.mode)) not in done]
    if args.jobs == 1:
        rows += [one_study(cal, d, sd, args.mode) for sd in todo]
    else:
        from joblib import Parallel, delayed
        rows += Parallel(n_jobs=args.jobs)(delayed(one_study)(cal, d, sd, args.mode) for sd in todo)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"d = {d}: {per_d} studies, {time.time() - t:.0f} s", flush=True)
sim = pd.DataFrame(rows)

# Observed fragility index under the same protocol (real epochs)
T0, base, pts, y, _ = load_core(args)
X0 = asymmetry_change(T0, base, pts).values
ref5 = rcv(X0, y, 2, seeds=range(5))
acc = T0[T0.accepted]; rng = np.random.default_rng(11); pv = []
for _ in range(10):
    keep = acc.groupby(["Patient", "Session"]).sample(frac=0.9, random_state=int(rng.integers(1e9)))
    pv.append(rcv(asymmetry_change(keep, base, pts).values, y, 2, seeds=range(5)))
fi_obs = (ref5 - np.median(pv)) / (ref5 - 0.5)
print(f"observed FI under the simulation protocol: {fi_obs:.3f}")

g = sim.groupby("d")
summ = pd.DataFrame({"n": g.size(), "mean_best_loso": g.internal_best_loso.mean(), "mean_rcv2": g.rcv_k2.mean(),
                     "mean_true_auc": g.true_auc_k2.mean(),
                     "P_best_loso_ge_0.8": g.internal_best_loso.apply(lambda x: (x >= 0.8).mean()),
                     "FI_median_given_rcv_ge_0.75": g.apply(lambda x: x.loc[x.rcv_k2 >= 0.75, "FI10"].median())})
print(summ.round(3).to_string())
pos = sim[sim.rcv_k2 >= 0.75]
fr = pos[pos.FI10 >= fi_obs]
lines = [dict(quantity="observed FI (simulation protocol)", value=fi_obs),
         dict(quantity="positives (rcv >= 0.75) as fragile as observed: n", value=len(fr)),
         dict(quantity="  median true AUC", value=fr.true_auc_k2.median()),
         dict(quantity="positives less fragile: median true AUC", value=pos[pos.FI10 < fi_obs].true_auc_k2.median())]
cc = pos[(pos.d <= 1.0) | (pos.d >= 2.0)]
if cc.d.ge(2.0).nunique() > 1:
    lines.append(dict(quantity="FI ranking AUC, weak (d<=1) vs strong (d>=2) positives",
                      value=1 - roc_auc_score((cc.d >= 2.0).astype(int), cc.FI10)))
lines.append(dict(quantity="null rate of best LOSO AUC >= 0.80 (d = 0)",
                  value=(sim[sim.d == 0].internal_best_loso >= 0.8).mean()))
L = pd.DataFrame(lines); print(L.round(3).to_string(index=False))
save(summ, args, f"simulation_{args.mode}_summary_by_d.csv", index=True)
save(L, args, f"simulation_{args.mode}_key_results.csv")
