"""Step 5. Perturbation fragility index and epoch reliability (Table 3, Table S13, Figs. 2d and 3a; ~25 min).

Outputs (results/):
  perturbation_curve.csv, perturbation_summary.csv   random removal of 2-20% of epochs, FI_p
  epoch_reliability.csv                              split-half, sampling SD, effect-to-noise per descriptor
  recording_requirement.csv                          epochs and minutes per session for reliability 0.8 / 0.9
  epoch_subsampling.csv                              AUC with 5-40 epochs per session
"""
import pandas as pd

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _common import load_core, parser, save, setup

from laha.fragility import fragility_index, perturbation_curve
from laha.model import evaluate
from laha.reliability import epoch_reliability, epoch_subsampling, epochs_per_session, recording_requirement

p = parser(__doc__)
p.add_argument("--draws", type=int, default=20, help="random removals per fraction (default 20)")
p.add_argument("--skip-subsampling", action="store_true")
args = p.parse_args(); setup(args)

T0, base, pts, y, D = load_core(args)
ref = evaluate(D.values, y, with_loso=False)[0]["rcv_mean"]

pc = perturbation_curve(T0, base, pts, y, draws=args.draws)
s = pc.groupby("p").rcv_auc.agg(["median", "mean", lambda x: x.quantile(.025), lambda x: x.quantile(.975)])
s.columns = ["median", "mean", "q025", "q975"]
s["FI"] = [fragility_index(ref, pc[pc.p == q].rcv_auc) for q in s.index]
s["reference_auc"] = ref
print(s.round(4).to_string())
save(pc, args, "perturbation_curve.csv"); save(s, args, "perturbation_summary.csv", index=True)

rel = epoch_reliability(T0, base, pts, y).round(5)
sel = rel.set_index("feature").loc[["T7_T8_alpha_power_delta_AI", "T7_T8_delta_power_delta_AI"]]
print(sel[["split_half_r", "spearman_brown", "sampling_sd", "between_sd", "cohen_d", "effect_to_noise"]].round(3).to_string())
print("median split-half over 40:", round(rel.split_half_r.median(), 3))
save(rel, args, "epoch_reliability.csv")

n = epochs_per_session(T0, pts)
print(f"accepted epochs per B/T session: median {n.median()} (IQR {n.quantile(.25)}-{n.quantile(.75)})")
save(n.rename("epochs").reset_index(), args, "epochs_per_session.csv")
req = recording_requirement(rel, n_half=n.median() / 2)
print(req.to_string(index=False)); save(req, args, "recording_requirement.csv")

if not args.skip_subsampling:
    sub = epoch_subsampling(T0, base, pts, y)
    print(sub.groupby("n_epochs")[["r_alpha_vs_full", "r_delta_vs_full", "rcv_auc"]].mean().round(3).to_string())
    save(sub, args, "epoch_subsampling.csv")
