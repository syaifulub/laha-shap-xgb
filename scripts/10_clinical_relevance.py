"""Step 10. Clinical and engineering relevance (Table S17): established qEEG indices as comparators,
the smallest montage whose common average reference keeps the marker, and compute time (~5 min).

Outputs (results/):
  standard_indices.csv            repeated-CV and LOSO AUC of the B-to-T change of DAR, DTABR and BSI
  standard_indices_values.csv     the index changes per patient
  car_subsets.csv                 marker with the reference from 4, 6, 8, 12 or 16 channels
  compute_time.csv                CPU seconds to score one patient (B and T recordings)
"""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from _common import load_core, parser, save, setup

from laha.clinical import INDEX_NAMES, index_change
from laha.config import FEATURES, SELECTED
from laha.controls import rcv_fn
from laha.features import asymmetry_change
from laha.model import evaluate, fit_predict, make_clf
from laha.montage import SUBSETS, car_subset_epochs
from laha.preprocessing import file_epochs, finish
from laha.reliability import split_half_simple

p = parser(__doc__)
p.add_argument("--skip-montage", action="store_true")
args = p.parse_args(); setup(args)
T0, base, pts, y, D = load_core(args)

# ---- 1. established indices, same partitions, fold-local logistic regression
I = index_change(T0, pts)
save(I.assign(Group=base.loc[pts, "Group"].values), args, "standard_indices_values.csv", index=True)


def lr_fn(X):
    return lambda tr, te: make_clf("LR").fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]


def lr_loso(X):
    sc = np.zeros(len(y))
    for i in range(len(y)):
        tr = np.delete(np.arange(len(y)), i)
        sc[i] = make_clf("LR").fit(X[tr], y[tr]).predict_proba(X[[i]])[0, 1]
    return roc_auc_score(y, sc)


rows = []
for name, cols in [(n, [n]) for n in INDEX_NAMES] + [("DAR + DTABR + BSI", INDEX_NAMES)]:
    X = I[cols].values
    r = rcv_fn(lr_fn(X), y)[:, 0]
    rows.append(dict(index=name, rcv_mean=r.mean(), rcv_sd=r.std(ddof=1), loso=lr_loso(X),
                     median_active=I.loc[y == 1, cols[0]].median() if len(cols) == 1 else np.nan,
                     median_sham=I.loc[y == 0, cols[0]].median() if len(cols) == 1 else np.nan))
r0, _ = evaluate(D.values, y)
rows.append(dict(index="Side-aligned asymmetry change (SHAP2-XGB)", rcv_mean=r0["rcv_mean"], rcv_sd=r0["rcv_sd"], loso=r0["loso"]))
std = pd.DataFrame(rows); print(std.round(4).to_string(index=False))
save(std, args, "standard_indices.csv")

# ---- 2. common average reference from fewer channels
if not args.skip_montage:
    tabs = car_subset_epochs(os.path.join(args.data_dir, "Raw_Data"))
    t78 = [f for f in FEATURES if f.startswith("T7_T8_")]
    rows = []
    for n, T in tabs.items():
        chs = {c.upper() for c in SUBSETS[n]}
        within = [f for f in FEATURES if f.split("_")[0] in chs and f.split("_")[1] in chs]
        Dn = asymmetry_change(T, base, pts)
        rt, _ = evaluate(Dn[t78].values, y, feature_names=t78)
        rw, _ = evaluate(Dn[within].values, y, feature_names=within)
        sh = split_half_simple(T, base, pts, SELECTED)
        rows.append(dict(channels=n, montage=" ".join(SUBSETS[n]), accepted_epochs=int(T.accepted.sum()),
                         t78_rcv=rt["rcv_mean"], t78_rcv_sd=rt["rcv_sd"], t78_loso=rt["loso"],
                         pool=len(within), pool_rcv=rw["rcv_mean"], pool_rcv_sd=rw["rcv_sd"], pool_loso=rw["loso"],
                         pool_top_pair=rw["top_pair"], alpha_split_half=sh[0], delta_split_half=sh[1]))
        print(f"{n:2d} channels: T7-T8 pool {rt['rcv_mean']:.3f} | within-montage pool ({len(within)}) "
              f"{rw['rcv_mean']:.3f}, {rw['top_pair']} | split-half {sh.round(2)}")
    save(pd.DataFrame(rows), args, "car_subsets.csv")

# ---- 3. compute time to score one patient (read EDF, preprocess, features, SHAP2-XGB prediction)
from laha.io import load_manifest
man = load_manifest(); times = []
for pt in pts[:8]:
    t = time.process_time()
    rows = []
    for _, m in man[(man.Patient == pt) & man.Session.isin(["B", "T"])].iterrows():
        rr, _ = file_epochs(os.path.join(args.data_dir, "Raw_Data", m.relative_path))
        for r in rr:
            r["source_file"] = m.source_file
        rows += rr
    Tp = finish(rows, man)
    x = asymmetry_change(Tp, base, np.array([pt]))[FEATURES].values
    keep = pts != pt
    fit_predict(D.values[keep], y[keep], x)
    times.append(dict(patient=pt, cpu_seconds=time.process_time() - t,
                      recording_minutes=len(Tp) * 4 / 60))
ct = pd.DataFrame(times)
print(f"CPU time per patient (B + T, incl. model fit): median {ct.cpu_seconds.median():.2f} s "
      f"for {ct.recording_minutes.median():.1f} min of EEG")
save(ct, args, "compute_time.csv")
