"""Compare a rerun (results/) with the paper's tables (results/expected/).

    python scripts/verify_results.py            # tolerance 1e-4 (tables of the paper are rounded to 4-5 decimals)
    python scripts/verify_results.py --tol 1e-3

Checks every file present in both folders under the same name, column by column (numeric columns
with the tolerance, others exactly), and lists the files not yet produced.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out", default=str(ROOT / "results")); ap.add_argument("--tol", type=float, default=1e-4)
args = ap.parse_args()
exp_dir, out_dir = ROOT / "results" / "expected", Path(args.out)
ok = bad = 0; missing = []
for e in sorted(exp_dir.glob("*.csv")):
    o = out_dir / e.name
    if not o.exists():
        missing.append(e.name); continue
    A, B = pd.read_csv(o), pd.read_csv(e)
    common = [c for c in B.columns if c in A.columns]
    partial = len(A) < len(B)
    if not common or len(A) > len(B):
        print(f"DIFF  {e.name}: shape {A.shape} vs {B.shape}"); bad += 1; continue
    if "n_null" in A and "n_null" in B and A.n_null.iloc[0] != B.n_null.iloc[0]:
        print(f"PART  {e.name}: computed from {int(A.n_null.iloc[0])} of {int(B.n_null.iloc[0])} null curves; rerun step 4 fully to compare")
        continue
    keys = [c for c in ["mode", "d", "seed", "perm"] if c in A and c in B]
    if partial and keys:                     # match rows of a partial run on their keys
        B = A[keys].merge(B, on=keys, how="left")
    else:
        B = B.iloc[:len(A)].reset_index(drop=True)
    worst = 0.0; mismatch = []
    for c in common:
        if pd.api.types.is_numeric_dtype(B[c]) and pd.api.types.is_numeric_dtype(A[c]):
            d = np.nanmax(np.abs(A[c].values - B[c].values)) if len(B) else 0.0
            worst = max(worst, d if np.isfinite(d) else 0.0)
            if d > args.tol: mismatch.append(c)
        elif not A[c].astype(str).equals(B[c].astype(str)):
            mismatch.append(c)
    if mismatch:
        print(f"DIFF  {e.name}: {mismatch[:5]} (largest numeric difference {worst:.2e})"); bad += 1
    else:
        tag = f"PART  {e.name}: first {len(A)} of {len(pd.read_csv(e))} rows match" if partial else f"OK    {e.name}"
        print(f"{tag} ({len(common)} columns, largest difference {worst:.1e})"); ok += 1
print(f"\n{ok} files match, {bad} differ, {len(missing)} not produced yet" + (f": {', '.join(missing)}" if missing else ""))
