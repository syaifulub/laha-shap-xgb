"""Step 1. Raw EDF archive -> epoch-level band powers for the original pipeline and its variants.

    python scripts/01_extract_epochs.py                       # original pipeline only (~5 min)
    python scripts/01_extract_epochs.py --variants all        # all seven tables (ICA is the slowest)

Writes results/epochs/epochs_<variant>.csv.gz and a per-file log.
"""
import os
import time

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _common import parser, save, setup

from laha.preprocessing import VARIANT_NAMES, extract_epochs

p = parser(__doc__)
p.add_argument("--variants", nargs="+", default=["original"],
               help=f"any of {VARIANT_NAMES} or 'all' (default: original)")
p.add_argument("--jobs", type=int, default=1, help="parallel processes over files")
args = p.parse_args(); setup(args)

variants = VARIANT_NAMES if args.variants == ["all"] else args.variants
raw = os.path.join(args.data_dir, "Raw_Data")
for v in variants:
    t = time.time()
    T, log = extract_epochs(raw, v, n_jobs=args.jobs)
    save(T, args, f"epochs/epochs_{v}.csv.gz")
    save(log, args, f"epochs/log_{v}.csv")
    print(f"{v}: {len(T)} epochs, {int(T.accepted.sum())} accepted, {time.time() - t:.0f} s")
