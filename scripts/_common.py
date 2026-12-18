"""Shared command-line options and loaders for the numbered scripts."""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from laha.config import FEATURES  # noqa: E402
from laha.io import cohort, labels, load_clinical  # noqa: E402


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--data-dir", default=str(ROOT / "data"),
                   help="folder holding Raw_Data/ and clinical_data.csv (default: data/)")
    p.add_argument("--out", default=str(ROOT / "results"), help="output folder (default: results/)")
    p.add_argument("--threads", type=int, default=1, help="BLAS/OpenMP threads (default 1, as in the paper)")
    return p


def setup(args):
    os.makedirs(args.out, exist_ok=True)
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(args.threads)
    except ImportError:
        pass


def epoch_path(args, variant="original"):
    return os.path.join(args.out, "epochs", f"epochs_{variant}.csv.gz")


def load_epochs(args, variant="original"):
    p = epoch_path(args, variant)
    if not os.path.exists(p):
        sys.exit(f"{p} not found: run scripts/01_extract_epochs.py --variants {variant} first")
    return pd.read_csv(p)


def load_core(args):
    """Original epoch table, clinical baseline rows, cohort, labels and the 24 x 40 change matrix."""
    from laha.features import asymmetry_change
    T0 = load_epochs(args)
    _, base = load_clinical(os.path.join(args.data_dir, "clinical_data.csv"))
    pts = cohort(T0, base)
    y = labels(base, pts)
    D = asymmetry_change(T0, base, pts)[FEATURES]
    return T0, base, pts, y, D


def save(df, args, name, index=False):
    path = os.path.join(args.out, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=index)
    print(f"wrote {os.path.relpath(path)}")
    return path


__all__ = ["ROOT", "parser", "setup", "load_epochs", "load_core", "save", "epoch_path", "np", "pd", "FEATURES"]
