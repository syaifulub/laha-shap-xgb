"""Reduced montages: common average reference computed from a subset of channels.

The reference is the instantaneous mean of the subset channels (all containing T7 and T8);
band-pass, epoching and Welch spectra are as in the original pipeline, and the peak-to-peak
rejection uses the subset channels only. With 16 channels this is the original pipeline.
"""
import os

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from .config import BANDPASS, CH16, PTP_REJECT_UV
from .io import channel_names, load_manifest, read_edf, segments
from .preprocessing import epoch_rows, finish

# Nested, left-right symmetric subsets built outward from the temporal pair.
SUBSETS = {
    4: ["T7", "T8", "C3", "C4"],
    6: ["T7", "T8", "C3", "C4", "P7", "P8"],
    8: ["T7", "T8", "C3", "C4", "P7", "P8", "F7", "F8"],
    12: ["T7", "T8", "C3", "C4", "P7", "P8", "F7", "F8", "Fp1", "Fp2", "O1", "O2"],
    16: CH16,
}


def car_subset_epochs(raw_dir, subsets=SUBSETS, manifest=None, verbose=True):
    """Epoch tables (one per subset size) with the reference taken from the subset channels."""
    manifest = load_manifest() if manifest is None else manifest
    idx = {n: [CH16.index(c) for c in chs] for n, chs in subsets.items()}
    rows = {n: [] for n in subsets}
    for i, (rel, sf) in enumerate(zip(manifest.relative_path, manifest.source_file)):
        E = read_edf(os.path.join(raw_dir, rel)); fs = E["fs"]
        chs, _ = channel_names(E); spr = int(round(E["rdur"] * fs))
        sos = butter(4, list(BANDPASS), "band", fs=fs, output="sos")
        for a, b in segments(E):
            X = np.vstack([E["sig"][c][a * spr:b * spr] for c in chs])
            if X.shape[1] <= 27:
                continue
            for n, ix in idx.items():
                Xn = sosfiltfilt(sos, X - X[ix].mean(0), axis=1)
                for r in epoch_rows(Xn, fs, a):
                    L = int(4 * fs); k = r["epoch_index"]
                    r["ptp"] = np.ptp(Xn[ix, k * L:(k + 1) * L], axis=1).max()
                    r["source_file"] = sf
                    rows[n].append(r)
        if verbose and (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(manifest)} files", flush=True)
    out = {}
    for n in subsets:
        T = finish(rows[n], manifest)
        T["accepted"] = T.ptp <= PTP_REJECT_UV
        out[n] = T
    return out


def symmetric_subsets(n_pairs, max_n=None, seed=0):
    """All (or max_n random) montages made of T7/T8 plus n_pairs other homologous pairs."""
    from itertools import combinations
    from .config import PAIRS
    others = [(l, r) for l, r in PAIRS if l != "T7"]
    combos = list(combinations(others, n_pairs))
    if max_n is not None and max_n < len(combos):
        idx = np.random.default_rng(seed).choice(len(combos), max_n, replace=False)
        combos = [combos[i] for i in sorted(idx)]
    name = lambda c: c if c in CH16 else {"FP1": "Fp1", "FP2": "Fp2"}.get(c, c)
    return {f"{2 + 2 * n_pairs}ch_{j}": ["T7", "T8"] + [name(x) for pr in combo for x in pr]
            for j, combo in enumerate(combos)}
