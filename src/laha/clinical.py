"""Established quantitative EEG indices of stroke, as comparators for the asymmetry-change marker.

From the median band powers of each patient-session (same accepted epochs as the marker):
  DAR    delta / alpha power, powers summed over the 16 channels
  DTABR  (delta + theta) / (alpha + beta), powers summed over the 16 channels
  BSI    band-level pairwise brain symmetry index: mean over the 8 homologous pairs and the
         delta, theta, alpha and beta bands (1-30 Hz) of |(R - L) / (R + L)|. The original pdBSI
         (van Putten 2004; Sheorajpanday et al. 2009) averages over 1-Hz bins of 1-25 Hz; the
         band-level form is the closest available from band powers.
Each index enters as its B-to-T change.
"""
import numpy as np
import pandas as pd

from .config import CH16, PAIRS
from .features import session_powers

INDEX_NAMES = ["DAR", "DTABR", "BSI"]


def _tot(S, band):
    return S[[f"{c.upper()}_{band}_power" for c in CH16]].sum(axis=1)


def session_indices(S):
    out = pd.DataFrame(index=S.index)
    out["DAR"] = _tot(S, "delta") / _tot(S, "alpha")
    out["DTABR"] = (_tot(S, "delta") + _tot(S, "theta")) / (_tot(S, "alpha") + _tot(S, "beta"))
    bsi = []
    for l, r in PAIRS:
        for b in ["delta", "theta", "alpha", "beta"]:
            L, R = S[f"{l}_{b}_power"], S[f"{r}_{b}_power"]
            bsi.append(((R - L) / (R + L)).abs())
    out["BSI"] = np.mean(bsi, axis=0)
    return out


def index_change(epochs, patients, s0="B", s1="T"):
    """B-to-T change of DAR, DTABR and BSI (patients x 3)."""
    I = session_indices(session_powers(epochs))
    return (I.xs(s1, level="Session").reindex(patients) - I.xs(s0, level="Session").reindex(patients))[INDEX_NAMES]


# ---------------------------------------------------------------- spectral pdBSI (van Putten 2004; Sheorajpanday et al. 2009)

def session_psd(raw_dir, manifest, patients, sessions=("B", "T"), fmin=1.0, fmax=25.0):
    """Median Welch PSD (0.5-Hz bins, fmin-fmax) of the accepted epochs of each patient-session,
    original pipeline (CAR, 1-45 Hz, 4-s epochs, 200 uV rejection). Returns {(patient, session): (freqs, 16 x F)}."""
    import os
    from scipy.signal import butter, sosfiltfilt, welch
    from .config import BANDPASS, EPOCH_S, PTP_REJECT_UV
    from .io import channel_names, read_edf, segments
    out, f_keep = {}, None
    man = manifest[manifest.Patient.isin(patients) & manifest.Session.isin(sessions)]
    acc = {}
    for _, m in man.iterrows():
        E = read_edf(os.path.join(raw_dir, m.relative_path)); fs = E["fs"]
        chs, _ = channel_names(E); spr = int(round(E["rdur"] * fs)); L = int(EPOCH_S * fs)
        sos = butter(4, list(BANDPASS), "band", fs=fs, output="sos")
        for a, b in segments(E):
            X = np.vstack([E["sig"][c][a * spr:b * spr] for c in chs])
            if X.shape[1] <= 27:
                continue
            X = sosfiltfilt(sos, X - X.mean(0), axis=1)
            for k in range(X.shape[1] // L):
                x = X[:, k * L:(k + 1) * L]
                if np.ptp(x, axis=1).max() > PTP_REJECT_UV:
                    continue
                f, P = welch(x, fs, window="hann", nperseg=int(2 * fs), axis=1)
                keep = (f >= fmin) & (f <= fmax); f_keep = f[keep]
                acc.setdefault((m.Patient, m.Session), []).append(P[:, keep])
    for key, ps in acc.items():
        out[key] = (f_keep, np.median(np.stack(ps), axis=0))
    return out


def pdbsi_change(psd, base, patients):
    """B-to-T change of the spectral pdBSI (mean over 8 pairs and 1-25 Hz bins of |(R-L)/(R+L)|) and of a
    side-aligned directional BSI (mean of d (L-R)/(L+R), d = +1 for Side left)."""
    from .config import CH16, PAIRS
    up = [c.upper() for c in CH16]
    li = [up.index(l) for l, r in PAIRS]; ri = [up.index(r) for l, r in PAIRS]
    d = np.where(base.loc[patients, "Side"].values == "left", 1, -1)
    rows = []
    for i, p in enumerate(patients):
        v = {}
        for s in ("B", "T"):
            _, P = psd[(p, s)]
            Lp, Rp = P[li], P[ri]
            v[s] = (np.mean(np.abs((Rp - Lp) / (Rp + Lp))), d[i] * np.mean((Lp - Rp) / (Lp + Rp)))
        rows.append(dict(Patient=p, pdBSI=v["T"][0] - v["B"][0], dBSI_aligned=v["T"][1] - v["B"][1]))
    return pd.DataFrame(rows).set_index("Patient")
