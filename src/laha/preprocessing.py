"""Raw EDF -> epoch-level band powers, for the original pipeline and its variants.

Original pipeline (reproduces the archived epoch table to ~5e-7 relative):
  16 channels; continuous segments from EDF+ record time stamps; instantaneous
  common average reference (CAR) of the 16 channels; zero-phase 4th-order
  Butterworth band-pass 1-45 Hz within each segment; non-overlapping 4-s epochs;
  Welch PSD per epoch (Hann window 2 s, 50% overlap); band power = sum of PSD over
  [lo, hi) x frequency resolution. An epoch is accepted when no channel exceeds
  200 uV peak to peak.

Variants (one element changed at a time):
  notch     50-Hz IIR notch (Q = 30) after band-pass
  ecg       least-squares regression of the band-passed ECG-D/ECG-I channels, then CAR
  altbands  band limits shifted by 0.5 Hz (config.ALT_BANDS)
  ica       FastICA (15 components) per file and removal of one cardiac component,
            picked by correlation with an ECG channel (|r| > 0.3) or, without ECG,
            by kurtosis > 5 and beat-like envelope periodicity (0.4-1.5 s)
  oc        only segments that contain an eyes-closed ("OC") marker, in files that carry one
  native    no CAR (archive recording reference); adds T7/T8-only peak to peak
"""
import os

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt, welch
from scipy.stats import kurtosis

from .config import ALT_BANDS, BANDPASS, BANDS, CH16, EPOCH_S, PTP_REJECT_UV
from .io import channel_names, load_manifest, read_edf, segments

VARIANT_NAMES = ["original", "notch", "ecg", "altbands", "ica", "oc", "native"]
_IT7, _IT8 = CH16.index("T7"), CH16.index("T8")


def epoch_rows(X, fs, seg_start, bands=BANDS):
    """Band powers, peak-to-peak and RMS of each non-overlapping 4-s epoch of a 16-channel segment."""
    L = int(EPOCH_S * fs)
    rows = []
    for k in range(X.shape[1] // L):
        x = X[:, k * L:(k + 1) * L]
        f, P = welch(x, fs, window="hann", nperseg=int(2 * fs), axis=1)
        df = f[1] - f[0]
        r = {"segment_start_record": seg_start, "epoch_index": k,
             "ptp": np.ptp(x, axis=1).max(), "ptp_t78": np.ptp(x[[_IT7, _IT8]], axis=1).max()}
        rms = np.sqrt((x ** 2).mean(axis=1))
        for i, c in enumerate(CH16):
            for bn, (lo, hi) in bands.items():
                r[f"{c.upper()}_{bn}_power"] = P[i, (f >= lo) & (f < hi)].sum() * df
            r[f"{c.upper()}_rms"] = rms[i]
        rows.append(r)
    return rows


def _segments_filtered(E, chs, sos, car=True):
    spr = int(round(E["rdur"] * E["fs"]))
    out = []
    for a, b in segments(E):
        X = np.vstack([E["sig"][c][a * spr:b * spr] for c in chs])
        if X.shape[1] <= 27:          # too short for zero-phase filtering
            continue
        if car:
            X = X - X.mean(0)
        out.append((sosfiltfilt(sos, X, axis=1), a))
    return out


def _ica_cardiac(E, segs, lab, sos):
    from sklearn.decomposition import FastICA
    if not segs:
        return segs, dict(removed=0, method="none", score=np.nan)
    fs = E["fs"]
    Xc = np.hstack([X for X, _ in segs])
    ica = FastICA(n_components=15, whiten="unit-variance", random_state=0, max_iter=1000)
    S = ica.fit_transform(Xc.T).T
    ecg = [lab[k] for k in ["ECG-D", "ECG-I"] if k in lab]
    pick, method, score = None, "heuristic", np.nan
    if ecg:
        spr = int(round(E["rdur"] * fs))
        g = np.hstack([sosfiltfilt(sos, E["sig"][ecg[0]][a * spr:a * spr + X.shape[1]]) for X, a in segs])
        c = np.array([abs(np.corrcoef(s, g)[0, 1]) for s in S])
        method = "ecg_corr"
        if c.max() > 0.3:
            pick, score = int(c.argmax()), float(c.max())
    else:
        best = (0, None)
        for j, s in enumerate(S):
            k = kurtosis(s)
            env = np.abs(s) - np.abs(s).mean()
            n = min(len(env), int(60 * fs))
            e = env[:n]
            ac = np.correlate(e, e, "full")[n - 1:]
            ac = ac / ac[0]
            pk = ac[int(0.4 * fs):int(1.5 * fs)].max()
            sc = pk if (k > 5 and pk > 0.25) else 0
            if sc > best[0]:
                best = (sc, j)
        if best[1] is not None:
            pick, score = best[1], float(best[0])
    if pick is not None:
        S[pick] = 0
        Xr = ica.inverse_transform(S.T).T
    else:
        Xr = Xc
    out, i0 = [], 0
    for X, a in segs:
        out.append((Xr[:, i0:i0 + X.shape[1]], a))
        i0 += X.shape[1]
    return out, dict(removed=int(pick is not None), method=method, score=score)


def file_epochs(path, variant="original"):
    """Epoch rows for one EDF file under one preprocessing variant; also returns a log dict."""
    if variant not in VARIANT_NAMES:
        raise ValueError(f"unknown variant {variant!r}; choose from {VARIANT_NAMES}")
    E = read_edf(path, with_annotations=(variant == "oc"))
    fs = E["fs"]
    chs, lab = channel_names(E)
    sos = butter(4, list(BANDPASS), "band", fs=fs, output="sos")
    bands = ALT_BANDS if variant == "altbands" else BANDS
    log = {}
    if variant == "ecg":
        ecgch = [lab[k] for k in ["ECG-D", "ECG-I"] if k in lab]
        spr = int(round(E["rdur"] * fs))
        segs = []
        for a, b in segments(E):
            X = np.vstack([E["sig"][c][a * spr:b * spr] for c in chs])
            if X.shape[1] <= 27:
                continue
            if ecgch:
                G = sosfiltfilt(sos, np.vstack([E["sig"][c][a * spr:b * spr] for c in ecgch]), axis=1)
                Xf = sosfiltfilt(sos, X, axis=1)
                beta = np.linalg.lstsq(G.T, Xf.T, rcond=None)[0]
                X = Xf - (G.T @ beta).T
                X = X - X.mean(0)
            else:
                X = sosfiltfilt(sos, X - X.mean(0), axis=1)
            segs.append((X, a))
        log = dict(ecg_channels=len(ecgch))
    else:
        segs = _segments_filtered(E, chs, sos, car=(variant != "native"))
    if variant == "notch":
        bn, an = iirnotch(50, 30, fs)
        segs = [(filtfilt(bn, an, X, axis=1), a) for X, a in segs]
    elif variant == "ica":
        segs, log = _ica_cardiac(E, segs, lab, sos)
    elif variant == "oc":
        ocs = [o for o, _, t in E["anns"] if t.strip().upper() == "OC"]
        if ocs:
            on = E["onsets"]
            kept = [(X, a) for X, a in segs if any(on[a] - 1 <= o <= on[a] + X.shape[1] / fs for o in ocs)]
            log = dict(has_oc=1, kept=len(kept), total=len(segs))
            segs = kept
        else:
            log = dict(has_oc=0, kept=len(segs), total=len(segs))
    rows = []
    for X, a in segs:
        rows.extend(epoch_rows(X, fs, a, bands))
    return rows, log


def finish(rows, manifest=None):
    """Add patient, session and the acceptance flag to a list of epoch rows."""
    manifest = load_manifest() if manifest is None else manifest
    T = pd.DataFrame(rows)
    smap = manifest.set_index("source_file").Session.to_dict()
    T["Session"] = T.source_file.map(smap)
    T["Patient"] = T.source_file.str.extract(r"IBEC (\d+) ")[0].astype(int)
    T["accepted"] = T.ptp <= PTP_REJECT_UV
    return T


def extract_epochs(raw_dir, variant="original", manifest=None, n_jobs=1, verbose=True):
    """Epoch table for all files of the manifest under one variant.

    For the ``native`` variant, ``accepted`` uses T7/T8 only and ``accepted_all``
    keeps the 16-channel rule.
    """
    manifest = load_manifest() if manifest is None else manifest
    paths = [os.path.join(raw_dir, p) for p in manifest.relative_path]
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"{len(missing)} EDF files not found, e.g. {missing[0]}")

    def one(path, sf):
        rows, log = file_epochs(path, variant)
        for r in rows:
            r["source_file"] = sf
        return rows, dict(source_file=sf, **log)

    if n_jobs == 1:
        res = []
        for i, (p, sf) in enumerate(zip(paths, manifest.source_file)):
            res.append(one(p, sf))
            if verbose and (i + 1) % 25 == 0:
                print(f"  {variant}: {i + 1}/{len(paths)} files", flush=True)
    else:
        from joblib import Parallel, delayed
        res = Parallel(n_jobs=n_jobs)(delayed(one)(p, sf) for p, sf in zip(paths, manifest.source_file))
    T = finish([r for rows, _ in res for r in rows], manifest)
    if variant == "native":
        T["accepted_all"] = T.accepted
        T["accepted"] = T.ptp_t78 <= PTP_REJECT_UV
    log = pd.DataFrame([lg for _, lg in res])
    return T, log
