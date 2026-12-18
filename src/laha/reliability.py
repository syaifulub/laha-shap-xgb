"""Epoch reliability of the 40 asymmetry-change descriptors and the recording length it implies."""
import numpy as np
import pandas as pd

from .config import EPOCH_S, FEATURES
from .features import change_from_arrays, power_arrays, side_sign
from .model import evaluate


def epoch_reliability(T0, base, patients, y, n_split=200, n_boot=200, seed=0):
    """Split-half reliability (Spearman-Brown corrected), within-session bootstrap sampling SD,
    between-patient SD, group difference, Cohen's d and effect-to-noise ratio per descriptor.

    Split-half: in each of ``n_split`` draws the accepted epochs of every B and T session are
    split at random into halves, D is computed from each half, and the across-patient
    correlation of the two half-estimates is averaged over draws.
    """
    groups, L, R = power_arrays(T0, patients)
    d = side_sign(base, patients)
    rng = np.random.default_rng(seed)
    full = change_from_arrays(groups, d, L, R, patients)
    rs = []
    for _ in range(n_split):
        h1 = np.zeros_like(full); h2 = np.zeros_like(full)
        for i, p in enumerate(patients):
            A1, A2 = {}, {}
            for s in ("B", "T"):
                g = groups[(p, s)]; perm = rng.permutation(len(g))
                for sel, Ad in [(perm[:len(g) // 2], A1), (perm[len(g) // 2:], A2)]:
                    M = np.median(g[sel], axis=0)
                    Ad[s] = d[i] * (M[L] - M[R]) / (M[L] + M[R] + 1e-12)
            h1[i] = A1["T"] - A1["B"]; h2[i] = A2["T"] - A2["B"]
        rs.append([np.corrcoef(h1[:, j], h2[:, j])[0, 1] for j in range(len(FEATURES))])
    r = np.mean(rs, 0)
    B = np.array([change_from_arrays(groups, d, L, R, patients, select=lambda n, g: g.integers(0, n, n), rng=rng)
                  for _ in range(n_boot)])
    noise_sd = np.sqrt((B.std(0, ddof=1) ** 2).mean(0))
    between_sd = full.std(0, ddof=1)
    diff = full[y == 1].mean(0) - full[y == 0].mean(0)
    pooled = np.sqrt((full[y == 1].var(0, ddof=1) * (y.sum() - 1) + full[y == 0].var(0, ddof=1) * ((1 - y).sum() - 1)) / (len(y) - 2))
    return pd.DataFrame(dict(feature=FEATURES, split_half_r=r, spearman_brown=2 * r / (1 + r),
                             sampling_sd=noise_sd, between_sd=between_sd, group_diff=diff, cohen_d=diff / pooled,
                             effect_to_noise=np.abs(diff) / noise_sd, sampling_reliability=1 - noise_sd ** 2 / between_sd ** 2))


def epochs_per_session(T0, patients):
    E = T0[T0.accepted & T0.Session.isin(["B", "T"]) & T0.Patient.isin(patients)]
    return E.groupby(["Patient", "Session"]).size()


def spearman_brown(r_half, n_half, n):
    """Projected reliability of an estimate from n epochs, given split-half r from n_half epochs."""
    q = np.asarray(n) / n_half
    return q * r_half / (1 + (q - 1) * r_half)


def epochs_needed(r_half, n_half, target):
    """Epochs per session for a target reliability (Spearman-Brown inversion)."""
    return n_half * target * (1 - r_half) / (r_half * (1 - target))


def recording_requirement(rel, n_half, targets=(0.8, 0.9)):
    rel = rel.set_index("feature")
    rows = []
    for name, r in [(f, rel.loc[f, "split_half_r"]) for f in ["T7_T8_alpha_power_delta_AI", "T7_T8_delta_power_delta_AI"]] + \
                   [("median of 40 descriptors", rel.split_half_r.median())]:
        for t in targets:
            n = epochs_needed(r, n_half, t)
            rows.append(dict(feature=name, target_reliability=t, epochs_per_session=round(n),
                             minutes_per_session=round(n * EPOCH_S / 60, 1)))
    return pd.DataFrame(rows)


def epoch_subsampling(T0, base, patients, y, ns=(5, 10, 15, 20, 30, 40), draws=10, seed=1):
    """Agreement with the full-length estimate and repeated-CV AUC when only n epochs per session are used."""
    groups, L, R = power_arrays(T0, patients)
    d = side_sign(base, patients)
    rng = np.random.default_rng(seed)
    full = change_from_arrays(groups, d, L, R, patients)
    ja, jd = FEATURES.index("T7_T8_alpha_power_delta_AI"), FEATURES.index("T7_T8_delta_power_delta_AI")
    rows = []
    for n in ns:
        for b in range(draws):
            Dn = change_from_arrays(groups, d, L, R, patients,
                                    select=lambda m, g, n=n: g.choice(m, min(n, m), replace=False), rng=rng)
            rows.append(dict(n_epochs=n, draw=b, r_alpha_vs_full=np.corrcoef(Dn[:, ja], full[:, ja])[0, 1],
                             r_delta_vs_full=np.corrcoef(Dn[:, jd], full[:, jd])[0, 1],
                             rcv_auc=evaluate(Dn, y, seeds=range(5), with_loso=False)[0]["rcv_mean"]))
    return pd.DataFrame(rows)


def split_half_simple(T, base, patients, feats, n=100, seed=0):
    """Split-half r of selected descriptors with epochs assigned to halves at random (used for reference comparisons)."""
    from .features import asymmetry_change
    rng = np.random.default_rng(seed)
    acc = T[T.accepted].copy(); rs = []
    for _ in range(n):
        acc["h"] = rng.integers(0, 2, len(acc))
        A = asymmetry_change(acc[acc.h == 0], base, patients)[feats]
        B = asymmetry_change(acc[acc.h == 1], base, patients)[feats]
        rs.append([np.corrcoef(A[c], B[c])[0, 1] for c in feats])
    return np.mean(rs, 0)


def patient_score_stability(T0, base, patients, y, features, n_boot=200, seed=0):
    """Measurement stability of each patient's score: within-session bootstrap of epochs, scored by
    the leave-one-out model on the fixed features (fitted on the other patients' full-length data).
    Returns per-patient flip rate (share of resamples whose class differs from the full-length one)
    and the 5th-95th percentile range of the probability."""
    from xgboost import XGBClassifier
    from .config import FEATURES, XGB_PARAMS
    groups, L, R = power_arrays(T0, patients)
    d = side_sign(base, patients)
    rng = np.random.default_rng(seed)
    full = change_from_arrays(groups, d, L, R, patients)
    idx = [FEATURES.index(f) for f in features]
    models, p_full = [], np.zeros(len(y))
    for i in range(len(y)):
        tr = np.delete(np.arange(len(y)), i)
        m = XGBClassifier(**XGB_PARAMS).fit(full[tr][:, idx], y[tr]); models.append(m)
        p_full[i] = m.predict_proba(full[[i]][:, idx])[0, 1]
    P = np.zeros((n_boot, len(y)))
    for b in range(n_boot):
        Db = change_from_arrays(groups, d, L, R, patients, select=lambda n, g: g.integers(0, n, n), rng=rng)
        for i in range(len(y)):
            P[b, i] = models[i].predict_proba(Db[[i]][:, idx])[0, 1]
    flip = ((P >= 0.5) != (p_full >= 0.5)).mean(0)
    return pd.DataFrame(dict(Patient=patients, group=y, p_full=p_full, flip_rate=flip,
                             p05=np.percentile(P, 5, axis=0), p95=np.percentile(P, 95, axis=0)))
