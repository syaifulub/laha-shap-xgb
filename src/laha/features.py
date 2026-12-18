"""Session aggregation and the side-aligned longitudinal asymmetry representation.

For patient i, pair j = (l, r), band b and session s:
    A_ijbs = d_i (P_l - P_r) / (P_l + P_r + eps),   d_i = +1 if Side = left, -1 if right
    D_ijb  = A_ijbT - A_ijbB      (the side-aligned B-to-T asymmetry change)
If Side denotes the affected hemisphere, the numerator is ipsilesional minus
contralesional power ("lesion-aligned"); this meaning could not be confirmed.
"""
import numpy as np
import pandas as pd

from .config import BANDS, EPS, FEATURES, PAIRS, POWER_COLS


def side_sign(base, patients, flip=()):
    d = np.where(base.loc[patients, "Side"].values == "left", 1, -1).astype(float)
    for p in flip:
        d[list(patients).index(p)] *= -1
    return d


def session_powers(epochs, agg="median"):
    """Median (or mean) band powers of the accepted epochs of each patient-session."""
    return epochs[epochs.accepted].groupby(["Patient", "Session"])[POWER_COLS].agg(agg)


def session_asymmetry(S, base, patients, session, aligned=True, flip=()):
    """Asymmetry A of one session (patients x 40) from session powers S."""
    d = side_sign(base, patients, flip) if aligned else np.ones(len(patients))
    Ss = S.xs(session, level="Session").reindex(patients)
    out = {}
    for l, r in PAIRS:
        for b in BANDS:
            L = Ss[f"{l}_{b}_power"].values
            R = Ss[f"{r}_{b}_power"].values
            out[f"{l}_{r}_{b}_power_delta_AI"] = d * (L - R) / (L + R + EPS)
    return pd.DataFrame(out, index=pd.Index(patients, name="Patient"))[FEATURES]


def asymmetry_change(epochs, base, patients, s0="B", s1="T", agg="median", aligned=True, flip=()):
    """Side-aligned asymmetry change D = A(s1) - A(s0), patients x 40 descriptors."""
    S = session_powers(epochs, agg)
    return (session_asymmetry(S, base, patients, s1, aligned, flip)
            - session_asymmetry(S, base, patients, s0, aligned, flip))


def change_from_arrays(groups, d, L_idx, R_idx, patients, select=None, rng=None):
    """Fast D from per-session power arrays; ``select(n, rng)`` picks epoch indices per session."""
    out = np.zeros((len(patients), len(L_idx)))
    for i, p in enumerate(patients):
        A = {}
        for s in ("B", "T"):
            g = groups[(p, s)]
            sel = np.arange(len(g)) if select is None else select(len(g), rng)
            M = np.median(g[sel], axis=0)
            A[s] = d[i] * (M[L_idx] - M[R_idx]) / (M[L_idx] + M[R_idx] + EPS)
        out[i] = A["T"] - A["B"]
    return out


def power_arrays(epochs, patients):
    """Per patient-session arrays of accepted-epoch powers and column indices of left/right powers."""
    E = epochs[epochs.accepted & epochs.Session.isin(["B", "T"]) & epochs.Patient.isin(patients)]
    groups = {k: g[POWER_COLS].values for k, g in E.groupby(["Patient", "Session"])}
    fp = [(f.split("_")[0], f.split("_")[1], f.split("_")[2]) for f in FEATURES]
    L_idx = [POWER_COLS.index(f"{l}_{b}_power") for l, r, b in fp]
    R_idx = [POWER_COLS.index(f"{r}_{b}_power") for l, r, b in fp]
    return groups, L_idx, R_idx
