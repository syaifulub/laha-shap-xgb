"""Acquisition design: recording time versus cohort size (design nomogram)."""
import numpy as np
import pandas as pd
from scipy.stats import nct, norm
from scipy.stats import t as tdist

from .reliability import spearman_brown


def power_two_sample(n1, n0, d, alpha=0.05):
    """Two-sided two-sample t-test power for a standardized difference d (noncentral t)."""
    df = n1 + n0 - 2; nc = d * np.sqrt(n1 * n0 / (n1 + n0)); tc = tdist.ppf(1 - alpha / 2, df)
    return 1 - nct.cdf(tc, df, nc) + nct.cdf(-tc, df, nc)


def n_per_group(d, power=0.8):
    n = 4
    while power_two_sample(n, n, d) < power:
        n += 1
    return n


def nomogram(r_half, n_half, d_true=(0.6, 0.8, 1.0), minutes=(2, 3.5, 6, 10, 15, None), epoch_s=4.0):
    """Observed effect d_obs = d_true * sqrt(R(minutes)); patients per group for 80% power; power at 11 vs 13."""
    rows = []
    for dt in d_true:
        for mn in minutes:
            r = 1.0 if mn is None else float(spearman_brown(r_half, n_half, mn * 60 / epoch_s))
            dobs = dt * np.sqrt(r)
            rows.append(dict(d_true=dt, minutes="unlimited" if mn is None else mn, reliability=round(r, 3),
                             d_observed=round(dobs, 3), population_AUC=round(norm.cdf(dobs / np.sqrt(2)), 3),
                             n_per_group_80pct=n_per_group(dobs), power_11v13=round(power_two_sample(11, 13, dobs), 3)))
    return pd.DataFrame(rows)


def nomogram_curves(r_half, n_half, d_true=(0.6, 0.8, 1.0), grid=np.arange(1, 30.01, 0.5), epoch_s=4.0):
    return pd.DataFrame({"minutes": grid, **{f"n_d{dt}": [n_per_group(dt * np.sqrt(spearman_brown(r_half, n_half, m * 60 / epoch_s)))
                                                         for m in grid] for dt in d_true}})
