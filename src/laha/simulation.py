"""Calibrated simulation of 24-patient marker studies analysed with the actual SHAP2-XGBoost pipeline.

Calibration: the 40 observed B-to-T changes give a Ledoit-Wolf correlation matrix; each
descriptor's observed variance is split into true between-patient variance and the
epoch-sampling variance estimated by within-session bootstrap (``sampling_sd`` of the
reliability table). A study draws 11 active and 13 sham patients, shifts temporal alpha
(+) and delta (-) asymmetry change by d true-SD units, adds sampling noise, and is analysed
exactly as the real data: internal AUC = best pooled LOSO AUC over k in {1,2,3,5,10};
repeated four-fold AUC (10 partitions); true AUC = the k = 2 model fitted to the 24
patients applied to 4000 new simulated patients; fragility index = share of above-chance
repeated AUC (5 partitions) lost after re-drawing the sampling noise of 10% of epochs
(median of 10 draws).

Sensitivity modes: ``t`` uses multivariate t (4 df) between-patient and t sampling noise;
``spread`` spreads the same total shift over the alpha and delta descriptors of the three
electrode pairs most correlated with temporal alpha.
"""
import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from .config import FEATURES, KS, XGB_PARAMS
from .model import shap_rank

N1, N0 = 11, 13
IA, ID = FEATURES.index("T7_T8_alpha_power_delta_AI"), FEATURES.index("T7_T8_delta_power_delta_AI")
DF_T = 4


class Calibration:
    def __init__(self, D_obs, sampling_sd):
        D_obs = np.asarray(D_obs)
        self.sig_e = np.asarray(sampling_sd)
        cov = LedoitWolf().fit(D_obs).covariance_
        sd = np.sqrt(np.diag(cov))
        corr = cov / np.outer(sd, sd)
        v = D_obs.var(0, ddof=1)
        self.sd_true = np.sqrt(np.maximum(v - self.sig_e ** 2, 0.2 * v))
        self.cov_true = corr * np.outer(self.sd_true, self.sd_true)
        self.chol = np.linalg.cholesky(self.cov_true + 1e-10 * np.eye(len(FEATURES)))
        c = np.corrcoef(D_obs, rowvar=False)[IA]
        alpha = [j for j in range(len(FEATURES)) if FEATURES[j].endswith("alpha_power_delta_AI") and j != IA]
        neigh = sorted(alpha, key=lambda j: -abs(c[j]))[:2]
        self.spread_alpha = [IA] + neigh
        self.spread_delta = [ID] + [j - 2 for j in neigh]   # delta sits two columns before alpha within a pair

    def draw(self, n1, n0, d, rng, mode="gaussian"):
        """Between-patient signal S, sampling noise e, labels y and the indices carrying the effect."""
        p = len(FEATURES); mu = np.zeros(p)
        if mode == "spread":
            for j in self.spread_alpha: mu[j] = d / np.sqrt(3) * self.sd_true[j]
            for j in self.spread_delta: mu[j] = -d / np.sqrt(3) * self.sd_true[j]
            eff = set(self.spread_alpha + self.spread_delta)
        else:
            mu[IA] = d * self.sd_true[IA]; mu[ID] = -d * self.sd_true[ID]; eff = {IA, ID}
        if mode == "gaussian":
            S1 = rng.multivariate_normal(mu, self.cov_true, n1)
            S0 = rng.multivariate_normal(np.zeros(p), self.cov_true, n0)
            S = np.vstack([S1, S0]); y = np.r_[np.ones(n1), np.zeros(n0)].astype(int)
            e = rng.normal(0, 1, S.shape) * self.sig_e
            return S, e, y, eff
        y = np.r_[np.ones(n1), np.zeros(n0)].astype(int)
        if mode == "t":
            z = rng.normal(size=(n1 + n0, p)) @ self.chol.T
            S = z * np.sqrt(DF_T / rng.chisquare(DF_T, size=(n1 + n0, 1))) * np.sqrt((DF_T - 2) / DF_T) + np.outer(y, mu)
            e = rng.standard_t(DF_T, size=S.shape) * np.sqrt((DF_T - 2) / DF_T) * self.sig_e
        else:
            S = rng.multivariate_normal(np.zeros(p), self.cov_true, n1 + n0) + np.outer(y, mu)
            e = rng.normal(0, 1, S.shape) * self.sig_e
        return S, e, y, eff

    def noise(self, shape, rng, mode):
        z = rng.standard_t(DF_T, size=shape) * np.sqrt((DF_T - 2) / DF_T) if mode == "t" else rng.normal(0, 1, shape)
        return z * self.sig_e


def _fit_pred(Xtr, ytr, Xte, k):
    idx = shap_rank(Xtr, ytr)[:k]
    return XGBClassifier(**XGB_PARAMS).fit(Xtr[:, idx], ytr).predict_proba(Xte[:, idx])[:, 1], idx


def loso_all_k(X, y, ks=KS):
    sc = {k: np.zeros(len(y)) for k in ks}
    for i in range(len(y)):
        tr = np.r_[0:i, i + 1:len(y)]
        rk = shap_rank(X[tr], y[tr])
        for k in ks:
            idx = rk[:k]
            sc[k][i] = XGBClassifier(**XGB_PARAMS).fit(X[tr][:, idx], y[tr]).predict_proba(X[[i]][:, idx])[0, 1]
    return {k: roc_auc_score(y, sc[k]) for k in ks}


def rcv(X, y, k=2, seeds=range(10)):
    a = []
    for s in seeds:
        oof = np.zeros(len(y))
        for tr, te in StratifiedKFold(4, shuffle=True, random_state=s).split(X, y):
            oof[te] = _fit_pred(X[tr], y[tr], X[te], k)[0]
        a.append(roc_auc_score(y, oof))
    return float(np.mean(a))


def one_study(cal, d, seed, mode="gaussian", p=0.10, draws=10, fi_seeds=range(5)):
    """Simulate and analyse one study; returns a result row."""
    rng = np.random.default_rng(seed)
    S, e, y, eff = cal.draw(N1, N0, d, rng, mode); X = S + e
    lo = loso_all_k(X, y); k_best = max(lo, key=lo.get)
    Ste, ete, yte, _ = cal.draw(2000, 2000, d, rng, mode)
    true_auc = roc_auc_score(yte, _fit_pred(X, y, Ste + ete, 2)[0])
    rcv2 = rcv(X, y, 2)
    ref5 = rcv(X, y, 2, seeds=fi_seeds); rho = np.sqrt(1 - p)
    pert = [rcv(S + rho * e + np.sqrt(1 - rho ** 2) * cal.noise(e.shape, rng, mode), y, 2, seeds=fi_seeds)
            for _ in range(draws)]
    med = float(np.median(pert)); sel = _fit_pred(X, y, X, 2)[1]
    return dict(mode=mode, d=d, seed=seed, internal_best_loso=lo[k_best], k_best=k_best, loso_k2=lo[2], rcv_k2=rcv2,
                true_auc_k2=true_auc, ref_rcv5=ref5, pert_rcv5_median=med, FI10=(ref5 - med) / max(ref5 - 0.5, 1e-3),
                true_features_selected=int(len(set(sel) & eff)))


def study_seed(d, s, mode):
    """Seeds used in the paper (base case: 150 studies per d; sensitivity: 60 per d)."""
    if mode == "gaussian":
        return 50000 + 10000 * int(d * 10) + s
    return 70000 + (5000 if mode == "spread" else 0) + int(d * 10) * 100 + s
