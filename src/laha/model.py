"""SHAP-guided minimal-feature learning (SHAP2-XGBoost) and patient-level validation.

Within each training partition an XGBoost model is fitted to all candidates,
TreeSHAP attributions are computed on the raw margin scale, features are ranked
by mean |SHAP| (ties broken by column order), and a second XGBoost model is fitted
from scratch on the k highest-ranked features and applied to the held-out patients.
"""
from itertools import product

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneOut, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .config import K_DEFAULT, N_FOLDS, N_REPEATS, XGB_PARAMS


def shap_rank(Xtr, ytr):
    """Column indices sorted by mean |TreeSHAP| of an XGBoost model fitted to (Xtr, ytr)."""
    m = XGBClassifier(**XGB_PARAMS).fit(Xtr, ytr)
    ph = m.get_booster().predict(xgb.DMatrix(Xtr), pred_contribs=True)[:, :-1]
    return np.argsort(-np.abs(ph).mean(0), kind="stable")


def make_clf(name="XGB"):
    if name == "XGB":
        return XGBClassifier(**XGB_PARAMS)
    if name == "LR":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000))
    raise ValueError(name)


def fit_predict(Xtr, ytr, Xte, k=K_DEFAULT, clf="XGB"):
    """Fold-local SHAP ranking + classifier on the top-k features; returns (probabilities, indices)."""
    idx = shap_rank(Xtr, ytr)[:k]
    return make_clf(clf).fit(Xtr[:, idx], ytr).predict_proba(Xte[:, idx])[:, 1], idx


def repeated_cv(X, y, k=K_DEFAULT, clf="XGB", seeds=range(N_REPEATS)):
    """Pooled out-of-fold AUC of each repeated stratified four-fold partition."""
    X = np.asarray(X); y = np.asarray(y); aucs = []
    for s in seeds:
        oof = np.zeros(len(y))
        for tr, te in StratifiedKFold(N_FOLDS, shuffle=True, random_state=s).split(X, y):
            oof[te] = fit_predict(X[tr], y[tr], X[te], k, clf)[0]
        aucs.append(roc_auc_score(y, oof))
    return np.array(aucs)


def loso(X, y, k=K_DEFAULT, clf="XGB", feature_names=None):
    """Leave-one-subject-out probabilities and the selected features of each fold."""
    X = np.asarray(X); y = np.asarray(y)
    sc = np.zeros(len(y)); sel = []
    for tr, te in LeaveOneOut().split(X):
        p, idx = fit_predict(X[tr], y[tr], X[te], k, clf)
        sc[te] = p
        if feature_names is not None:
            sel.append("+".join(sorted(feature_names[i].replace("_power_delta_AI", "") for i in idx)))
    return sc, sel


def leave_pair_out(X, y, k=K_DEFAULT):
    """Leave-pair-out AUC: every active-sham pair held out in turn (Airola et al. 2011)."""
    X = np.asarray(X); y = np.asarray(y)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    rows = []
    for i, j in product(pos, neg):
        tr = np.setdiff1d(np.arange(len(y)), [i, j])
        p, idx = fit_predict(X[tr], y[tr], X[[i, j]], k)
        rows.append(dict(pos=i, neg=j, pos_score=p[0], neg_score=p[1],
                         concordance=1.0 if p[0] > p[1] else (0.5 if p[0] == p[1] else 0.0),
                         features=tuple(sorted(idx))))
    T = pd.DataFrame(rows)
    return float(T.concordance.mean()), T


def evaluate(X, y, k=K_DEFAULT, seeds=range(N_REPEATS), with_loso=True, feature_names=None):
    """Repeated-CV mean/SD (and LOSO AUC with the most frequent feature pair)."""
    a = repeated_cv(X, y, k, seeds=seeds)
    res = dict(rcv_mean=float(a.mean()), rcv_sd=float(a.std(ddof=1)) if len(a) > 1 else np.nan)
    if with_loso:
        sc, sel = loso(X, y, k, feature_names=feature_names)
        res["loso"] = float(roc_auc_score(y, sc))
        if sel:
            top = pd.Series(sel).value_counts()
            res["top_pair"], res["top_folds"] = top.index[0], int(top.iloc[0])
    return res, a


def threshold_metrics(y, p, thr=0.5):
    y = np.asarray(y); pr = (np.asarray(p) >= thr).astype(int)
    tp = ((pr == 1) & (y == 1)).sum(); tn = ((pr == 0) & (y == 0)).sum()
    fp = ((pr == 1) & (y == 0)).sum(); fn = ((pr == 0) & (y == 1)).sum()
    ba = 0.5 * (tp / (tp + fn) + tn / (tn + fp))
    den = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = (tp * tn - fp * fn) / den if den > 0 else 0.0
    return dict(AUC=roc_auc_score(y, p), BA=ba, MCC=mcc, Accuracy=(pr == y).mean())
