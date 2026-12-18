"""Controls evaluated on the same repeated partitions with fold-local selection or preprocessing."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from .config import N_FOLDS, N_REPEATS, XGB_PARAMS
from .model import shap_rank

CLIN_NUM = ["Age", "Days post Stroke", "Baseline FM", "Baseline Barthel", "Baseline CAHAI"]
CLIN_CAT = ["Gender", "Cortical Lesion", "Side"]


def clinical_pipeline(num, cat):
    ct = ColumnTransformer([
        ("n", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
        ("c", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")), cat)])
    return make_pipeline(ct, LogisticRegression(C=1, max_iter=1000))


def rcv_fn(fn, y, seeds=range(N_REPEATS)):
    """Repeated four-fold AUC, BA and accuracy of a fold function fn(train_idx, test_idx) -> probabilities."""
    res = []
    for s in seeds:
        oof = np.zeros(len(y))
        for tr, te in StratifiedKFold(N_FOLDS, shuffle=True, random_state=s).split(np.zeros(len(y)), y):
            oof[te] = fn(tr, te)
        pr = (oof >= 0.5).astype(int)
        ba = 0.5 * (((pr == 1) & (y == 1)).sum() / (y == 1).sum() + ((pr == 0) & (y == 0)).sum() / (y == 0).sum())
        res.append((roc_auc_score(y, oof), ba, (pr == y).mean()))
    return np.array(res)


def shap2_fn(X, y, extra=None):
    def f(tr, te):
        idx = shap_rank(X[tr], y[tr])[:2]
        Ztr, Zte = X[tr][:, idx], X[te][:, idx]
        if extra is not None:
            Ztr, Zte = np.c_[Ztr, extra[tr]], np.c_[Zte, extra[te]]
        return XGBClassifier(**XGB_PARAMS).fit(Ztr, y[tr]).predict_proba(Zte)[:, 1]
    return f


def clinical_fn(C, y, X_eeg=None):
    def f(tr, te):
        Ctr, Cte, num = C.iloc[tr].copy(), C.iloc[te].copy(), list(CLIN_NUM)
        if X_eeg is not None:
            idx = shap_rank(X_eeg[tr], y[tr])[:2]
            for j, i in enumerate(idx):
                Ctr[f"eeg{j}"] = X_eeg[tr][:, i]; Cte[f"eeg{j}"] = X_eeg[te][:, i]
            num += ["eeg0", "eeg1"]
        return clinical_pipeline(num, CLIN_CAT).fit(Ctr, y[tr]).predict_proba(Cte)[:, 1]
    return f


def side_fn(C, y):
    return lambda tr, te: clinical_pipeline([], ["Side"]).fit(C.iloc[tr], y[tr]).predict_proba(C.iloc[te])[:, 1]


def run_controls(D, XB, XT, base, patients, y, seeds=range(N_REPEATS)):
    """Table 1 controls. D, XB, XT: side-aligned change, session B and session T asymmetry (patients x 40)."""
    side = (base.loc[patients, "Side"] == "left").astype(int).values
    d = np.where(side == 1, 1, -1)
    Xun = D * d[:, None]           # unaligned (raw left-minus-right) change
    C = base.loc[patients, CLIN_NUM + CLIN_CAT].reset_index(drop=True)
    configs = {
        "Change, aligned (SHAP2-XGB)": shap2_fn(D, y),
        "Session B, aligned (SHAP2-XGB)": shap2_fn(XB, y),
        "Session T, aligned (SHAP2-XGB)": shap2_fn(XT, y),
        "Change, aligned + side (SHAP2-XGB)": shap2_fn(D, y, side),
        "Change, unaligned (SHAP2-XGB)": shap2_fn(Xun, y),
        "Change, unaligned + side (SHAP2-XGB)": shap2_fn(Xun, y, side),
        "Clinical only (LR)": clinical_fn(C, y),
        "Clinical + EEG change (LR)": clinical_fn(C, y, D),
        "Side only (LR)": side_fn(C, y),
    }
    rows, per = [], {}
    for name, fn in configs.items():
        r = rcv_fn(fn, y, seeds)
        per[name] = r[:, 0]
        rows.append(dict(config=name, AUC_mean=r[:, 0].mean(), AUC_sd=r[:, 0].std(ddof=1),
                         BA_mean=r[:, 1].mean(), Acc_mean=r[:, 2].mean()))
    return pd.DataFrame(rows), pd.DataFrame(per).assign(seed=list(seeds))
