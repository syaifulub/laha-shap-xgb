"""Smoke tests on synthetic data (no download needed): python -m pytest tests"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from laha.config import CH16, FEATURES, POWER_COLS  # noqa: E402
from laha.features import asymmetry_change  # noqa: E402
from laha.fragility import curve_inference, fragility_index, permuted_labels  # noqa: E402
from laha.model import evaluate, shap_rank  # noqa: E402
from laha.reliability import epochs_needed, spearman_brown  # noqa: E402


def synthetic(n_pat=12, n_ep=20, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(1, n_pat + 1):
        for s in ("B", "T"):
            for e in range(n_ep):
                r = {c: rng.lognormal(0, 0.3) for c in POWER_COLS}
                if s == "T" and p % 2 == 0:
                    r["T7_alpha_power"] *= 1.5
                rows.append(dict(Patient=p, Session=s, accepted=True, **r))
    T = pd.DataFrame(rows)
    base = pd.DataFrame({"Side": ["left"] * n_pat,
                         "Group": ["tDCS" if p % 2 == 0 else "Sham" for p in range(1, n_pat + 1)]},
                        index=pd.Index(range(1, n_pat + 1), name="Patient"))
    return T, base


def test_feature_layout():
    assert len(FEATURES) == 40 and len(CH16) == 16 and len(POWER_COLS) == 80
    assert FEATURES[30] == "T7_T8_delta_power_delta_AI" and FEATURES[32] == "T7_T8_alpha_power_delta_AI"


def test_asymmetry_change_and_model():
    T, base = synthetic()
    pts = np.arange(1, 13)
    D = asymmetry_change(T, base, pts)
    assert D.shape == (12, 40) and np.isfinite(D.values).all()
    y = (base.loc[pts, "Group"] == "tDCS").astype(int).values
    assert FEATURES[shap_rank(D.values, y)[0]].startswith("T7_T8_alpha")
    res, a = evaluate(D.values, y, seeds=range(3), with_loso=False)
    assert 0 <= res["rcv_mean"] <= 1 and len(a) == 3


def test_fragility_tools():
    rng = np.random.default_rng(1)
    null = rng.uniform(0.3, 0.7, size=(50, 100))
    obs = rng.uniform(0.5, 0.9, size=100)
    inf = curve_inference(obs, null)
    assert set(["median", "mean", "SR70", "rank_mean_z"]) <= set(inf.index)
    assert 0 < inf.loc["SR70", "p"] <= 1
    assert abs(fragility_index(0.8, [0.74, 0.74]) - 0.2) < 1e-12
    y = np.r_[np.ones(11), np.zeros(13)].astype(int)
    assert sorted(permuted_labels(0, y)) == sorted(y) and sorted(permuted_labels(250, y)) == sorted(y)


def test_spearman_brown_roundtrip():
    n = epochs_needed(0.55, 26.25, 0.8)
    assert abs(spearman_brown(0.55, 26.25, n) - 0.8) < 1e-9
