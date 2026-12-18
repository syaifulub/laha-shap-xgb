"""Constants shared by every analysis (montage, bands, model settings, validation schemes)."""

# 16 non-midline channels of the 10-20 montage; legacy names are mapped on reading.
CH16 = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4",
        "O1", "O2", "F7", "F8", "T7", "T8", "P7", "P8"]
ALIAS = {"T7": ["T7", "T3"], "T8": ["T8", "T4"], "P7": ["P7", "T5"], "P8": ["P8", "T6"]}

# Frequency bands (half-open intervals [lo, hi) in Hz).
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}
ALT_BANDS = {"delta": (1, 3.5), "theta": (3.5, 7.5), "alpha": (7.5, 12.5), "beta": (12.5, 30), "gamma": (30, 45)}

# Homologous left-right pairs.
PAIRS = [("FP1", "FP2"), ("F3", "F4"), ("C3", "C4"), ("P3", "P4"),
         ("O1", "O2"), ("F7", "F8"), ("T7", "T8"), ("P7", "P8")]

EPOCH_S = 4.0            # epoch length (s)
PTP_REJECT_UV = 200.0    # peak-to-peak rejection threshold (uV), any channel
BANDPASS = (1.0, 45.0)   # zero-phase 4th-order Butterworth
EPS = 1e-12              # asymmetry denominator guard

POWER_COLS = [f"{c.upper()}_{b}_power" for c in CH16 for b in BANDS]
RMS_COLS = [f"{c.upper()}_rms" for c in CH16]
# 40 descriptors: 8 pairs x 5 bands, in this order (index 30 = T7-T8 delta, 32 = T7-T8 alpha).
FEATURES = [f"{l}_{r}_{b}_power_delta_AI" for l, r in PAIRS for b in BANDS]
SELECTED = ["T7_T8_alpha_power_delta_AI", "T7_T8_delta_power_delta_AI"]

# SHAP2-XGBoost: both the ranking model and the final model use these settings.
XGB_PARAMS = dict(n_estimators=30, max_depth=2, learning_rate=0.1, random_state=42,
                  n_jobs=1, eval_metric="logloss")
K_DEFAULT = 2

# Validation.
N_REPEATS = 25           # repeated stratified four-fold partitions, seeds 0..24
N_FOLDS = 4

# Specification curve.
KS = [1, 2, 3, 5, 10]
CLFS = ["XGB", "LR"]
VARIANTS = ["V0 original", "V1 notch", "V3 reject 150", "V4 reject 100", "V5 muscle 10%",
            "V6 slow 10%", "V7 alt bands", "V8 mean", "V9 ICA cardiac", "V10 OC segments"]
