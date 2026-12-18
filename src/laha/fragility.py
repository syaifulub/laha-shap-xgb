"""Quantified fragility: preprocessing variants, specification curve with permuted-label nulls,
perturbation fragility index, amplitude trimming, patient deletion and nested selection.
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .config import BANDS, CLFS, FEATURES, KS, N_FOLDS, N_REPEATS, RMS_COLS, VARIANTS
from .features import asymmetry_change
from .model import evaluate, loso, make_clf, shap_rank

# ---------------------------------------------------------------- variants

def variant_matrices(tables, base, patients):
    """The ten preprocessing variants of the specification curve as patients x 40 arrays.

    ``tables``: dict of epoch tables from preprocessing.extract_epochs with keys
    original, notch, altbands, ica, oc.
    """
    T0 = tables["original"]
    D = lambda T, agg="median": asymmetry_change(T, base, patients, agg=agg)[FEATURES].values
    out = {"V0 original": D(T0), "V1 notch": D(tables["notch"])}
    for thr, name in [(150, "V3 reject 150"), (100, "V4 reject 100")]:
        T = T0.copy(); T["accepted"] = T.ptp <= thr; out[name] = D(T)
    for name, mask in epoch_rule_masks(T0).items():
        T = T0.copy(); T["accepted"] = mask; out[name] = D(T)
    out["V7 alt bands"] = D(tables["altbands"])
    out["V8 mean"] = D(T0, agg="mean")
    out["V9 ICA cardiac"] = D(tables["ica"])
    out["V10 OC segments"] = D(tables["oc"])
    return {k: out[k] for k in VARIANTS}


def epoch_rule_masks(T0):
    """Additional rejection of the 10% most muscle-like or slow-wave temporal epochs (V5, V6)."""
    acc = T0.accepted
    rel = lambda ch: T0[f"{ch}_gamma_power"] / T0[[f"{ch}_{b}_power" for b in BANDS]].sum(axis=1)
    emg = np.maximum(rel("T7"), rel("T8"))
    slow = np.maximum(T0["T7_delta_power"], T0["T8_delta_power"])
    return {"V5 muscle 10%": acc & (emg <= emg[acc].quantile(0.9)),
            "V6 slow 10%": acc & (slow <= slow[acc].quantile(0.9))}


def random_removal_null(T0, base, patients, y, kept_masks, draws=20, seed=7):
    """Random removal of the same fraction of epochs as each rule in ``kept_masks`` (repeated-CV means)."""
    rng = np.random.default_rng(seed)
    acc = T0.accepted
    inbt = acc & T0.Session.isin(["B", "T"]) & T0.Patient.isin(patients)
    out = {}
    for name, m in kept_masks.items():
        frac = 1 - (m & inbt).sum() / inbt.sum()
        vals = []
        for _ in range(draws):
            drop = rng.random(len(T0)) < frac
            T = T0.copy(); T["accepted"] = acc & ~drop
            vals.append(evaluate(asymmetry_change(T, base, patients).values, y, with_loso=False)[0]["rcv_mean"])
        out[name] = vals
    return pd.DataFrame(out)

# ---------------------------------------------------------------- specification curve

def spec_curve(Xs, y, seeds=range(N_REPEATS)):
    """Mean repeated-CV AUC of every (variant, k, classifier) specification."""
    rows = []
    for v, X in Xs.items():
        accs = {(k, c): [] for k in KS for c in CLFS}
        for s in seeds:
            oof = {(k, c): np.zeros(len(y)) for k in KS for c in CLFS}
            for tr, te in StratifiedKFold(N_FOLDS, shuffle=True, random_state=s).split(X, y):
                rank = shap_rank(X[tr], y[tr])
                for k in KS:
                    idx = rank[:k]
                    for c in CLFS:
                        oof[(k, c)][te] = make_clf(c).fit(X[tr][:, idx], y[tr]).predict_proba(X[te][:, idx])[:, 1]
            for key in accs:
                accs[key].append(roc_auc_score(y, oof[key]))
        rows += [dict(variant=v, k=k, clf=c, auc=float(np.mean(a))) for (k, c), a in accs.items()]
    return pd.DataFrame(rows)


def permuted_labels(i, y):
    """Label permutation number i, matching the 500 null curves of the paper.

    Curves 0-9 come from one generator seeded 123 (successive permutations),
    curves 10-99 from generators seeded 1000 + (i - 10), and curves 100 onward
    from generators seeded 2000 + (i - 100).
    """
    if i < 10:
        rng = np.random.default_rng(123)
        for _ in range(i):
            rng.permutation(y)
        return rng.permutation(y)
    if i < 100:
        return np.random.default_rng(1000 + i - 10).permutation(y)
    return np.random.default_rng(2000 + i - 100).permutation(y)


def null_curves(Xs, y, start, stop, out_csv, seeds=range(5), checkpoint=10, verbose=True, skip=()):
    """Sorted permuted-label specification curves i in [start, stop), appended to ``out_csv`` (resumable).
    Permutations in ``skip`` (already computed elsewhere) are not recomputed."""
    done = pd.read_csv(out_csv) if os.path.exists(out_csv) else pd.DataFrame()
    have = (set(done["perm"]) if len(done) else set()) | set(skip)
    rows = done.to_dict("records") if len(done) else []
    for i in range(start, stop):
        if i in have:
            continue
        curve = np.sort(spec_curve(Xs, permuted_labels(i, y), seeds).auc.values)
        rows.append(dict(perm=i, **{f"r{j}": v for j, v in enumerate(curve)}))
        if len(rows) % checkpoint == 0:
            pd.DataFrame(rows).to_csv(out_csv, index=False)
            if verbose:
                print(f"  null curve {i} done ({len(rows)} stored)", flush=True)
    if rows:
        pd.DataFrame(rows).sort_values("perm").to_csv(out_csv, index=False)
    return pd.DataFrame(rows)


def curve_inference(observed, null):
    """Global tests of a specification curve against permuted-label curves.

    observed: 1-D AUCs; null: (n_null x n_spec) array. Returns observed value, null mean,
    null 95th percentile, count of null curves at least as extreme and p = (1 + count)/(1 + n)
    for the median, mean, SR70, SR60 and a rank-based statistic (mean over ranks of the
    observed sorted curve standardized by the null mean and SD at that rank).
    """
    obs = np.sort(np.asarray(observed)); nl = np.sort(np.asarray(null), axis=1); N = len(nl)
    stat = lambda c: dict(median=np.median(c), mean=np.mean(c), SR70=np.mean(c >= 0.7), SR60=np.mean(c >= 0.6))
    so = stat(obs); sn = pd.DataFrame([stat(c) for c in nl])
    res = {k: dict(observed=so[k], null_mean=sn[k].mean(), null_q95=sn[k].quantile(.95),
                   n_ge=int((sn[k] >= so[k]).sum()), p=(1 + (sn[k] >= so[k]).sum()) / (1 + N)) for k in so}
    mu, sd = nl.mean(0), nl.std(0, ddof=1)
    t_obs = ((obs - mu) / sd).mean(); t_null = ((nl - mu) / sd).mean(1)
    res["rank_mean_z"] = dict(observed=t_obs, null_mean=t_null.mean(), null_q95=np.quantile(t_null, .95),
                              n_ge=int((t_null >= t_obs).sum()), p=(1 + (t_null >= t_obs).sum()) / (1 + N))
    out = pd.DataFrame(res).T
    out["n_null"] = N
    return out

# ---------------------------------------------------------------- perturbation fragility index

def perturbation_curve(T0, base, patients, y, ps=(0.02, 0.05, 0.10, 0.20), draws=20, seed=77, seeds=range(N_REPEATS)):
    """Repeated-CV AUC after random removal of a fraction p of accepted epochs (all sessions)."""
    rng = np.random.default_rng(seed)
    acc = T0.accepted.values
    rows = []
    for p in ps:
        for b in range(draws):
            drop = rng.random(len(T0)) < p
            T = T0.copy(); T["accepted"] = acc & ~drop
            a = evaluate(asymmetry_change(T, base, patients).values, y, seeds=seeds, with_loso=False)[0]["rcv_mean"]
            rows.append(dict(p=p, draw=b, rcv_auc=a))
    return pd.DataFrame(rows)


def fragility_index(reference_auc, perturbed_aucs):
    """FI_p = (AUC0 - median perturbed AUC) / (AUC0 - 0.5): share of above-chance AUC lost."""
    return (reference_auc - np.median(perturbed_aucs)) / (reference_auc - 0.5)

# ---------------------------------------------------------------- amplitude trimming and patient deletion

def rms_trimming(T0, base, patients, y, fracs=(0, 0.05, 0.10, 0.20)):
    """LOSO AUC after removing, within each patient-session, the epochs with the highest RMS."""
    acc = T0[T0.accepted & T0.Session.isin(["B", "T"]) & T0.Patient.isin(patients)].copy()
    rows = []
    for proxy, cols in [("all", RMS_COLS), ("temporal", ["T7_rms", "T8_rms"])]:
        acc["_score"] = acc[cols].max(axis=1)
        acc["_rank"] = acc.groupby(["Patient", "Session"])["_score"].rank(method="first", pct=True)
        for frac in fracs:
            T = acc[acc._rank <= 1 - frac]
            X = asymmetry_change(T, base, patients).values
            sc, _ = loso(X, y)
            rows.append(dict(proxy=proxy, trim=frac, epochs=len(T), AUC=roc_auc_score(y, sc)))
    return pd.DataFrame(rows)


def patient_deletion(X, y, patients):
    """LOSO AUC with each patient deleted in turn and the full pipeline rerun on the rest."""
    rows = []
    for i in range(len(y)):
        keep = np.delete(np.arange(len(y)), i)
        sc, _ = loso(X[keep], y[keep])
        rows.append(dict(omitted_patient=patients[i], AUC=roc_auc_score(y[keep], sc)))
    return pd.DataFrame(rows)

# ---------------------------------------------------------------- nested selection of all analytical choices

def _inner_select(Xs, y, tr, seed, variants):
    skf = StratifiedKFold(3, shuffle=True, random_state=1000 + seed)
    ytr = y[tr]; best = (-1, None)
    for v in variants:
        X = Xs[v][tr]
        oof = {(k, c): np.zeros(len(tr)) for k in KS for c in CLFS}
        for itr, ite in skf.split(X, ytr):
            rank = shap_rank(X[itr], ytr[itr])
            for k in KS:
                idx = rank[:k]
                for c in CLFS:
                    oof[(k, c)][ite] = make_clf(c).fit(X[itr][:, idx], ytr[itr]).predict_proba(X[ite][:, idx])[:, 1]
        for k in KS:
            for c in CLFS:
                auc = roc_auc_score(ytr, oof[(k, c)])
                if auc > best[0] + 1e-12:
                    best = (auc, (v, k, c))
    return best


def nested_seed(seed, Xs, y, variants):
    """One outer repetition: three-fold inner selection of variant, k and classifier in each outer fold."""
    oof = np.zeros(len(y)); chosen = []
    for tr, te in StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed).split(Xs[variants[0]], y):
        inner_auc, (v, k, c) = _inner_select(Xs, y, tr, seed, variants)
        X = Xs[v]; idx = shap_rank(X[tr], y[tr])[:k]
        oof[te] = make_clf(c).fit(X[tr][:, idx], y[tr]).predict_proba(X[te][:, idx])[:, 1]
        chosen.append(dict(seed=seed, variant=v, k=k, clf=c, inner_auc=inner_auc,
                           features="+".join(sorted(FEATURES[i].replace("_power_delta_AI", "") for i in idx))))
    return roc_auc_score(y, oof), chosen

# ---------------------------------------------------------------- negative controls

def pseudo_change(T0, base, patients, session="B", split="temporal", rng=None):
    """Within-session pseudo-change: asymmetry of the second minus the first half of one session's
    accepted epochs (no intervention between halves), side-aligned like the real change.

    split = "temporal" (recording order) or "random" (needs ``rng``).
    """
    from .features import session_asymmetry
    E = T0[T0.accepted & (T0.Session == session) & T0.Patient.isin(patients)]
    E = E.sort_values(["Patient", "source_file", "segment_start_record", "epoch_index"]).copy()
    if split == "temporal":
        E["half"] = E.groupby("Patient").cumcount() >= E.groupby("Patient").Patient.transform("size") // 2
    else:
        E["half"] = E.groupby("Patient").Patient.transform(lambda g: rng.permutation(len(g)) >= len(g) // 2)
    E["Session"] = np.where(E.half, "H2", "H1")
    from .features import session_powers
    S = session_powers(E)
    return session_asymmetry(S, base, patients, "H2") - session_asymmetry(S, base, patients, "H1")
