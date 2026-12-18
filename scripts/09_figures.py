"""Step 9. Figures 1-3 from the CSV outputs of steps 2-7 (results/figures/).

A figure is skipped, with a message, when its inputs have not been produced yet.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _common import parser, setup  # noqa: E402

from laha.config import SELECTED  # noqa: E402
from laha.reliability import spearman_brown  # noqa: E402

args = parser(__doc__).parse_args(); setup(args)
R = lambda f: os.path.join(args.out, f)
FIG = R("figures"); os.makedirs(FIG, exist_ok=True)
FOC = "#1F4E9A"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight"})


def have(*files):
    miss = [f for f in files if not os.path.exists(R(f))]
    if miss:
        print("skipped: missing", ", ".join(miss))
    return not miss


def letter(ax, s):
    ax.text(-0.18, 1.06, s, transform=ax.transAxes, fontweight="bold", fontsize=9, va="bottom")


# ---------------------------------------------------------------- Figure 1
if have("loso_predictions.csv", "repeated_cv_by_seed.csv", "controls_by_seed.csv"):
    pp = pd.read_csv(R("loso_predictions.csv")); rc = pd.read_csv(R("repeated_cv_by_seed.csv"))
    fl = pd.read_csv(R("controls_by_seed.csv"))
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.08, 3.6), gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.9))
    fig.subplots_adjust(bottom=0.33, left=0.1, right=0.98, top=0.92)
    a.plot([0, 1], [0, 1], color="#D0D0D0", lw=0.8)
    styles = {"EEG change": (FOC, 2.0, "-", "B-to-T change"), "Session T EEG": ("#7F7F7F", 1.1, "-", "Session T"),
              "Baseline EEG": ("#A6A6A6", 1.1, "--", "Session B"), "Clinical": ("#C9A66B", 1.1, "-", "Clinical"),
              "Side": ("#B07AA1", 1.1, ":", "Side only")}
    for k, (c, lw, ls, lab) in styles.items():
        fpr, tpr, _ = roc_curve(pp.actual, pp[k])
        a.plot(fpr, tpr, color=c, lw=lw, ls=ls, label=f"{lab} ({roc_auc_score(pp.actual, pp[k]):.2f})")
    a.set(xlabel="False-positive rate", ylabel="True-positive rate", xticks=[0, .5, 1], yticks=[0, .5, 1])
    a.set_title("LOSO: change wins", loc="left")
    fig.legend(*a.get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0),
               title="ROC (LOSO AUC)", frameon=False, columnspacing=1.0)
    rows = [("Change", rc.AUC.values, FOC),
            ("Session T", fl["Session T, aligned (SHAP2-XGB)"].values, "#7F7F7F"),
            ("Session B", fl["Session B, aligned (SHAP2-XGB)"].values, "#A6A6A6"),
            ("Unaligned change", fl["Change, unaligned (SHAP2-XGB)"].values, "#6B8FC7"),
            ("Clinical", fl["Clinical only (LR)"].values, "#C9A66B"),
            ("Side only", fl["Side only (LR)"].values, "#B07AA1")]
    rng = np.random.default_rng(0)
    for i, (n, v, c) in enumerate(rows):
        b.scatter(v, i + rng.uniform(-.13, .13, len(v)), s=6, color=c, alpha=.6, lw=0)
        b.plot([np.median(v)] * 2, [i - .3, i + .3], color="k", lw=1.4)
    b.axvline(.5, color="#D0D0D0", lw=.8)
    b.set_yticks(range(len(rows))); b.set_yticklabels([r[0] for r in rows]); b.set_ylim(len(rows) - .5, -.5)
    b.set(xlabel="Repeated-CV AUC (25 splits)", xlim=(0, 1), xticks=[0, .5, 1])
    b.set_title("Only the aligned change works", loc="left")
    letter(a, "a"); letter(b, "b")
    fig.savefig(os.path.join(FIG, "Fig1_internal_discrimination.png")); plt.close(fig)
    print("wrote figures/Fig1_internal_discrimination.png")

# ---------------------------------------------------------------- Figure 2
if have("rms_trimming.csv", "patient_deletion.csv", "specification_curve.csv",
        "specification_curve_null.csv", "perturbation_curve.csv", "perturbation_summary.csv"):
    rms = pd.read_csv(R("rms_trimming.csv")); dele = pd.read_csv(R("patient_deletion.csv")).sort_values("AUC")
    sc = pd.read_csv(R("specification_curve.csv")).sort_values("auc").reset_index(drop=True)
    nl = np.sort(pd.read_csv(R("specification_curve_null.csv")).drop(columns="perm").values, axis=1)
    pc = pd.read_csv(R("perturbation_curve.csv")); ref = pd.read_csv(R("perturbation_summary.csv")).reference_auc.iloc[0]
    full_loso = rms[(rms.proxy == "all") & (rms.trim == 0)].AUC.iloc[0]
    fam = {"V0 original": 0, "V1 notch": 0, "V3 reject 150": 0, "V4 reject 100": 0, "V5 muscle 10%": 1,
           "V6 slow 10%": 1, "V10 OC segments": 1, "V7 alt bands": 2, "V8 mean": 2, "V9 ICA cardiac": 2}
    fname = ["Original, notch, stricter rejection", "Epoch-discarding rules, OC", "Bands, mean, ICA"]
    fcol = [FOC, "#C9A66B", "#B07AA1"]
    fig = plt.figure(figsize=(5.08, 5.0)); gs = fig.add_gridspec(2, 2, hspace=.62, wspace=.45)
    fig.subplots_adjust(left=.11, right=.98, top=.94, bottom=.25)
    a, b, c, d = [fig.add_subplot(gs[i, j]) for i in (0, 1) for j in (0, 1)]
    for pr, col, lb in [("all", "#8C8C8C", "All channels"), ("temporal", FOC, "T7/T8 only")]:
        q = rms[rms.proxy == pr]; a.plot(q.trim * 100, q.AUC, marker="o", ms=3.5, color=col, lw=1.3, label=lb)
    a.axhline(.5, color="#D0D0D0", lw=.8); a.set(xlabel="High-RMS epochs removed (%)", ylabel="LOSO AUC",
                                                 ylim=(0, 1.03), xticks=[0, 5, 10, 20])
    a.legend(loc="lower left", frameon=False); a.set_title("Trimming T7/T8 lowers AUC", loc="left")
    b.scatter(np.arange(len(dele)), dele.AUC, s=9, color=FOC); b.axhline(full_loso, color="k", ls="--", lw=.8)
    b.set(xticks=[], ylim=(0, 1.03), ylabel="LOSO AUC", xlabel="Deleted patient (sorted)")
    b.set_title(f"One deletion: {dele.AUC.min():.2f}-{dele.AUC.max():.2f}", loc="left")
    x = np.arange(1, len(sc) + 1); lo, hi = np.percentile(nl, [2.5, 97.5], axis=0)
    c.fill_between(x, lo, hi, color="#E3E3E3", lw=0)
    for i in range(3):
        s = sc[sc.variant.map(fam) == i]; c.scatter(s.index + 1, s.auc, s=6, color=fcol[i], lw=0, zorder=3)
    c.axhline(.7, color="k", lw=.8, ls=":")
    c.set(xlabel="Specification (sorted)", ylabel="Repeated-CV AUC", xlim=(0, len(sc) + 1), ylim=(.15, 1), xticks=[1, 50, 100])
    c.set_title(f"{int((sc.auc >= .7).sum())} of {len(sc)} reach 0.70", loc="left")
    h = [Line2D([], [], marker="o", ls="", color=fcol[i], ms=4, label=fname[i]) for i in range(3)] + \
        [plt.Rectangle((0, 0), 1, 1, color="#E3E3E3", label=f"Permuted labels ({len(nl)} curves), central 95%")]
    fig.legend(handles=h, loc="lower center", ncol=2, bbox_to_anchor=(.5, 0), frameon=False,
               title="Panel c: preprocessing family", title_fontsize=7)
    for i, q in enumerate(sorted(pc.p.unique())):
        v = pc[pc.p == q].rcv_auc.values
        d.scatter(i + np.random.default_rng(i).uniform(-.15, .15, len(v)), v, s=6, color=FOC, alpha=.6, lw=0)
        d.plot([i - .28, i + .28], [np.median(v)] * 2, color="k", lw=1.4)
    d.axhline(ref, color="k", ls="--", lw=.8); d.axhline(.5, color="#D0D0D0", lw=.8)
    d.set(xticks=range(pc.p.nunique()), xticklabels=[f"{int(q * 100)}" for q in sorted(pc.p.unique())],
          xlabel="Epochs removed at random (%)", ylabel="Repeated-CV AUC", ylim=(.3, 1))
    d.set_title("Random epoch removal", loc="left")
    for ax, s in zip([a, b, c, d], "abcd"):
        letter(ax, s)
    fig.savefig(os.path.join(FIG, "Fig2_fragility.png")); plt.close(fig)
    print("wrote figures/Fig2_fragility.png")

# ---------------------------------------------------------------- Figure 3
if have("epoch_reliability.csv", "simulation_gaussian_runs.csv", "simulation_gaussian_key_results.csv"):
    rel = pd.read_csv(R("epoch_reliability.csv")).set_index("feature")
    sim = pd.read_csv(R("simulation_gaussian_runs.csv"))
    fi_obs = pd.read_csv(R("simulation_gaussian_key_results.csv")).value.iloc[0]
    n_med = pd.read_csv(R("epochs_per_session.csv")).epochs.median() if os.path.exists(R("epochs_per_session.csv")) else 52.5
    m = np.linspace(4, 240, 300); mins = m * 4 / 60
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(5.08, 2.4), gridspec_kw=dict(wspace=.6))
    fig.subplots_adjust(bottom=0.3)
    for lab, rh, col in [("Selected T7-T8 pair", rel.loc[SELECTED, "split_half_r"].mean(), FOC),
                         ("Median of 40", rel.split_half_r.median(), "#8C8C8C")]:
        a.plot(mins, spearman_brown(rh, n_med / 2, m), color=col, lw=1.5, label=lab)
    a.axvline(n_med * 4 / 60, color="k", lw=.8, ls=":"); a.axhline(.8, color="#D0D0D0", lw=.8)
    a.set(xlabel="Clean min per session", ylabel="Projected reliability", xlim=(0, 16), ylim=(.3, 1))
    a.set_title("Reliability vs length", loc="left")
    fig.legend(*a.get_legend_handles_labels(), loc="lower left", ncol=2, bbox_to_anchor=(0.02, 0.0), frameon=False)
    ds = sorted(sim.d.unique()); cmap = plt.get_cmap("viridis")
    for i, dd in enumerate(ds):
        s = sim[sim.d == dd]
        b.scatter(s.internal_best_loso, s.true_auc_k2, s=4, alpha=.5, color=cmap(.1 + .8 * i / max(len(ds) - 1, 1)), lw=0)
    b.plot([0, 1], [0, 1], color="#D0D0D0", lw=.8)
    b.set(xlabel="Internal AUC (best k)", ylabel="True AUC", xlim=(0, 1), ylim=(0, 1)); b.set_title("Optimism", loc="left")
    pos = sim[sim.rcv_k2 >= .75]
    for i, dd in enumerate(ds):
        s = pos[pos.d == dd]
        c.scatter(s.true_auc_k2, s.FI10.clip(-.3, 1), s=4, alpha=.6, color=cmap(.1 + .8 * i / max(len(ds) - 1, 1)), lw=0)
    c.axhline(fi_obs, color="k", ls=":", lw=.8)
    c.set(xlabel="True AUC", ylabel="Fragility index (10%)", ylim=(-.35, 1.05)); c.set_title("Fragile = weak", loc="left")
    for ax, s in zip([a, b, c], "abc"):
        letter(ax, s)
    fig.savefig(os.path.join(FIG, "Fig3_reliability_simulation.png")); plt.close(fig)
    print("wrote figures/Fig3_reliability_simulation.png")
