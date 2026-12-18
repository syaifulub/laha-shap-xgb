"""Reading the public EDF archive, the file manifest and the clinical table."""
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ALIAS, CH16

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
MANIFEST = PACKAGE_ROOT / "data" / "file_manifest.csv"


def read_edf(path, with_annotations=False):
    """Minimal EDF/EDF+ reader.

    Returns a dict with sampling rate ``fs``, record duration ``rdur``, number of
    records ``nrec``, per-record onsets (s) from the EDF+ annotation channel
    (or a regular grid for plain EDF), signals in physical units, and, if asked,
    the EDF+ annotations as (onset, duration, text) tuples.
    """
    with open(path, "rb") as fh:
        h = fh.read(256)
        ns = int(h[252:256]); nrec = int(h[236:244]); rdur = float(h[244:252]); hbytes = int(h[184:192])
        sh = fh.read(ns * 256)
        labels = [sh[i * 16:(i + 1) * 16].decode("latin1").strip() for i in range(ns)]
        o = 16 * ns + 80 * ns + 8 * ns

        def fld(off):
            return [float(sh[off + i * 8:off + (i + 1) * 8]) for i in range(ns)]

        pmin = fld(o); o += 8 * ns
        pmax = fld(o); o += 8 * ns
        dmin = fld(o); o += 8 * ns
        dmax = fld(o); o += 8 * ns
        o += 80 * ns
        nsamp = [int(sh[o + i * 8:o + (i + 1) * 8]) for i in range(ns)]
        fh.seek(hbytes)
        raw = fh.read()
    rec = sum(nsamp)
    nrec = min(nrec, len(raw) // (rec * 2)) if nrec > 0 else len(raw) // (rec * 2)
    data = np.frombuffer(raw[:nrec * rec * 2], dtype="<i2").reshape(nrec, rec)
    st = np.cumsum([0] + nsamp)
    ann_idx = [i for i, lab in enumerate(labels) if "Annotations" in lab]
    anns = []
    if ann_idx:
        ia = ann_idx[0]
        onsets = []
        for k in range(nrec):
            tals = data[k, st[ia]:st[ia + 1]].tobytes().split(b"\x00")
            onsets.append(float(tals[0].split(b"\x14")[0].decode("latin1").replace("+", "")))
            if with_annotations:
                for t in tals:
                    parts = t.split(b"\x14")
                    if len(parts) > 2:
                        hd = parts[0].split(b"\x15")
                        on = float(hd[0].decode("latin1").replace("+", ""))
                        du = float(hd[1]) if len(hd) > 1 and hd[1] else 0.0
                        for txt in parts[1:]:
                            if txt.strip():
                                anns.append((on, du, txt.decode("latin1").strip()))
    else:
        ia = -1
        onsets = list(np.arange(nrec) * rdur)
    gain = [(pmax[i] - pmin[i]) / (dmax[i] - dmin[i]) for i in range(ns)]
    off = [pmin[i] - gain[i] * dmin[i] for i in range(ns)]
    sig = {lab: (data[:, st[i]:st[i + 1]].astype(float) * gain[i] + off[i]).reshape(-1)
           for i, lab in enumerate(labels) if i != ia}
    fs = [nsamp[i] for i in range(ns) if i != ia][0] / rdur
    return dict(fs=fs, rdur=rdur, nrec=nrec, onsets=np.array(onsets), sig=sig, anns=anns)


def segments(E):
    """Continuous segments (first and last+1 record) separated by EDF+D time-stamp gaps."""
    on, rd = E["onsets"], E["rdur"]
    br = [0] + list(np.where(np.abs(np.diff(on) - rd) > 1e-6)[0] + 1) + [E["nrec"]]
    return list(zip(br[:-1], br[1:]))


def channel_names(E):
    """File labels of the 16 analysis channels (legacy T3/T4/T5/T6 accepted) and an upper-case label map."""
    lab = {c.upper(): c for c in E["sig"]}
    chs = [[lab[a.upper()] for a in ALIAS.get(c, [c]) if a.upper() in lab][0] for c in CH16]
    return chs, lab


def load_manifest(path=MANIFEST):
    """The 148 EDF files of the archive with patient and session code (B, T, S or A)."""
    return pd.read_csv(path)


def load_clinical(path):
    """Clinical table; returns the baseline rows (one per patient) indexed by Patient."""
    clin = pd.read_csv(path)
    base = clin[clin.Session == "B"].set_index("Patient")
    return clin, base


def cohort(epochs, base, s0="B", s1="T"):
    """Patients with an assigned group and accepted epochs in both sessions, ascending."""
    have = epochs[epochs.accepted].groupby("Patient").Session.agg(set)
    pts = [p for p in sorted(have.index) if {s0, s1} <= have[p]
           and p in base.index and base.loc[p, "Group"] in ("tDCS", "Sham")]
    return np.array(pts)


def labels(base, patients):
    """1 = active tDCS, 0 = sham."""
    return (base.loc[patients, "Group"] == "tDCS").astype(int).values
