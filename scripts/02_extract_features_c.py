"""Extract the 13 shared features from the sustained /a/ files of site C with Praat (parselmouth).

No model is fitted and no feature is compared between PD and controls here.

Settings (fixed before any performance on C is computed)
  sampling rate  every file at 16 kHz (the 44.1 kHz files are downsampled)
  segment        longest voiced run (gaps <= 0.1 s bridged), 0.25 s removed at each end
  pitch          raw cross-correlation, 75-600 Hz (Praat standard values)
  perturbation   period 0.0001-0.02 s, max period factor 1.3, max amplitude factor 1.6
  NHR, HNR       mean values from the Praat voice report

Variants written for sensitivity analysis
  main    as above
  mid3s   central 3 s of the main segment (whole segment if shorter)
  native  main segment at the original sampling rate

Run after 01_build_tables.py:  python scripts/02_extract_features_c.py
Outputs  data/interim/C_italian_pvs_{main,mid3s,native}.csv, results/extraction_check.md
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import parselmouth
from parselmouth.praat import call

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
REPORT = ROOT / "results" / "extraction_check.md"

TARGET_SR = 16000
F0_MIN, F0_MAX = 75, 600
MAX_GAP, EDGE_TRIM, MID_LEN = 0.1, 0.25, 3.0
PERIOD = (0.0001, 0.02, 1.3)
AMP_FACTOR = 1.6

JITTER = {"jitter_local": "local", "jitter_abs": "local, absolute", "jitter_rap": "rap",
          "jitter_ppq5": "ppq5", "jitter_ddp": "ddp"}
SHIMMER = {"shimmer_local": "local", "shimmer_db": "local_dB", "shimmer_apq3": "apq3",
           "shimmer_apq5": "apq5", "shimmer_apq11": "apq11", "shimmer_dda": "dda"}
FEAT = [*JITTER, *SHIMMER, "nhr", "hnr"]


def to_pitch(snd):
    return call(snd, "To Pitch (cc)", 0.0, F0_MIN, 15, "no", 0.03, 0.45, 0.01, 0.35, 0.14, F0_MAX)


def longest_voiced_run(snd) -> tuple[float, float]:
    pitch = to_pitch(snd)
    t = pitch.xs()[pitch.selected_array["frequency"] > 0]
    if len(t) < 2:
        raise ValueError("no voiced frames")
    cuts = np.where(np.diff(t) > MAX_GAP)[0]
    starts, ends = t[np.r_[0, cuts + 1]], t[np.r_[cuts, len(t) - 1]]
    i = int(np.argmax(ends - starts))
    return float(starts[i]), float(ends[i])


def features(seg) -> dict:
    pitch = to_pitch(seg)
    pulses = call(seg, "To PointProcess (periodic, cc)", F0_MIN, F0_MAX)
    out = {k: call(pulses, f"Get jitter ({v})", 0, 0, *PERIOD) for k, v in JITTER.items()}
    out |= {k: call([seg, pulses], f"Get shimmer ({v})", 0, 0, *PERIOD, AMP_FACTOR)
            for k, v in SHIMMER.items()}
    rep = call([seg, pitch, pulses], "Voice report", 0, 0, F0_MIN, F0_MAX,
               PERIOD[2], AMP_FACTOR, 0.03, 0.45)

    def grab(label: str) -> float:
        m = re.search(re.escape(label) + r":\s*(-?[\d.]+(?:E-?\d+)?)", rep)
        return float(m.group(1)) if m else np.nan

    out["nhr"] = grab("Mean noise-to-harmonics ratio")
    out["hnr"] = grab("Mean harmonics-to-noise ratio")
    f0 = pitch.selected_array["frequency"]
    out["qc_f0_median"] = float(np.median(f0[f0 > 0]))
    out["qc_voiced_frac"] = float((f0 > 0).mean())
    out["qc_n_pulses"] = int(call(pulses, "Get number of points"))
    out["qc_seg_s"] = seg.duration
    return out


def segment(snd, variant: str):
    t0, t1 = longest_voiced_run(snd)
    t0, t1 = t0 + EDGE_TRIM, t1 - EDGE_TRIM
    if variant == "mid3s" and t1 - t0 > MID_LEN:
        mid = (t0 + t1) / 2
        t0, t1 = mid - MID_LEN / 2, mid + MID_LEN / 2
    return snd.extract_part(from_time=t0, to_time=t1, preserve_times=False)


def extract(index: pd.DataFrame, variant: str) -> pd.DataFrame:
    rows = []
    for r in index.itertuples():
        snd = parselmouth.Sound(str(ROOT / r.path))
        sr = snd.sampling_frequency
        if variant != "native" and sr != TARGET_SR:
            snd = snd.resample(TARGET_SR, 50)
        rows.append({"site": "C", "subject": r.subject, "session": r.session, "recording": r.take,
                     "label": r.label, "sex_raw": r.sex, "qc_original_sr": int(sr),
                     **features(segment(snd, variant))})
    return pd.DataFrame(rows)


def main() -> None:
    index = pd.read_csv(INTERIM / "C_italian_pvs_index.csv")
    index = index[~index.group.str.contains("Young")].reset_index(drop=True)
    tables = {v: extract(index, v) for v in ("main", "mid3s", "native")}
    for v, df in tables.items():
        df.to_csv(INTERIM / f"C_italian_pvs_{v}.csv", index=False)

    m = tables["main"]
    a = pd.read_csv(INTERIM / "A_istanbul2019.csv")
    b = pd.read_csv(INTERIM / "B_oxford.csv")
    med = pd.DataFrame({"A": a[FEAT].median(), "B": b[FEAT].median(), "C main": m[FEAT].median(),
                        "C mid3s": tables["mid3s"][FEAT].median()})
    ratio = pd.DataFrame(
        {n: [np.median(d.jitter_rap / d.jitter_local), np.median(d.jitter_ppq5 / d.jitter_local),
             np.median(d.jitter_ddp / d.jitter_rap)] for n, d in (("A", a), ("B", b), ("C", m))},
        index=["rap / local jitter", "ppq5 / local jitter", "ddp / rap"])

    # Downsampling effect, on the files whose original rate is not 16 kHz
    hi = m.qc_original_sr != TARGET_SR
    effect = pd.DataFrame({"median native / 16 kHz": (tables["native"].loc[hi, FEAT] / m.loc[hi, FEAT]).median()})

    persons = index.drop_duplicates("subject")
    sr_by_label = pd.crosstab(m.qc_original_sr, m.label.map({0: "HC", 1: "PD"}))
    qc = m[["qc_seg_s", "qc_f0_median", "qc_voiced_frac", "qc_n_pulses"]].describe().loc[["min", "50%", "max"]]
    n_nan = int(m[FEAT].isna().any(axis=1).sum())
    n_nonpos = int((m[[f for f in FEAT if f not in ("shimmer_db", "hnr")]] <= 0).any(axis=1).sum())

    lines = [
        "# C feature extraction check", "",
        "Generated by `scripts/02_extract_features_c.py`. No model was run and no feature was "
        "compared between PD and controls.", "",
        f"- Recordings: {len(m)}, persons: {len(persons)}",
        f"- Recordings with a missing feature: {n_nan}; with a non-positive value in a log-transformed "
        f"feature: {n_nonpos}", "",
        "## Original sampling rate by group (recordings)", "",
        sr_by_label.to_markdown(), "",
        "## Segment quality", "", qc.round(3).to_markdown(), "",
        "## Feature medians (all recordings pooled)", "", med.round(6).to_markdown(), "",
        "## Ratios within the jitter family", "", ratio.round(3).to_markdown(), "",
        "## Effect of downsampling (originally 44.1 kHz files only)", "", effect.round(3).to_markdown(), "",
    ]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(REPORT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
