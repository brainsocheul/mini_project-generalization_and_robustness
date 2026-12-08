"""Build tidy tables from data/raw/ and write a data check report.

Outputs
  data/interim/A_istanbul2019.csv   one row per recording, 13 shared features (common names)
  data/interim/B_oxford.csv         same
  data/interim/D_naranjo.csv        one row per recording, 9 features (no DDP, DDA, NHR, HNR)
  data/interim/C_italian_pvs_index.csv  one row per sustained /a/ wav file (features come later)
  results/data_check.md             counts and checks used to confirm the research plan

Run after 00_download_data.py:  python scripts/01_build_tables.py
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "interim"
REPORT = ROOT / "results" / "data_check.md"

# The 13 features shared by all sites (plan section 2), common name -> source column
FEATURES = {
    "jitter_local":  ("locPctJitter", "MDVP:Jitter(%)"),
    "jitter_abs":    ("locAbsJitter", "MDVP:Jitter(Abs)"),
    "jitter_rap":    ("rapJitter", "MDVP:RAP"),
    "jitter_ppq5":   ("ppq5Jitter", "MDVP:PPQ"),
    "jitter_ddp":    ("ddpJitter", "Jitter:DDP"),
    "shimmer_local": ("locShimmer", "MDVP:Shimmer"),
    "shimmer_db":    ("locDbShimmer", "MDVP:Shimmer(dB)"),
    "shimmer_apq3":  ("apq3Shimmer", "Shimmer:APQ3"),
    "shimmer_apq5":  ("apq5Shimmer", "Shimmer:APQ5"),
    "shimmer_apq11": ("apq11Shimmer", "MDVP:APQ"),
    "shimmer_dda":   ("ddaShimmer", "Shimmer:DDA"),
    "nhr":           ("meanNoiseToHarmHarmonicity", "NHR"),
    "hnr":           ("meanHarmToNoiseHarmonicity", "HNR"),
}
FEAT = list(FEATURES)

# D (UCI #489): the 9 features used in the analysis, common name -> source column.
# D has no NHR, and its HNR is band-limited (VoiceSauce), so neither is mapped.
FEATURES_D = {
    "jitter_local": "Jitter_rel", "jitter_abs": "Jitter_abs", "jitter_rap": "Jitter_RAP",
    "jitter_ppq5": "Jitter_PPQ", "shimmer_local": "Shim_loc", "shimmer_db": "Shim_dB",
    "shimmer_apq3": "Shim_APQ3", "shimmer_apq5": "Shim_APQ5", "shimmer_apq11": "Shi_APQ11",
}

# Italian PVS file name: VA{take}{8-char code}{birth yy}{sex}{date+time}.wav
VA_RE = re.compile(r"^VA([12])(.{8})(\d{2})([MF])(\d+)\.wav$", re.I)


def load_a() -> pd.DataFrame:
    a = pd.read_csv(RAW / "istanbul2019" / "pd_speech_features.csv", header=1)
    df = pd.DataFrame({k: a[v[0]] for k, v in FEATURES.items()})
    df.insert(0, "site", "A")
    df.insert(1, "subject", "A_" + a["id"].astype(str))
    df.insert(2, "recording", a.groupby("id").cumcount() + 1)
    df.insert(3, "label", a["class"].astype(int))
    df.insert(4, "sex_raw", a["gender"])  # coding not documented in the UCI page; kept raw
    return df


def load_b() -> pd.DataFrame:
    b = pd.read_csv(RAW / "oxford" / "parkinsons.data")
    subj = b["name"].str.rsplit("_", n=1).str[0]
    df = pd.DataFrame({k: b[v[1]] for k, v in FEATURES.items()})
    df.insert(0, "site", "B")
    df.insert(1, "subject", "B_" + subj.str.replace("phon_R01_", "", regex=False))
    df.insert(2, "recording", b["name"].str.rsplit("_", n=1).str[1].astype(int))
    df.insert(3, "label", b["status"].astype(int))
    df.insert(4, "sex_raw", np.nan)
    return df


def load_d() -> pd.DataFrame:
    d = pd.read_csv(RAW / "naranjo" / "ReplicatedAcousticFeatures-ParkinsonDatabase.csv")
    df = pd.DataFrame({k: d[v] for k, v in FEATURES_D.items()})
    df["jitter_local"] = df["jitter_local"] / 100  # only this column is stored in percent
    df.insert(0, "site", "D")
    df.insert(1, "subject", "D_" + d["ID"].astype(str))
    df.insert(2, "recording", d["Recording"].astype(int))
    df.insert(3, "label", d["Status"].astype(int))
    df.insert(4, "sex_raw", d["Gender"])  # coding not verified
    # CONT-36 recordings 2 and 3 are identical in all 44 source features (docs/decisions.md)
    dup = (df.subject == "D_CONT-36") & (df.recording == 3)
    assert dup.sum() == 1
    return df[~dup].reset_index(drop=True)


def index_c() -> pd.DataFrame:
    base = RAW / "italian_pvs"
    rows = []
    for wav in sorted(base.rglob("*.wav")):
        m = VA_RE.match(wav.name)
        if not m:
            continue
        take, code, yy, sex, stamp = m.groups()
        group = wav.relative_to(base).parts[0]
        # Same person recorded on two dates appears in two folders, with the code's letters
        # in a different order and different case. Sorted letters + birth year + sex
        # identifies the person (checked by hand for the 3 repeated PD patients).
        person = "".join(sorted(code.lower().replace(" ", ""))) + yy + sex.upper()
        rows.append({
            "site": "C",
            "group": group,
            "label": 1 if "Parkinson" in group else 0,
            "folder": str(wav.parent.relative_to(base)),
            "person_key": person,
            "take": int(take),
            "birth_yy": int(yy),
            "sex": sex.upper(),
            "stamp": stamp,
            "path": str(wav.relative_to(ROOT)),
        })
    df = pd.DataFrame(rows)
    ids = {k: f"C_{i:02d}" for i, k in enumerate(sorted(df.person_key.unique()), 1)}
    df.insert(1, "subject", df.person_key.map(ids))
    sess = {f: j for j, f in enumerate(sorted(df.folder.unique()), 1)}
    df.insert(2, "session", df.folder.map(sess))
    return df


def summarize(df: pd.DataFrame) -> pd.Series:
    g = df.groupby("subject").agg(label=("label", "first"), n=("label", "size"),
                                  nlab=("label", "nunique"))
    assert (g.nlab == 1).all(), "label differs within a subject"
    return pd.Series({
        "subjects": len(g), "PD": int((g.label == 1).sum()), "HC": int((g.label == 0).sum()),
        "recordings": len(df),
        "recordings/subject": ", ".join(f"{k}x{v}" for k, v in g.n.value_counts().sort_index().items()),
    })


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    a, b, c, d = load_a(), load_b(), index_c(), load_d()
    d.to_csv(OUT / "D_naranjo.csv", index=False)
    a.to_csv(OUT / "A_istanbul2019.csv", index=False)
    b.to_csv(OUT / "B_oxford.csv", index=False)
    c.to_csv(OUT / "C_italian_pvs_index.csv", index=False)

    c_used = c[~c.group.str.contains("Young")]
    counts = pd.DataFrame({"A Istanbul 2019": summarize(a), "B Oxford": summarize(b),
                           "C Italian PVS (/a/ files)": summarize(c_used),
                           "D Replicated (UCI 489)": summarize(d)})

    # C: who has a usable within-session pair, who was recorded on two dates
    sess = c_used.groupby(["subject", "session"]).agg(label=("label", "first"), n=("take", "size"))
    pairs = sess[sess.n == 2].reset_index()
    persons_with_pair = pairs.groupby("subject").label.first()
    multi = c_used.groupby("subject").session.nunique()
    multi = multi[multi > 1]
    single = sess[sess.n == 1].reset_index()

    med = pd.DataFrame({"A median": a[FEAT].median(), "B median": b[FEAT].median(),
                        "B / A": (b[FEAT].median() / a[FEAT].median())}).round(5)
    ratio = pd.DataFrame({
        "A": [np.median(a.jitter_rap / a.jitter_local), np.median(a.jitter_ppq5 / a.jitter_local),
              np.median(a.jitter_ddp / a.jitter_rap), np.median(a.shimmer_apq3 / a.shimmer_local)],
        "B": [np.median(b.jitter_rap / b.jitter_local), np.median(b.jitter_ppq5 / b.jitter_local),
              np.median(b.jitter_ddp / b.jitter_rap), np.median(b.shimmer_apq3 / b.shimmer_local)],
    }, index=["rap / local jitter", "ppq5 / local jitter", "ddp / rap", "apq3 / local shimmer"]).round(3)

    lines = [
        "# Data check",
        "",
        "Generated by `scripts/01_build_tables.py`. Numbers below are computed from the downloaded files.",
        "",
        "## Counts",
        "",
        counts.to_markdown(),
        "",
        "C excludes the 15 young controls (no sustained vowel files). C subjects are unique persons, "
        "after merging folders of the same person recorded on different dates.",
        "",
        "## C: pairs and repeat sessions",
        "",
        f"- Persons with at least one within-session /a/ pair: {len(persons_with_pair)} "
        f"(PD {int((persons_with_pair == 1).sum())}, HC {int((persons_with_pair == 0).sum())})",
        f"- Sessions with only one /a/ file: "
        + (", ".join(f"{r.subject} ({r.n} file)" for r in single.itertuples()) or "none"),
        f"- Persons recorded on two dates (PD folders): {len(multi)} -> "
        + ", ".join(multi.index),
        "",
        "## Shared features: medians",
        "",
        med.to_markdown(),
        "",
        "## Internal consistency of feature definitions",
        "",
        "Ratios between features of the same family, median over recordings. "
        "`ddp = 3 x rap` holds in both, so the files are read correctly. "
        "If period perturbations were independent noise, rap / local jitter would be about 0.58 "
        "(sd ratio sqrt(6)/3 : sqrt(2)). B is near that; A is far below it. Whether this is a "
        "definition/implementation difference or real signal is checked once C is extracted with Praat.",
        "",
        ratio.to_markdown(),
        "",
        "## D: medians of the 9 features",
        "",
        "Pooled over all recordings (not split by label).",
        "",
        d[list(FEATURES_D)].median().to_frame("D median").round(6).to_markdown(),
        "",
    ]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(REPORT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
