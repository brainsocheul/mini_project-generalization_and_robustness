"""Load the per-recording tables in data/interim/ and apply the fixed log transform."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INTERIM = ROOT / "data" / "interim"

FEAT9 = ["jitter_local", "jitter_abs", "jitter_rap", "jitter_ppq5", "shimmer_local",
         "shimmer_db", "shimmer_apq3", "shimmer_apq5", "shimmer_apq11"]
FEAT11 = FEAT9 + ["nhr", "hnr"]
NOT_LOGGED = {"shimmer_db", "hnr"}

FILES = {"A": "A_istanbul2019.csv", "B": "B_oxford.csv",
         "C": "C_italian_pvs_main.csv", "D": "D_naranjo.csv"}


def load(site: str) -> pd.DataFrame:
    """Columns: subject, visit, recording, label, then the features (log where fixed).

    visit is the recording session for C; the other sites have a single visit per subject.
    """
    df = pd.read_csv(INTERIM / FILES[site])
    feats = [f for f in FEAT11 if f in df.columns]
    out = df[["subject", "recording", "label"]].copy()
    out.insert(1, "visit", df["session"] if "session" in df.columns else 1)
    for f in feats:
        if f in NOT_LOGGED:
            out[f] = df[f]
        else:
            assert (df[f] > 0).all(), f"{site}:{f} has non-positive values"
            out[f] = np.log(df[f])
    assert not out[feats].isna().any().any(), f"{site} has missing feature values"
    return out.reset_index(drop=True)
