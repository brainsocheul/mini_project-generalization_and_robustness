"""B only: nested subject-level CV with 9 features vs 11 (+NHR, HNR).

Requested after seeing the external results, so exploratory. Same models, grids and metrics
as the D internal evaluation (03), but ONE round of 5-fold CV instead of 20 repeats.

Run after 01:  python scripts/07_b_within_site.py
Outputs  results/tables/b_internal{,_diff,_picked}.csv
"""
from __future__ import annotations

import importlib.util
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pdvoice import bootstrap, data, metrics, models  # noqa: E402

spec = importlib.util.spec_from_file_location("cv03", ROOT / "scripts" / "03_internal_cv.py")
cv03 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cv03)

TABLES = ROOT / "results" / "tables"
SEED_B = models.SEED + 2
N_REPEATS = 1


def main() -> None:
    df = data.load("B")
    y, subjects = df.label.to_numpy(), df.subject.to_numpy()
    perf, diffs, picked = [], [], []
    for name in models.MODELS:
        evals = {}
        for feats in (data.FEAT9, data.FEAT11):
            X = df[feats].to_numpy()
            res = Parallel(n_jobs=2)(delayed(cv03.nested_repeat)(name, X, y, subjects, r)
                                     for r in range(N_REPEATS))
            oof = np.stack([s for s, _ in res])
            sd_ref = float(np.mean(oof.std(axis=1, ddof=1)))
            ev = metrics.average([metrics.evaluate(df, s, models.THRESHOLD[name], sd_ref)
                                  for s in oof])
            n = len(feats)
            evals[n] = ev
            perf += [{"model": name, "n_features": n, **r} for r in bootstrap.summary(ev, SEED_B)]
            counts = Counter(p for _, picks in res for p in picks)
            picked += [{"model": name, "n_features": n, "params": p, "times": t}
                       for p, t in counts.most_common()]
            print(name, n, "done", flush=True)
        diffs += [{"model": name, **r} for r in
                  bootstrap.difference(evals[9], evals[11], SEED_B, SEED_B, paired=True)]
    for fname, rows in (("b_internal", perf), ("b_internal_diff", diffs),
                        ("b_internal_picked", picked)):
        pd.DataFrame(rows).to_csv(TABLES / f"{fname}.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
