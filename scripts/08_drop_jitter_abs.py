"""D without jitter_abs (8 features) applied to B, compared with the 9-feature model.

Exploratory, run after seeing the D->B result. Question: does the D->B failure go away when
jitter_abs (the suspected pitch cue) is removed?
Written before running: a clear recovery of the B AUROC toward the within-B level (about .8)
supports the suspicion; no change means another cause has to be looked for.

One fit per model with the final hyperparameters from 03 (only the feature set changes).
Also one round of 5-fold subject-level CV inside D, for reference.

Run after 03:  python scripts/08_drop_jitter_abs.py
Output  results/tables/drop_jitter_abs.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pdvoice import bootstrap, data, metrics, models  # noqa: E402

SEED_D, SEED_B = models.SEED + 1, models.SEED + 2
FEAT8 = [f for f in data.FEAT9 if f != "jitter_abs"]


def main() -> None:
    d_cv = json.loads((ROOT / "data" / "processed" / "D_cv.json").read_text())
    d, b = data.load("D"), data.load("B")
    y, subjects = d.label.to_numpy(), d.subject.to_numpy()
    rows = []
    for name in models.MODELS:
        params, sd_ref = d_cv[name]["final"], d_cv[name]["sd_ref"]["fixed"]
        evals = {}
        for feats in (data.FEAT9, FEAT8):
            X, n = d[feats].to_numpy(), len(feats)
            oof = np.zeros(len(y))
            for tr, te in models.subject_folds(subjects, y, models.SEED):
                oof[te] = models.Fitted(name, params, X[tr], y[tr]).score(X[te])
            evals["D (5-fold, once)", n] = metrics.evaluate(
                d, oof, models.THRESHOLD[name], float(oof.std(ddof=1)))
            model = models.Fitted(name, params, X, y)
            evals["D -> B", n] = metrics.evaluate(
                b, model.score(b[feats].to_numpy()), models.THRESHOLD[name], sd_ref)
        for where, seed in (("D (5-fold, once)", SEED_D), ("D -> B", SEED_B)):
            for n in (9, 8):
                rows += [{"model": name, "where": where, "features": str(n), **r}
                         for r in bootstrap.summary(evals[where, n], seed)]
            diff = bootstrap.difference(evals[where, 9], evals[where, 8], seed, seed, paired=True)
            rows += [{"model": name, "where": where, "features": "8 - 9", "metric": r["metric"],
                      "value": r["diff"], "ci_low": r["ci_low"], "ci_high": r["ci_high"]}
                     for r in diff]

    out = pd.DataFrame(rows)
    # the 9-feature D -> B row must reproduce the pre-specified analysis (04)
    old = pd.read_csv(ROOT / "results" / "tables" / "external.csv")
    old = old[(old.train == "D") & (old.target == "B") & (old.norm == "train")]
    new = out[(out["where"] == "D -> B") & (out.features == "9")]
    both = old.merge(new, on=["model", "metric"], suffixes=("_old", "_new"))
    assert len(both) == len(old) and np.allclose(both.value_old, both.value_new, atol=1e-3)
    out.to_csv(ROOT / "results" / "tables" / "drop_jitter_abs.csv", index=False,
               float_format="%.4f")
    print("9-feature D -> B matches results/tables/external.csv")


if __name__ == "__main__":
    main()
