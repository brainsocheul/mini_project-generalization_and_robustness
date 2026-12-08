"""D internal evaluation: nested subject-level CV, and the final hyperparameters.

nested  5-fold x 20 repeats, hyperparameters picked inside each training fold (reported as
        the internal performance)
fixed   the same folds with the final hyperparameters (selected on all of D). Slightly
        optimistic; used for the score SD reference and for same-scale logit comparisons.

Run after 02:  python scripts/03_internal_cv.py
Outputs  results/tables/internal_D{,_params,_grid}.csv, data/processed/D_cv.json
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pdvoice import bootstrap, data, metrics, models  # noqa: E402

TABLES = ROOT / "results" / "tables"
PROCESSED = ROOT / "data" / "processed"
SEED_D = models.SEED + 1


def nested_repeat(name, X, y, subjects, r):
    score, picked = np.zeros(len(y)), []
    for k, (tr, te) in enumerate(models.subject_folds(subjects, y, models.SEED + r)):
        params = models.inner_select(name, X[tr], y[tr], subjects[tr],
                                     models.SEED + 1000 + 10 * r + k)
        score[te] = models.Fitted(name, params, X[tr], y[tr]).score(X[te])
        picked.append(json.dumps(params))
    return score, picked


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df = data.load("D")
    X, y, subjects = df[data.FEAT9].to_numpy(), df.label.to_numpy(), df.subject.to_numpy()

    perf, chosen_rows, grid_rows, saved = [], [], [], {}
    for name in models.MODELS:
        final, mean_auc, oof_fixed = models.grid_cv(name, X, y, subjects)
        res = Parallel(n_jobs=2)(delayed(nested_repeat)(name, X, y, subjects, r)
                                 for r in range(models.N_REPEATS))
        oof_nested = np.stack([s for s, _ in res])
        counts = Counter(p for _, picks in res for p in picks)
        for params, auc in zip(models.GRIDS[name], mean_auc):
            grid_rows.append({"model": name, "params": json.dumps(params), "mean_auroc": auc,
                              "nested_times_picked": counts[json.dumps(params)],
                              "final": params == final})
        chosen_rows.append({"model": name, "final_params": json.dumps(final)})

        sd_ref = {}
        for tag, oof in (("nested", oof_nested), ("fixed", oof_fixed)):
            sd_ref[tag] = float(np.mean(oof.std(axis=1, ddof=1)))
            ev = metrics.average([metrics.evaluate(df, s, models.THRESHOLD[name], sd_ref[tag])
                                  for s in oof])
            perf += [{"model": name, "estimate": tag, **row}
                     for row in bootstrap.summary(ev, SEED_D)]
        saved[name] = {"final": final, "sd_ref": sd_ref, "oof_nested": oof_nested.tolist(),
                       "oof_fixed": oof_fixed.tolist()}
        print(name, "done, final", final, flush=True)

    pd.DataFrame(perf).to_csv(TABLES / "internal_D.csv", index=False, float_format="%.4f")
    pd.DataFrame(chosen_rows).to_csv(TABLES / "internal_D_params.csv", index=False)
    pd.DataFrame(grid_rows).to_csv(TABLES / "internal_D_grid.csv", index=False,
                                   float_format="%.4f")
    (PROCESSED / "D_cv.json").write_text(json.dumps(saved))


if __name__ == "__main__":
    main()
