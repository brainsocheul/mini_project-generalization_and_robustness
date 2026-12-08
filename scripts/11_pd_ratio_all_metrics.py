"""PD share of the reference group (C, D-trained): every metric, not only the three in 04.

Same models, reference size, draws and seeds as 04 (the draws are identical), so the
sensitivity, specificity and discordance columns reproduce results/tables/pd_ratio.csv.
Added after the slides were drafted (2026-12-09): AUROC and within-person variability.

Run:  python scripts/11_pd_ratio_all_metrics.py
Output  results/tables/pd_ratio_all.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pdvoice import bootstrap, data, metrics, models  # noqa: E402

N_REF, PD_IN_REF, N_DRAWS = 12, (0, 3, 6, 9, 12), 1000
METRICS = ("auroc_subj", "auroc_rec", "sensitivity", "specificity", "discordance", "wsd", "nwsd")


def final_and_sd_ref(d: pd.DataFrame) -> dict:
    """Final settings and the 'fixed' denominator of 03, from D_cv.json or recomputed.

    Recomputed = the same folds as 03 (seed SEED + repeat) with the final settings of
    results/tables/internal_D_params.csv; the internal 'fixed' nwsd checks it.
    """
    path = ROOT / "data" / "processed" / "D_cv.json"
    if path.exists():
        d_cv = json.loads(path.read_text())
        return {n: (d_cv[n]["final"], d_cv[n]["sd_ref"]["fixed"]) for n in models.MODELS}
    params = pd.read_csv(ROOT / "results" / "tables" / "internal_D_params.csv")
    X, y, s = d[data.FEAT9].to_numpy(), d.label.to_numpy(), d.subject.to_numpy()
    out = {}
    for name in models.MODELS:
        final = json.loads(params.set_index("model").final_params[name])
        oof = np.zeros((models.N_REPEATS, len(y)))
        for r in range(models.N_REPEATS):
            for tr, te in models.subject_folds(s, y, models.SEED + r):
                oof[r, te] = models.Fitted(name, final, X[tr], y[tr]).score(X[te])
        sd_ref = float(np.mean(oof.std(axis=1, ddof=1)))
        ev = metrics.average([metrics.evaluate(d, o, models.THRESHOLD[name], sd_ref) for o in oof])
        print(name, final, "sd_ref", round(sd_ref, 4), "internal fixed nwsd",
              round(float(ev.metrics()["nwsd"][0]), 4), flush=True)
        out[name] = (final, sd_ref)
    return out


def main() -> None:
    d, c = data.load("D"), data.load("C")
    X, y = d[data.FEAT9].to_numpy(), d.label.to_numpy()
    fitted = {name: (models.Fitted(name, final, X, y), sd_ref)
              for name, (final, sd_ref) in final_and_sd_ref(d).items()}

    Xc = c[data.FEAT9].to_numpy()
    persons = c.drop_duplicates("subject").sort_values("subject")
    pd_ids = persons.subject[persons.label == 1].to_numpy()
    hc_ids = persons.subject[persons.label == 0].to_numpy()
    rows = []
    for k in PD_IN_REF:
        rng = np.random.default_rng([models.SEED, k])
        draws = [np.r_[rng.choice(pd_ids, k, replace=False),
                       rng.choice(hc_ids, N_REF - k, replace=False)] for _ in range(N_DRAWS)]
        for name, (model, sd_ref) in fitted.items():
            vals = {m: [] for m in METRICS}
            for ref in draws:
                is_ref = c.subject.isin(ref).to_numpy()
                scaler = StandardScaler().fit(Xc[is_ref])
                ev = metrics.evaluate(c[~is_ref], model.score(Xc[~is_ref], scaler),
                                      models.THRESHOLD[name], sd_ref)
                point = ev.metrics()
                for m in vals:
                    vals[m].append(point[m][0])
            for m, v in vals.items():
                lo, hi = bootstrap.interval(np.array(v))
                rows.append({"model": name, "pd_in_reference": k, "reference_size": N_REF,
                             "metric": m, "mean": np.mean(v), "draw_p2_5": lo, "draw_p97_5": hi})
            print("reference PD", k, name, flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "results" / "tables" / "pd_ratio_all.csv", index=False,
                              float_format="%.4f")


if __name__ == "__main__":
    main()
