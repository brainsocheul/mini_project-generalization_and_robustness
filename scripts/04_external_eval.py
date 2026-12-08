"""External evaluation on B (exploratory) and C (confirmatory).

  D (9 features) -> B, C         main analysis
  A (9 / 11 features) -> B, C    comparison, and the effect of adding NHR and HNR
  standardisation: training mean/SD (main) vs the target site's own mean/SD (no labels)
  PD share of a 12-person reference group on C (D-trained models)

Run after 03:  python scripts/04_external_eval.py
Outputs  results/tables/{external,differences,pd_ratio,c_two_visits,a_params}.csv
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

TABLES = ROOT / "results" / "tables"
SEEDS = {"D": models.SEED + 1, "B": models.SEED + 2, "C": models.SEED + 3}
TRAIN_SETS = (("D", data.FEAT9), ("A", data.FEAT9), ("A", data.FEAT11))
N_REF, PD_IN_REF, N_DRAWS = 12, (0, 3, 6, 9, 12), 1000


def main() -> None:
    d_cv = json.loads((ROOT / "data" / "processed" / "D_cv.json").read_text())
    frames = {s: data.load(s) for s in "ABCD"}

    perf, diffs, a_params, evals, fitted = [], [], [], {}, {}
    for train, feats in TRAIN_SETS:
        tr = frames[train]
        X, y, subj = tr[feats].to_numpy(), tr.label.to_numpy(), tr.subject.to_numpy()
        for name in models.MODELS:
            if train == "D":
                params, sd_ref = d_cv[name]["final"], d_cv[name]["sd_ref"]["fixed"]
            else:
                params, _, oof = models.grid_cv(name, X, y, subj)
                sd_ref = float(np.mean(oof.std(axis=1, ddof=1)))
                a_params.append({"n_features": len(feats), "model": name,
                                 "final_params": json.dumps(params)})
            model = models.Fitted(name, params, X, y)
            if train == "D":
                fitted[name] = (model, sd_ref)
            for target in "BC":
                te = frames[target]
                Xt = te[feats].to_numpy()
                for norm in ("train", "site"):
                    scaler = None if norm == "train" else StandardScaler().fit(Xt)
                    ev = metrics.evaluate(te, model.score(Xt, scaler),
                                          models.THRESHOLD[name], sd_ref)
                    key = (train, len(feats), name, target, norm)
                    evals[key] = ev
                    perf += [{"train": train, "n_features": len(feats), "model": name,
                              "target": target, "norm": norm, **row}
                             for row in bootstrap.summary(ev, SEEDS[target])]
            print(train, len(feats), name, params, flush=True)

    def add(comparison, key, rows):
        train, n, name, target, norm = key
        diffs.extend({"comparison": comparison, "train": train, "n_features": n, "model": name,
                      "target": target, "norm": norm, **r} for r in rows)

    # external minus internal (D-trained, different people)
    df_d = frames["D"]
    for name in models.MODELS:
        for tag in ("nested", "fixed"):
            internal = metrics.average([
                metrics.evaluate(df_d, np.array(s), models.THRESHOLD[name],
                                 d_cv[name]["sd_ref"][tag]) for s in d_cv[name][f"oof_{tag}"]])
            for target in "BC":
                key = ("D", 9, name, target, "train")
                add(f"external - internal({tag})", key, bootstrap.difference(
                    internal, evals[key], SEEDS["D"], SEEDS[target], paired=False))
    for (train, n, name, target, norm), ev in evals.items():
        if norm == "site":
            base = evals[(train, n, name, target, "train")]
            add("site - train standardisation", (train, n, name, target, "both"),
                bootstrap.difference(base, ev, SEEDS[target], SEEDS[target], paired=True))
        if n == 11:
            base = evals[(train, 9, name, target, norm)]
            add("11 - 9 features", (train, 11, name, target, norm),
                bootstrap.difference(base, ev, SEEDS[target], SEEDS[target], paired=True))

    # PD share of the reference group (C, D-trained). Reference persons are never evaluated.
    c = frames["C"]
    Xc = c[data.FEAT9].to_numpy()
    persons = c.drop_duplicates("subject").sort_values("subject")
    pd_ids = persons.subject[persons.label == 1].to_numpy()
    hc_ids = persons.subject[persons.label == 0].to_numpy()
    ratio_rows = []
    for k in PD_IN_REF:
        rng = np.random.default_rng([models.SEED, k])
        draws = [np.r_[rng.choice(pd_ids, k, replace=False),
                       rng.choice(hc_ids, N_REF - k, replace=False)] for _ in range(N_DRAWS)]
        for name, (model, sd_ref) in fitted.items():
            vals = {m: [] for m in ("sensitivity", "specificity", "discordance")}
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
                ratio_rows.append({"model": name, "pd_in_reference": k, "reference_size": N_REF,
                                   "metric": m, "mean": np.mean(v), "draw_p2_5": lo,
                                   "draw_p97_5": hi})
            print("reference PD", k, name, flush=True)

    # The persons recorded on two dates: cases only, no statistics
    visits = c.groupby("subject").visit.nunique()
    two = c[c.subject.isin(visits[visits > 1].index)]
    cases = []
    for name, (model, _) in fitted.items():
        pred = model.score(two[data.FEAT9].to_numpy()) > models.THRESHOLD[name]
        g = two.assign(judged_pd=pred).groupby(["subject", "visit", "label"]).judged_pd
        cases.append(g.agg(["sum", "size"]).reset_index().assign(model=name))

    for fname, rows in (("external", perf), ("differences", diffs), ("pd_ratio", ratio_rows),
                        ("a_params", a_params)):
        pd.DataFrame(rows).to_csv(TABLES / f"{fname}.csv", index=False, float_format="%.4f")
    pd.concat(cases).rename(columns={"sum": "n_judged_pd", "size": "n_recordings"}).to_csv(
        TABLES / "c_two_visits.csv", index=False)


if __name__ == "__main__":
    main()
