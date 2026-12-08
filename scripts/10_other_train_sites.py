"""Exploratory, post hoc: the representations of 09 with A, B or C as the training site.

Same protocol as 09 (nested subject-level CV on the training site, same grids and seeds),
9 common features. C is confounded with recording conditions; B has 8 controls.

Run:  PYTHONPATH=src:scripts python scripts/10_other_train_sites.py
Output  results/tables/train_sites.csv
"""
from __future__ import annotations

import importlib
import pickle

import pandas as pd

from pdvoice import bootstrap, data

m = importlib.import_module("09_dimred_D")
REPS = ["raw9", "pc3", "pc2", "fam", "selpc1", "mean9"]
PLAN = {"A": ("B", "C"), "B": ("C",), "C": ("B",)}  # training site -> external targets
BASE = m.CACHE.parent / "train_sites"


def main() -> None:
    frames = {s: data.load(s) for s in "ABC"}
    rows = []
    for train, targets in PLAN.items():
        m.CACHE = BASE / train
        m.CACHE.mkdir(parents=True, exist_ok=True)
        # 09 calls the training frame "D" and evaluates the frames "B" and "C"
        other = {"B": frames[targets[0]], "C": frames[targets[-1]]}
        names = {"B": targets[0], "C": targets[-1]}
        for model in ("LR", "SVM"):
            for rep in REPS:
                m.run(model, rep, {"D": frames[train], **other})
                res = pickle.loads((m.CACHE / f"{rep}_{model}.pkl").read_bytes())
                done = set()
                for (key, norm), ev in res["evals"].items():
                    target = train if key == "D" else names[key]
                    if (target, norm) in done:
                        continue
                    done.add((target, norm))
                    seed = m.SEEDS["D"] if key == "D" else m.SEEDS[target if target in "BC" else "D"]
                    rows += [{"train": train, "target": target, "norm": norm, "model": model,
                              "rep": rep, **row} for row in bootstrap.summary(ev, seed)]
                print(train, model, rep, "done", flush=True)
            pd.DataFrame(rows).to_csv(m.TABLES / "train_sites.csv", index=False,
                                      float_format="%.4f")


if __name__ == "__main__":
    main()
