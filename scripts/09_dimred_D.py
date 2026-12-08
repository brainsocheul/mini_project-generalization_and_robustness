"""Dimension reduction on D-trained models (post hoc, exploratory). See docs/dimred_D_plan.md.

Same protocol as 03/04 (nested subject-level CV, same grids and seeds); only the input
representation changes. Standardisation and axes are fitted on training rows only.

Run after 02:  python scripts/09_dimred_D.py fit LR SVM RF
               python scripts/09_dimred_D.py report
Outputs  data/processed/dimred/*.pkl, results/tables/dimred_D{,_diff,_params,_loadings}.csv
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.linalg import orthogonal_procrustes

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pdvoice import bootstrap, data, metrics, models  # noqa: E402

TABLES = ROOT / "results" / "tables"
CACHE = ROOT / "data" / "processed" / "dimred"
F = data.FEAT9
J = [f for f in F if f.startswith("jitter")]
S = [f for f in F if f.startswith("shimmer")]
SEL = ["jitter_local", "shimmer_local"]

# block = (features, k, individual). k: None raw features, "mean" equal weights, int PCs
REPS = {
    "raw9": [(F, None, False)],
    "sel2": [(SEL, None, False)],
    "pc3": [(F, 3, False)],
    "fam": [(J, 1, False), (S, 1, False)],
    "selpc1": [(SEL, 1, False)],
    "pc2": [(F, 2, False)],
    "pc2_ind": [(F, 2, True)],
    "fam_ind": [(J, 1, True), (S, 1, True)],
    "selpc1_ind": [(SEL, 1, True)],
    "mean9": [(F, "mean", False)],
}
INDIVIDUAL_PAIRS = {"pc2_ind": "pc2", "fam_ind": "fam", "selpc1_ind": "selpc1"}
SEEDS = {"D": models.SEED + 1, "B": models.SEED + 2, "C": models.SEED + 3}


def group_axes(Z, k):
    W = np.linalg.svd(Z - Z.mean(0), full_matrices=False)[2][:k].T
    return W * np.sign(W[np.abs(W).argmax(0), range(k)])


def subject_axes(Zs, W):
    """PCA of one person's recordings, rotated/flipped onto the group axes W (no labels)."""
    k = W.shape[1]
    _, sv, vt = np.linalg.svd(Zs - Zs.mean(0), full_matrices=False)
    own = [v for v, s in zip(vt[:k], sv[:k]) if s > 1e-10]
    for g in W.T:  # too few recordings: complete with group directions
        if len(own) == k:
            break
        r = g - sum((g @ v) * v for v in own)
        if np.linalg.norm(r) > 1e-8:
            own.append(r / np.linalg.norm(r))
    V = np.array(own).T
    R, _ = orthogonal_procrustes(V, W)
    return V @ R


class Rep:
    def __init__(self, name, X):
        """X: DataFrame of training rows."""
        self.blocks = []
        for cols, k, ind in REPS[name]:
            A = X[cols].to_numpy()
            mu, sd = A.mean(0), A.std(0)
            W = group_axes((A - mu) / sd, k) if isinstance(k, int) else None
            self.blocks.append((cols, k, ind, mu, sd, W))

    def transform(self, X, subjects, site=False):
        """site=True: standardise with the mean/SD of the rows given (target site, no labels)."""
        out = []
        for cols, k, ind, mu, sd, W in self.blocks:
            A = X[cols].to_numpy()
            if k is None:
                out.append((A - A.mean(0)) / A.std(0) * sd + mu if site else A)
                continue
            Z = (A - A.mean(0)) / A.std(0) if site else (A - mu) / sd
            if k == "mean":
                out.append(Z.mean(1, keepdims=True))
            elif not ind:
                out.append(Z @ W)
            else:
                P = np.zeros((len(Z), k))
                for s in np.unique(subjects):
                    m = subjects == s
                    P[m] = Z[m] @ subject_axes(Z[m], W)
                out.append(P)
        return np.hstack(out)


def fold_data(name, df, tr, te):
    rep = Rep(name, df[tr])
    s = df.subject.to_numpy()
    return rep.transform(df[tr], s[tr]), rep.transform(df[te], s[te])


def inner_select(model, name, df, seed):
    y, subj = df.label.to_numpy(), df.subject.to_numpy()
    grid = models.GRIDS[model]
    auc = np.zeros((len(grid), models.N_FOLDS))
    for k, (tr, te) in enumerate(models.subject_folds(subj, y, seed)):
        A, B = fold_data(name, df, tr, te)
        for i, params in enumerate(grid):
            s = models.Fitted(model, params, A, y[tr]).score(B)
            auc[i, k] = models.subject_mean_auroc(subj[te], y[te], s)
    return models.best(model, auc.mean(axis=1))


def one_repeat(model, name, df, r):
    """Nested out-of-fold score, plus every grid entry on the same outer folds."""
    y, subj = df.label.to_numpy(), df.subject.to_numpy()
    grid = models.GRIDS[model]
    nested = np.zeros(len(y))
    oof = np.zeros((len(grid), len(y)))
    auc = np.zeros((len(grid), models.N_FOLDS))
    for k, (tr, te) in enumerate(models.subject_folds(subj, y, models.SEED + r)):
        A, B = fold_data(name, df, tr, te)
        for i, params in enumerate(grid):
            oof[i, te] = models.Fitted(model, params, A, y[tr]).score(B)
            auc[i, k] = models.subject_mean_auroc(subj[te], y[te], oof[i, te])
        params = inner_select(model, name, df[tr], models.SEED + 1000 + 10 * r + k)
        nested[te] = oof[grid.index(params), te]
    return nested, oof, auc


def run(model, name, frames):
    out = CACHE / f"{name}_{model}.pkl"
    if out.exists():
        return
    d = frames["D"]
    res = Parallel(n_jobs=2)(delayed(one_repeat)(model, name, d, r)
                             for r in range(models.N_REPEATS))
    nested = np.stack([x[0] for x in res])
    mean_auc = np.mean([x[2] for x in res], axis=(0, 2))
    final = models.best(model, mean_auc)
    fixed = np.stack([x[1][models.GRIDS[model].index(final)] for x in res])
    th = models.THRESHOLD[model]
    sd_nested = float(np.mean(nested.std(axis=1, ddof=1)))
    sd_fixed = float(np.mean(fixed.std(axis=1, ddof=1)))
    evals = {("D", "nested"): metrics.average(
        [metrics.evaluate(d, s, th, sd_nested) for s in nested])}
    rep = Rep(name, d)
    clf = models.Fitted(model, final, rep.transform(d, d.subject.to_numpy()), d.label.to_numpy())
    for target in "BC":
        t = frames[target]
        for norm in ("train", "site"):
            Xt = rep.transform(t, t.subject.to_numpy(), site=(norm == "site"))
            evals[(target, norm)] = metrics.evaluate(t, clf.score(Xt), th, sd_fixed)
    out.write_bytes(pickle.dumps({"final": final, "evals": evals}))


def balanced_accuracy(ev, seed):
    b = ev.metrics(bootstrap.weights(ev.label, seed))
    p = ev.metrics()
    return ((p["sensitivity"][0] + p["specificity"][0]) / 2,
            (b["sensitivity"] + b["specificity"]) / 2)


def report():
    res = {}
    for f in CACHE.glob("*.pkl"):
        name, model = f.stem.rsplit("_", 1)
        res[(name, model)] = pickle.loads(f.read_bytes())
    perf, diffs, params = [], [], []
    for (name, model), r in sorted(res.items()):
        params.append({"rep": name, "model": model, "final_params": json.dumps(r["final"])})
        for (target, norm), ev in r["evals"].items():
            key = {"rep": name, "model": model, "target": target, "norm": norm}
            seed = SEEDS[target]
            perf += [{**key, **row} for row in bootstrap.summary(ev, seed)]
            v, boot = balanced_accuracy(ev, seed)
            lo, hi = bootstrap.interval(boot)
            perf.append({**key, "metric": "balanced_acc", "value": v, "ci_low": lo, "ci_high": hi})
            for tag, base_name in (("vs raw9", "raw9"), ("individual vs group",
                                                         INDIVIDUAL_PAIRS.get(name))):
                if base_name is None or base_name == name or (base_name, model) not in res:
                    continue
                base = res[(base_name, model)]["evals"][(target, norm)]
                k2 = {"comparison": tag, "base": base_name, **key}
                diffs += [{**k2, **row} for row in
                          bootstrap.difference(base, ev, seed, seed, paired=True)]
                v0, b0 = balanced_accuracy(base, seed)
                lo, hi = bootstrap.interval(boot - b0)
                diffs.append({**k2, "metric": "balanced_acc", "diff": v - v0,
                              "ci_low": lo, "ci_high": hi})
    d = data.load("D")
    load_rows = []
    for name in ("pc3", "pc2", "fam", "selpc1"):
        for b, (cols, k, ind, mu, sd, W) in enumerate(Rep(name, d).blocks):
            A = (d[cols].to_numpy() - mu) / sd
            share = np.linalg.svd(A - A.mean(0), compute_uv=False) ** 2
            share = share / share.sum()
            for j in range(W.shape[1]):
                load_rows += [{"rep": name, "block": b, "pc": j + 1, "variance_share": share[j],
                               "feature": f, "loading": W[i, j]} for i, f in enumerate(cols)]
    for fname, rows in (("dimred_D", perf), ("dimred_D_diff", diffs),
                        ("dimred_D_params", params), ("dimred_D_loadings", load_rows)):
        pd.DataFrame(rows).to_csv(TABLES / f"{fname}.csv", index=False, float_format="%.4f")


def main():
    if sys.argv[1] == "report":
        report()
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    frames = {s: data.load(s) for s in "BCD"}
    for model in sys.argv[2:]:
        for name in REPS:
            run(model, name, frames)
            print(model, name, "done", flush=True)


if __name__ == "__main__":
    main()
