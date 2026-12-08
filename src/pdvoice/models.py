"""LR / RBF-SVM / random forest, subject-level folds and hyperparameter selection."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .metrics import auroc

SEED = 20261208
N_FOLDS, N_REPEATS = 5, 20
MODELS = ("LR", "SVM", "RF")
THRESHOLD = {"LR": 0.0, "SVM": 0.0, "RF": 0.5}

# Ordered from the most to the least regularised: ties go to the first entry.
GRIDS = {
    "LR": [{"C": c} for c in (0.01, 0.1, 1, 10, 100)],
    "SVM": [{"C": c, "gamma": g} for c in (0.1, 1, 10, 100) for g in (0.01, 0.1, 1)],
    "RF": [{"min_samples_leaf": m} for m in (10, 5, 3, 1)],
}


def make(name: str, params: dict):
    if name == "LR":
        return LogisticRegression(class_weight="balanced", max_iter=10000, **params)
    if name == "SVM":
        return SVC(kernel="rbf", class_weight="balanced", **params)
    return RandomForestClassifier(n_estimators=500, class_weight="balanced",
                                  random_state=SEED, n_jobs=1, **params)


class Fitted:
    """A classifier plus the standardisation learned on its training rows."""

    def __init__(self, name: str, params: dict, X: np.ndarray, y: np.ndarray):
        self.name = name
        self.scaler = StandardScaler().fit(X)
        self.clf = make(name, params).fit(self.scaler.transform(X), y)

    def score(self, X: np.ndarray, scaler: StandardScaler | None = None) -> np.ndarray:
        """Decision value (LR logit, SVM margin) or RF probability of PD.

        scaler=None standardises with the training mean/SD; pass another fitted scaler to
        standardise with a reference group from the target site instead.
        """
        Z = (scaler or self.scaler).transform(X)
        if self.name == "RF":
            return self.clf.predict_proba(Z)[:, 1]
        return self.clf.decision_function(Z)


def subject_folds(subjects: np.ndarray, labels: np.ndarray, seed: int):
    """Yield (train_mask, test_mask) over rows, stratified and split by subject."""
    first = pd.DataFrame({"s": subjects, "y": labels}).drop_duplicates("s").sort_values("s")
    ids, y = first.s.to_numpy(), first.y.to_numpy()
    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed)
    for _, test in skf.split(ids, y):
        test_mask = np.isin(subjects, ids[test])
        yield ~test_mask, test_mask


def subject_mean_auroc(subjects, labels, scores) -> float:
    g = pd.DataFrame({"s": subjects, "y": labels, "p": scores}).groupby("s").mean()
    return auroc(g.y.to_numpy(), g.p.to_numpy())


def best(name: str, mean_auc: np.ndarray) -> dict:
    return GRIDS[name][int(np.flatnonzero(mean_auc >= mean_auc.max() - 1e-12)[0])]


def inner_select(name, X, y, subjects, seed) -> dict:
    """One round of subject-level 5-fold CV on the given rows."""
    auc = np.zeros((len(GRIDS[name]), N_FOLDS))
    for k, (tr, te) in enumerate(subject_folds(subjects, y, seed)):
        for i, params in enumerate(GRIDS[name]):
            s = Fitted(name, params, X[tr], y[tr]).score(X[te])
            auc[i, k] = subject_mean_auroc(subjects[te], y[te], s)
    return best(name, auc.mean(axis=1))


def grid_cv(name, X, y, subjects, n_jobs=2):
    """5-fold x 20 repeats for every grid entry on the whole training set.

    Returns (selected params, mean AUROC per entry, out-of-fold scores of the selected
    entry with shape (repeats, rows)).
    """
    from joblib import Parallel, delayed

    def one(r):
        oof = np.zeros((len(GRIDS[name]), len(y)))
        auc = np.zeros((len(GRIDS[name]), N_FOLDS))
        for k, (tr, te) in enumerate(subject_folds(subjects, y, SEED + r)):
            for i, params in enumerate(GRIDS[name]):
                oof[i, te] = Fitted(name, params, X[tr], y[tr]).score(X[te])
                auc[i, k] = subject_mean_auroc(subjects[te], y[te], oof[i, te])
        return oof, auc

    res = Parallel(n_jobs=n_jobs)(delayed(one)(r) for r in range(N_REPEATS))
    mean_auc = np.mean([a for _, a in res], axis=(0, 2))
    chosen = best(name, mean_auc)
    i = GRIDS[name].index(chosen)
    return chosen, mean_auc, np.stack([o[i] for o, _ in res])
