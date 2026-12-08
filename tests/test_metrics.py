"""Check metric, bootstrap and fold code on small cases with known answers.

Run:  python tests/test_metrics.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pdvoice import bootstrap, metrics, models  # noqa: E402


def test_pairs():
    one = np.ones(3)
    assert metrics.pair_discordance(np.array([1, 1, 0]), one) == 2 / 3
    # two visits: pairs are formed inside a visit only
    assert metrics.pair_discordance(np.array([1, 1, 0, 0]), np.array([1, 1, 2, 2])) == 0
    assert np.isnan(metrics.pair_discordance(np.array([1]), np.array([1])))
    assert np.isclose(metrics.within_sd(np.array([0., 2., 5., 5.]), np.array([1, 1, 2, 2])),
                      np.sqrt(2) / 2)


def test_evaluation_matches_brute_force():
    rng = np.random.default_rng(0)
    rows = [(f"s{i:02d}", 1, i % 2) for i in range(12) for _ in range(rng.integers(1, 5))]
    df = pd.DataFrame(rows, columns=["subject", "visit", "label"])
    score = np.round(rng.normal(size=len(df)) + df.label, 1)  # rounding creates ties
    ev = metrics.evaluate(df, score.to_numpy(), 0.5, sd_ref=2.0)
    w = bootstrap.weights(ev.label, seed=1, n_boot=20)
    got = ev.metrics(w)
    for r in range(len(w)):
        # expand the resample into explicit rows and compare with sklearn / pandas
        parts = []
        for i, s in enumerate(ev.subjects):
            for c in range(int(w[r, i])):
                g = df[df.subject == s].assign(score=score[df.subject == s], subject=f"{s}-{c}")
                parts.append(g)
        x = pd.concat(parts)
        g = x.groupby("subject").agg(y=("label", "first"), p=("score", "mean"))
        assert np.isclose(got["auroc_rec"][r], roc_auc_score(x.label, x.score))
        assert np.isclose(got["auroc_subj"][r], roc_auc_score(g.y, g.p))
        acc = ((x.score > 0.5).astype(int) == x.label).groupby(x.subject).mean()
        assert np.isclose(got["sensitivity"][r], acc[g.y == 1].mean())
        assert np.isclose(got["specificity"][r], acc[g.y == 0].mean())
    assert np.allclose(ev.nwsd, ev.wsd / 2, equal_nan=True)


def test_bootstrap_is_stratified_and_paired():
    y = np.array([0, 0, 0, 1, 1])
    w = bootstrap.weights(y, seed=3, n_boot=50)
    assert (w[:, y == 0].sum(1) == 3).all() and (w[:, y == 1].sum(1) == 2).all()
    assert (w == bootstrap.weights(y, seed=3, n_boot=50)).all()


def test_folds_split_by_subject():
    subjects = np.repeat([f"s{i:02d}" for i in range(30)], 3)
    labels = np.repeat(np.arange(30) % 2, 3)
    seen = np.zeros(len(subjects), int)
    for tr, te in models.subject_folds(subjects, labels, seed=0):
        assert not set(subjects[tr]) & set(subjects[te])
        seen += te
    assert (seen == 1).all()


def test_scaler_is_fit_on_training_rows_only():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(40, 3)), np.arange(40) % 2
    f = models.Fitted("LR", {"C": 1}, X, y)
    assert np.allclose(f.scaler.mean_, X.mean(0))
    f.score(X + 10)
    assert np.allclose(f.scaler.mean_, X.mean(0))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
