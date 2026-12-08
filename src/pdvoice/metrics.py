"""Subject-weighted metrics, written so that point estimates and bootstrap share one path.

An Evaluation holds one row per subject. Every metric is a function of subject weights:
all ones gives the point estimate, resampling counts give a bootstrap replicate.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

METRICS = ("auroc_rec", "auroc_subj", "sensitivity", "specificity", "discordance",
           "wsd", "nwsd")


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    pos, neg = s[y == 1], s[y == 0]
    d = pos[:, None] - neg[None, :]
    return float(((d > 0) + 0.5 * (d == 0)).mean())


def pair_discordance(pred: np.ndarray, visit: np.ndarray) -> float:
    """Share of within-visit recording pairs with different decisions (NaN if no pair)."""
    n_pairs = n_diff = 0
    for v in np.unique(visit):
        p = pred[visit == v]
        n, k = len(p), int(p.sum())
        n_pairs += n * (n - 1) // 2
        n_diff += k * (n - k)
    return n_diff / n_pairs if n_pairs else np.nan


def within_sd(score: np.ndarray, visit: np.ndarray) -> float:
    """SD of the scores inside each visit, averaged over visits with 2+ recordings."""
    sds = [np.std(score[visit == v], ddof=1) for v in np.unique(visit) if (visit == v).sum() > 1]
    return float(np.mean(sds)) if sds else np.nan


@dataclass
class Evaluation:
    subjects: np.ndarray
    label: np.ndarray        # per subject
    correct: np.ndarray      # share of the subject's recordings judged correctly
    discord: np.ndarray
    wsd: np.ndarray
    nwsd: np.ndarray
    wins_rec: np.ndarray     # (PD subjects x HC subjects) recording-pair wins, ties 0.5
    wins_subj: np.ndarray    # same for subject-mean scores
    n_rec: np.ndarray        # recordings per subject

    def metrics(self, w: np.ndarray | None = None) -> dict:
        """w: (replicates x subjects) weights. Returns arrays of length replicates."""
        w = np.ones((1, len(self.label))) if w is None else np.atleast_2d(w)
        pos, neg = self.label == 1, self.label == 0
        wp, wn = w[:, pos], w[:, neg]

        def mean(x, mask):
            m = mask & ~np.isnan(x)
            den = w[:, m].sum(axis=1)
            return (w[:, m] @ x[m]) / den

        everyone = np.ones(len(self.label), bool)
        rp, rn = wp * self.n_rec[pos], wn * self.n_rec[neg]
        return {
            "auroc_rec": ((wp @ self.wins_rec) * wn).sum(1) / (rp.sum(1) * rn.sum(1)),
            "auroc_subj": ((wp @ self.wins_subj) * wn).sum(1) / (wp.sum(1) * wn.sum(1)),
            "sensitivity": mean(self.correct, pos),
            "specificity": mean(self.correct, neg),
            "discordance": mean(self.discord, everyone),
            "wsd": mean(self.wsd, everyone),
            "nwsd": mean(self.nwsd, everyone),
        }


def evaluate(df: pd.DataFrame, score: np.ndarray, threshold: float, sd_ref: float) -> Evaluation:
    """df has subject, visit, label per recording; score is aligned with its rows."""
    t = df[["subject", "visit", "label"]].reset_index(drop=True).copy()
    t["score"] = score
    t["pred"] = (t.score > threshold).astype(int)
    rows, rec_scores = [], []
    for subj, g in t.groupby("subject", sort=True):
        y = int(g.label.iloc[0])
        wsd = within_sd(g.score.to_numpy(), g.visit.to_numpy())
        rows.append((subj, y, (g.pred == y).mean(),
                     pair_discordance(g.pred.to_numpy(), g.visit.to_numpy()),
                     wsd, wsd / sd_ref, g.score.mean(), len(g)))
        rec_scores.append(g.score.to_numpy())
    subj, label, correct, discord, wsd, nwsd, mean_score, n_rec = map(np.array, zip(*rows))
    pos, neg = np.flatnonzero(label == 1), np.flatnonzero(label == 0)

    def wins(a, b):
        d = np.subtract.outer(a, b)
        return (d > 0).sum() + 0.5 * (d == 0).sum()

    wins_rec = np.array([[wins(rec_scores[i], rec_scores[j]) for j in neg] for i in pos], float)
    wins_subj = np.array([[wins(mean_score[i:i + 1], mean_score[j:j + 1]) for j in neg]
                          for i in pos], float)
    return Evaluation(subj, label, correct.astype(float), discord.astype(float),
                      wsd.astype(float), nwsd.astype(float), wins_rec, wins_subj,
                      n_rec.astype(float))


def average(evals: list[Evaluation]) -> Evaluation:
    """Average the per-subject quantities over CV repeats (same subjects in each)."""
    first = evals[0]
    assert all((e.subjects == first.subjects).all() for e in evals)
    fields = ("correct", "discord", "wsd", "nwsd", "wins_rec", "wins_subj")
    return Evaluation(first.subjects, first.label, n_rec=first.n_rec,
                      **{f: np.mean([getattr(e, f) for e in evals], axis=0) for f in fields})
