"""Subject-level bootstrap, stratified by diagnosis. The fitted model is held fixed."""
from __future__ import annotations

import numpy as np

from .metrics import Evaluation, METRICS

N_BOOT = 2000


def weights(label: np.ndarray, seed: int, n_boot: int = N_BOOT) -> np.ndarray:
    """Resampling counts per subject. Same labels and seed give the same draws (pairing)."""
    rng = np.random.default_rng(seed)
    w = np.zeros((n_boot, len(label)))
    for y in (0, 1):
        idx = np.flatnonzero(label == y)
        w[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=n_boot)
    return w


def interval(x: np.ndarray) -> tuple[float, float]:
    lo, hi = np.nanpercentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def summary(ev: Evaluation, seed: int) -> list[dict]:
    point, boot = ev.metrics(), ev.metrics(weights(ev.label, seed))
    return [{"metric": m, "value": float(point[m][0]),
             "ci_low": interval(boot[m])[0], "ci_high": interval(boot[m])[1]} for m in METRICS]


def difference(a: Evaluation, b: Evaluation, seed_a: int, seed_b: int, paired: bool) -> list[dict]:
    """b minus a. paired=True: same subjects, same draws. Otherwise independent draws."""
    if paired:
        assert (a.subjects == b.subjects).all()
        seed_b = seed_a
    pa, pb = a.metrics(), b.metrics()
    ba, bb = a.metrics(weights(a.label, seed_a)), b.metrics(weights(b.label, seed_b))
    out = []
    for m in METRICS:
        lo, hi = interval(bb[m] - ba[m])
        out.append({"metric": m, "diff": float(pb[m][0] - pa[m][0]), "ci_low": lo, "ci_high": hi})
    return out
