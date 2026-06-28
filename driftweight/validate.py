"""Held-out + null validation for recency weighting under drift."""

from __future__ import annotations

import numpy as np

from .core import pearson, weighted_ridge
from .weights import MODES, recency_weights


def held_out(X, y, *, low_frac=0.6, select_frac=0.7, n_null=200, lam=2.0,
             seed=0) -> dict:
    """Select a recency curve on LOW only, then validate on untouched HIGH.

    The null permutes the selected weights across LOW rows. A win therefore
    requires the *placement* of high weights on recent rows to matter, not merely
    a spread of weights.
    """
    X = np.asarray(X, float)
    y = np.asarray(y, float).ravel()
    n = len(y)
    cut = max(4, int(n * low_frac))
    split = max(2, int(cut * select_frac))
    Xl, yl, Xh, yh = X[:cut], y[:cut], X[cut:], y[cut:]

    best = None
    for mode in MODES:
        w = recency_weights(cut, mode)
        pred = weighted_ridge(Xl[:split], yl[:split], Xl[split:],
                              sw=w[:split], lam=lam)
        score = pearson(pred, yl[split:])
        if best is None or score > best[0]:
            best = (score, mode, w)
    _, mode, w = best

    learned = pearson(weighted_ridge(Xl, yl, Xh, sw=w, lam=lam), yh)
    uniform = pearson(weighted_ridge(Xl, yl, Xh, lam=lam), yh)

    rng = np.random.default_rng(seed)
    nulls = np.empty(n_null)
    for i in range(n_null):
        nulls[i] = pearson(
            weighted_ridge(Xl, yl, Xh, sw=w[rng.permutation(cut)], lam=lam), yh
        )
    p95 = float(np.quantile(nulls, 0.95))

    return {
        "learned": learned, "uniform": uniform, "lift": learned - uniform,
        "null_p95": p95, "null_mean": float(nulls.mean()),
        "null_p": float((nulls >= learned).mean()),
        "beats_null": bool(learned > p95 and (learned - uniform) > 0.005),
        "best_mode": mode, "weights": w,
    }
