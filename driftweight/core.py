"""Numeric core: Pearson correlation and mean-1 sample-weighted ridge."""

from __future__ import annotations

import numpy as np


def pearson(a, b) -> float:
    a = np.asarray(a, float).ravel()
    b = np.asarray(b, float).ravel()
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt(float(a @ a) * float(b @ b))
    return float(a @ b / d) if d > 0 else 0.0


def weighted_ridge(Xtr, ytr, Xev, sw=None, lam=1.0):
    """Fit sample-weighted ridge on ``Xtr, ytr`` and predict ``Xev``.

    ``sw`` is normalized to mean 1, so weights change row emphasis without
    changing the overall regularization scale.
    """
    Xtr = np.asarray(Xtr, float)
    ytr = np.asarray(ytr, float).ravel()
    Xev = np.asarray(Xev, float)
    n, p = Xtr.shape
    w = np.ones(n) if sw is None else np.asarray(sw, float).ravel()
    w = np.maximum(w, 1e-12)
    w = w / w.mean()
    sw_sum = w.sum()
    mu = (Xtr * w[:, None]).sum(axis=0) / sw_sum
    ybar = float((ytr * w).sum() / sw_sum)
    Xc = Xtr - mu
    A = Xc.T @ (Xc * w[:, None])
    b = Xc.T @ (w * (ytr - ybar))
    beta = np.linalg.solve(A + lam * np.eye(p), b)
    return (Xev - mu) @ beta + ybar
