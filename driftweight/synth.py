"""Synthetic datasets for regime-drift weighting."""

from __future__ import annotations

import numpy as np


def make_regime_drift(n=900, p=8, change=0.35, noise=0.2, seed=0):
    """Old rule first, new rule later.

    The held-out tail follows the new rule. Uniform training mixes obsolete and
    current rows; recency weighting should learn to trust the current regime.
    """
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    beta_old = rng.normal(size=p)
    beta_new = -3.0 * beta_old + rng.normal(0.0, 0.3, p)
    cut = int(change * n)
    y = np.empty(n)
    y[:cut] = X[:cut] @ beta_old
    y[cut:] = X[cut:] @ beta_new
    y += noise * float(y.std()) * rng.standard_normal(n)
    return X, y, {"change": cut}


def make_stationary(n=900, p=8, noise=0.25, seed=0):
    """No drift: one rule generates every row, so recency should not win."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    beta = rng.normal(size=p)
    signal = X @ beta
    y = signal + noise * float(signal.std()) * rng.standard_normal(n)
    return X, y, {}
