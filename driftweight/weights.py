"""Recency curves used by driftweight."""

from __future__ import annotations

import numpy as np


def normalize(w):
    w = np.maximum(np.asarray(w, float).ravel(), 1e-12)
    m = float(w.mean())
    return w / m if m > 0 else np.ones_like(w)


def recency_weights(n, mode="steep"):
    """Mean-1 weights over ``n`` time-ordered rows.

    Higher weights land on later rows. ``uniform`` is included as a selectable
    honest no-op.
    """
    t = np.linspace(0.0, 1.0, int(n))
    if mode == "uniform":
        w = np.ones(int(n))
    elif mode == "linear":
        w = 0.2 + 1.8 * t
    elif mode == "exp":
        w = np.exp(4.0 * (t - 1.0))
    elif mode == "tail":
        w = np.where(t > 0.45, 3.0, 0.15)
    elif mode == "steep":
        w = np.exp(7.0 * (t - 1.0))
    else:
        raise ValueError("unknown recency mode %r" % mode)
    return normalize(w)


MODES = ("uniform", "linear", "exp", "tail", "steep")
