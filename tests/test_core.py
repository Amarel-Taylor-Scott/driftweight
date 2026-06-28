import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from driftweight import pearson, recency_weights, weighted_ridge, held_out  # noqa: E402
from driftweight.synth import make_regime_drift, make_stationary  # noqa: E402


def test_weighted_ridge_ols_baseline():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((120, 4))
    beta = np.array([1.0, -2.0, 0.5, 3.0])
    y = X @ beta
    pred = weighted_ridge(X[:90], y[:90], X[90:], lam=1e-6)
    assert pearson(pred, y[90:]) > 0.999


def test_recency_weights_are_positive_mean_one_and_recent_heavy():
    for mode in ("uniform", "linear", "exp", "tail", "steep"):
        w = recency_weights(100, mode)
        assert np.all(w > 0)
        assert abs(float(w.mean()) - 1.0) < 1e-9
    assert recency_weights(100, "steep")[-10:].mean() > recency_weights(100, "steep")[:10].mean()


def test_regime_drift_beats_null():
    X, y, _ = make_regime_drift(seed=0)
    r = held_out(X, y, n_null=200, seed=0)
    assert r["best_mode"] in {"tail", "steep"}
    assert r["lift"] > 0.01, r
    assert r["beats_null"], r


def test_stationary_control_does_not_beat_null():
    X, y, _ = make_stationary(seed=0)
    r = held_out(X, y, n_null=200, seed=0)
    assert r["lift"] < 0.01, r
    assert not r["beats_null"], r


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print("\n%d passed" % len(fns))
