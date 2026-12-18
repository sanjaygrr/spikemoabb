import numpy as np
import pytest

from spikemoabb import SNNClassifier


def _toy(n=40, ch=4, t=64, seed=0):
    """Two classes that differ in which channel carries a 10-cycle oscillation."""
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 0.3, (n, ch, t)).astype(np.float32)
    y = np.array(["left", "right"] * (n // 2))
    wave = np.sin(np.linspace(0, 20 * np.pi, t))
    X[y == "left", 0] += 2 * wave
    X[y == "right", 1] += 2 * wave
    return X, y


@pytest.mark.parametrize("spatial", ["csp", "learned"])
def test_learns_toy_problem(spatial):
    X, y = _toy()
    clf = SNNClassifier(spatial=spatial, epochs=30, n_filters=2 if spatial == "csp" else 8).fit(X, y)
    assert set(clf.predict(X)) <= {"left", "right"}
    assert (clf.predict(X) == y).mean() >= 0.9
    proba = clf.predict_proba(X)
    assert proba.shape == (len(y), 2) and np.allclose(proba.sum(1), 1, atol=1e-5)
    assert clf.last_stats_["spikes_per_trial"] > 0


def test_sklearn_clone():
    from sklearn.base import clone

    clf = clone(SNNClassifier(n_filters=4))
    assert clf.get_params()["n_filters"] == 4
