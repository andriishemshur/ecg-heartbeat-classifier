import numpy as np
import pytest

from ecg.classify import FEATURES, normalise_past
from ecg.reliability import curve, ece, fit_temperature, soften


def test_past_normalisation_ignores_later_beats():
    X = np.random.default_rng(0).normal(5, 1, (60, len(FEATURES)))
    changed = X.copy()
    changed[40:] *= 3
    a, b = normalise_past(X, 32), normalise_past(changed, 32)
    assert np.array_equal(a[:40], b[:40])
    assert not np.allclose(a[40:], b[40:])


def test_temperature_undoes_overconfidence_and_keeps_the_class():
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(3), 20000)
    y = np.array([rng.choice(3, p=row) for row in p])
    sharp = soften(p, 0.5)  # overconfident by a known factor
    t = fit_temperature(sharp, y, np.arange(3))
    fixed = soften(sharp, t)
    assert t == pytest.approx(2, abs=0.1)
    assert np.array_equal(fixed.argmax(1), sharp.argmax(1))
    right = p.argmax(1) == y
    assert ece(fixed.max(1), right) < 0.02 < ece(sharp.max(1), right)


def test_curve_refers_least_confident_first():
    referred, err = curve(np.array([0.9, 0.5, 0.8, 0.7]), np.array([True, False, True, True]))
    assert referred.tolist() == [0.75, 0.5, 0.25, 0.0]
    assert err.tolist() == [0, 0, 0, 0.25]
