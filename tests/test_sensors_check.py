"""The executor's grasp-check interface and check-and-retry decisions (training/sensors/check.py)."""

from __future__ import annotations

import numpy as np
import pytest

from training.sensors import check
from training.sensors.check import Action, CheckResult, Expect, GraspCheck, RetryPolicy, after_lift, decide
from training.sensors.state import GraspClass


def separable(n=90, seed=0):
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 3
    X = np.column_stack([y * 10.0 + rng.normal(0, 0.5, n), y * 5.0 + rng.normal(0, 0.25, n)])
    return X, y


def test_knn_separates_separable_classes_and_reports_posteriors():
    X, y = separable()
    chk = GraspCheck(k=5).fit("scoop", X, y)
    Xt, yt = separable(seed=1)
    pred, conf = chk.classify("scoop", Xt)
    assert np.all(pred == yt) and np.all(conf == 1.0)
    r = chk.check(np.array([10.2, 5.1]), "scoop")
    assert r.cls == GraspClass.ONE and r.confidence == 1.0 and sum(r.posterior) == pytest.approx(1.0)


def test_posteriors_are_neighbour_fractions_and_deterministic():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(300, 3))
    y = rng.integers(0, 3, size=300)
    chk = GraspCheck().fit("top_down", X, y)
    q = rng.normal(size=(50, 3))
    a = chk.posterior("top_down", q)
    np.testing.assert_array_equal(a, chk.posterior("top_down", q))
    np.testing.assert_allclose(a.sum(axis=1), 1.0)
    assert np.all(np.isclose(a * check.KNN_K, np.round(a * check.KNN_K)))


def test_distance_ties_go_to_the_earlier_calibration_row():
    """Decision 033's protocol: neighbours ordered by distance, then by calibration row (stable)."""
    X = np.array([[1.0], [1.0], [1.0], [0.0], [2.0], [5.0]])     # three equal rows, then two rows at equal distance
    y = np.array([2, 0, 1, 1, 0, 2])
    chk = GraspCheck(k=1).fit("scoop", X, y)
    assert chk.check(np.array([1.0]), "scoop").cls == GraspClass.SEVERAL      # row 0 of the three equal rows
    chk2 = GraspCheck(k=2).fit("scoop", X, y)
    np.testing.assert_allclose(chk2.posterior("scoop", np.array([[1.0]]))[0], [0.5, 0.0, 0.5])   # rows 0 and 1
    chk4 = GraspCheck(k=4).fit("scoop", X, y)
    # rows 0-2 (distance 0), then row 3 before row 4 (both at distance 1): labels 2, 0, 1, 1
    np.testing.assert_allclose(chk4.posterior("scoop", np.array([[1.0]]))[0], [0.25, 0.5, 0.25])
    # the same rows in another order give another (equally valid) answer: the order is part of the protocol
    perm = np.array([1, 0, 2, 4, 3, 5])
    chk5 = GraspCheck(k=1).fit("scoop", X[perm], y[perm])
    assert chk5.check(np.array([1.0]), "scoop").cls == GraspClass.EMPTY


def test_chunking_does_not_change_posteriors(monkeypatch):
    rng = np.random.default_rng(4)
    X = np.round(rng.normal(size=(400, 2)), 1)          # quantized: many ties
    y = rng.integers(0, 3, size=400)
    q = np.round(rng.normal(size=(97, 2)), 1)
    chk = GraspCheck().fit("scoop", X, y)
    a = chk.posterior("scoop", q)
    monkeypatch.setattr(check, "DIFF_BYTES", 8 * X.size * 3)    # three queries per chunk
    np.testing.assert_array_equal(chk.posterior("scoop", q), a)


def test_kinds_are_calibrated_separately():
    X, y = separable()
    chk = GraspCheck(k=5).fit("scoop", X, y)
    with pytest.raises(KeyError):
        chk.check(X[0], "top_down")
    with pytest.raises(ValueError):
        chk.fit("sideways", X, y)


def test_calibration_inputs_are_checked():
    X, y = separable()
    with pytest.raises(ValueError):
        GraspCheck(k=5).fit("scoop", X[:3], y[:3])
    bad = X.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        GraspCheck(k=5).fit("scoop", bad, y)
    with pytest.raises(ValueError):
        GraspCheck(k=5).fit("scoop", np.zeros((check.MAX_CALIBRATION + 1, 1)), np.zeros(check.MAX_CALIBRATION + 1))


def r(cls, conf=0.95):
    return CheckResult(cls, conf, (0.0, 0.0, 0.0))


@pytest.mark.parametrize("expect,cls,used,action", [
    (Expect.ONE, GraspClass.EMPTY, 0, Action.RETRY_LOWER),
    (Expect.ONE, GraspClass.EMPTY, 2, Action.REOBSERVE),
    (Expect.ONE, GraspClass.ONE, 0, Action.ACCEPT),
    (Expect.ONE, GraspClass.SEVERAL, 0, Action.RETRY_HIGHER),
    (Expect.ONE, GraspClass.SEVERAL, 2, Action.ACCEPT),
    (Expect.SEVERAL, GraspClass.ONE, 1, Action.RETRY_LOWER),
    (Expect.SEVERAL, GraspClass.SEVERAL, 0, Action.ACCEPT),
    (Expect.ANY, GraspClass.ONE, 0, Action.ACCEPT),
    (Expect.ANY, GraspClass.SEVERAL, 0, Action.ACCEPT),
    (Expect.ANY, GraspClass.EMPTY, 1, Action.RETRY_LOWER),
])
def test_decide(expect, cls, used, action):
    assert decide(r(cls), RetryPolicy(expect), used) == action


def test_unconfident_checks_are_accepted():
    pol = RetryPolicy(Expect.ONE, tau=0.8)
    assert decide(r(GraspClass.SEVERAL, 0.79), pol, 0) == Action.ACCEPT
    assert decide(r(GraspClass.EMPTY, 0.5), pol, 0) == Action.ACCEPT
    assert decide(r(GraspClass.SEVERAL, 0.8), pol, 0) == Action.RETRY_HIGHER


def test_after_lift_reobserves_on_a_confident_empty():
    pol = RetryPolicy(Expect.ONE, tau=0.8)
    assert after_lift(r(GraspClass.EMPTY), pol) == Action.REOBSERVE
    assert after_lift(r(GraspClass.EMPTY, 0.6), pol) == Action.ACCEPT
    assert after_lift(r(GraspClass.ONE), pol) == Action.ACCEPT


def test_policy_defaults_and_grid():
    pol = RetryPolicy(Expect.ONE)
    assert pol.max_retries == 2 and pol.step_mm == 2.0 and pol.tau in check.TAU_GRID
    assert list(check.TAU_GRID) == sorted(check.TAU_GRID) and 0 < min(check.TAU_GRID) and max(check.TAU_GRID) <= 1
    with pytest.raises(ValueError):
        RetryPolicy(Expect.ONE, tau=1.5)
