"""The executor's grasp check and check-and-retry decision (decision 033).

Interface. After every close the executor calls `GraspCheck.check(features,
kind)` and gets a `CheckResult`: the class (EMPTY, ONE sheet, SEVERAL sheets),
a confidence (the winning class's posterior) and the three posteriors. The
features come from `SignalModel.features(reading, tare, params)`: readings
and the executor's own tare reading only, never simulator state.

Classifier. k nearest neighbours on standardised features, one classifier per
grasp kind, as Tirumala et al. 2022 did for ReSkin (k = 10, features scaled to
zero mean and unit variance). Posteriors are the neighbours' class fractions.
Calibration data come from training-range seeds only. Neighbours are the k
smallest squared Euclidean distances, computed from the differences (so equal
calibration rows give bitwise equal distances); ties go to the earlier
calibration row, in the order the rows were passed to `fit` (a stable sort).
Quantized readings (encoder ticks, load steps) tie often, and an unstable
partial sort would let the tie order move a result.

Policy. `decide` turns a result into an action, following Tirumala et al.'s
height adjustment (grasped too many layers -> grasp higher; too few -> lower;
up to a fixed number of attempts):

- EMPTY, confident            -> RETRY_LOWER (2 mm deeper), or REOBSERVE when out of retries
- expected ONE, got SEVERAL   -> RETRY_HIGHER
- expected SEVERAL, got ONE   -> RETRY_LOWER
- anything else, or the confidence below tau -> ACCEPT
- out of retries              -> ACCEPT (the plan continues with what it holds)

`after_lift` is the post-lift check: a confident EMPTY means the cloth
slipped, and the executor re-observes and re-plans.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass

import numpy as np

from training.sensors.state import GRASP_KINDS, GraspClass

KNN_K = 25
MAX_CALIBRATION = 20_000          # per kind; bounds the distance matrices
DIFF_BYTES = 32 * 2 ** 20         # (queries, calibration rows, features) float64 differences per chunk


@dataclass(frozen=True)
class CheckResult:
    cls: GraspClass
    confidence: float
    posterior: tuple[float, float, float]


class GraspCheck:
    """kNN grasp-check classifier for one option (one feature layout)."""

    def __init__(self, k: int = KNN_K):
        if k < 1:
            raise ValueError("k must be positive")
        self.k = k
        self._fit: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    def fit(self, kind: str, X: np.ndarray, y: np.ndarray) -> "GraspCheck":
        if kind not in GRASP_KINDS:
            raise ValueError(f"unknown grasp kind {kind!r}")
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        if X.ndim != 2 or len(X) != len(y) or len(X) < self.k:
            raise ValueError("need a 2-D feature array with at least k rows and one label per row")
        if len(X) > MAX_CALIBRATION:
            raise ValueError(f"at most {MAX_CALIBRATION} calibration rows per kind")
        if not np.all(np.isfinite(X)):
            raise ValueError("calibration features must be finite")
        mu = X.mean(axis=0)
        sd = X.std(axis=0)
        sd = np.where(sd > 0, sd, 1.0)
        self._fit[kind] = ((X - mu) / sd, y, mu, sd)
        return self

    def posterior(self, kind: str, X: np.ndarray) -> np.ndarray:
        """(n, 3) class fractions among the k nearest calibration rows."""
        Z, y, mu, sd = self._fit[kind]
        X = (np.atleast_2d(np.asarray(X, dtype=float)) - mu) / sd
        out = np.empty((len(X), 3))
        k = min(self.k, len(Z))
        chunk = max(1, DIFF_BYTES // (8 * Z.size))
        for i in range(0, len(X), chunk):
            q = X[i:i + chunk]
            d2 = ((q[:, None, :] - Z[None, :, :]) ** 2).sum(axis=2)
            nn = np.argsort(d2, axis=1, kind="stable")[:, :k]   # ties: the earlier calibration row
            lab = y[nn]
            for c in range(3):
                out[i:i + chunk, c] = (lab == c).mean(axis=1)
        return out

    def check(self, features: np.ndarray, kind: str) -> CheckResult:
        post = self.posterior(kind, features)[0]
        c = int(np.argmax(post))
        return CheckResult(GraspClass(c), float(post[c]), (float(post[0]), float(post[1]), float(post[2])))

    def classify(self, kind: str, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Batch form: (classes, confidences)."""
        post = self.posterior(kind, X)
        c = np.argmax(post, axis=1)
        return c, post[np.arange(len(c)), c]


class Expect(enum.Enum):
    ONE = "one"          # the top sheet only (the usual fold grasp)
    SEVERAL = "several"  # a folded bundle
    ANY = "any"          # anything held is fine


class Action(enum.Enum):
    ACCEPT = "accept"
    RETRY_LOWER = "retry_lower"      # release, go step_mm deeper, close again
    RETRY_HIGHER = "retry_higher"    # release, go step_mm shallower, close again
    REOBSERVE = "reobserve"          # release (if holding), re-observe and re-plan


@dataclass(frozen=True)
class RetryPolicy:
    expect: Expect
    tau: float = 0.8                 # act on a check only at or above this confidence
    max_retries: int = 2
    step_mm: float = 2.0             # Tirumala et al. collected grasps within +-2 mm of a height

    def __post_init__(self) -> None:
        if not (0.0 <= self.tau <= 1.0 and self.max_retries >= 0 and self.step_mm > 0):
            raise ValueError("tau in [0, 1], max_retries >= 0, step_mm > 0")


TAU_GRID = (0.5, 0.6, 0.7, 0.8, 0.9)   # the fixed grid tau is tuned on (training-range seeds only)


def decide(result: CheckResult, policy: RetryPolicy, retries_used: int) -> Action:
    """The action after a close-time check."""
    if result.confidence < policy.tau:
        return Action.ACCEPT
    out_of_retries = retries_used >= policy.max_retries
    if result.cls == GraspClass.EMPTY:
        return Action.REOBSERVE if out_of_retries else Action.RETRY_LOWER
    if out_of_retries:
        return Action.ACCEPT
    if policy.expect == Expect.ONE and result.cls == GraspClass.SEVERAL:
        return Action.RETRY_HIGHER
    if policy.expect == Expect.SEVERAL and result.cls == GraspClass.ONE:
        return Action.RETRY_LOWER
    return Action.ACCEPT


def after_lift(result: CheckResult, policy: RetryPolicy) -> Action:
    """The post-lift check: a confident EMPTY means the cloth slipped out."""
    if result.cls == GraspClass.EMPTY and result.confidence >= policy.tau:
        return Action.REOBSERVE
    return Action.ACCEPT
