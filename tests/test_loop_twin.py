"""The sim twin of both arms (real/loop/twin.py; decision 046): models/rig-cloth/rig.xml's arms following the
executor's planned segments in real time, streaming their pose for the mirror."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from real.loop import twin as T
from training.executor import motion as MO
from training.executor.episode import ARRIVE_MAX_S, ARRIVE_MIN_S


class Sink:
    def __init__(self):
        self.poses = []
        self.lock = threading.Lock()

    def __call__(self, q, t):
        with self.lock:
            self.poses.append((time.monotonic(), t, {k: list(v) for k, v in q.items()}))


def seg(name, a, b, duration, n=20):
    q = {s: np.linspace(a[s], b[s], n) for s in ("left", "right")}
    return MO.Segment(name, q, duration, "minjerk", "open")


def test_the_twin_starts_at_park_and_streams_both_arms_at_100_hz():
    sink = Sink()
    tw = T.Twin(sink)
    tw.start()
    try:
        time.sleep(0.5)
        park = tw.park_q7()
        for s in ("left", "right"):
            assert np.allclose(tw.q7(s), park[s], atol=0.01)
    finally:
        tw.stop()
    n = len(sink.poses)
    assert 35 <= n <= 60, n
    assert set(sink.poses[-1][2]) == {"left", "right"} and len(sink.poses[-1][2]["left"]) == 7


def test_the_twin_follows_a_plan_in_real_time_and_arrives():
    sink = Sink()
    tw = T.Twin(sink)
    tw.start()
    try:
        park = tw.park_q7()
        target = {s: park[s].copy() for s in park}
        target["left"][0] += 0.3
        target["left"][6] = MO.JAW_CLOSED_Q
        prog = [T.Marker("start"), seg("approach", park, target, 0.6), T.Arrive(["left"]), T.Marker("arrived"),
                seg("park", target, park, 0.6)]
        t0 = time.monotonic()
        timeline = tw.run(prog)
        wall = time.monotonic() - t0
    finally:
        tw.stop()
    assert 1.2 + ARRIVE_MIN_S - 0.05 <= wall <= 1.2 + ARRIVE_MAX_S + 0.3, wall
    names = [e["name"] for e in timeline]
    assert names == ["start", "approach", "arrive", "arrived", "park"]
    arr = next(e for e in timeline if e["name"] == "arrive")
    assert ARRIVE_MIN_S - 1e-6 <= arr["sim_s"] <= ARRIVE_MAX_S + 0.01
    # the twin's own sim clock kept up with the wall clock
    assert tw.stats()["rtf_last_program"] > 0.95
    # mid-way it was at the target (the stream carried it)
    lefts = np.array([p[2]["left"][0] for p in sink.poses])
    assert lefts.max() > park["left"][0] + 0.25


def test_an_aborted_program_stops_early_and_holds():
    tw = T.Twin(lambda q, t: None)
    tw.start()
    try:
        park = tw.park_q7()
        far = {s: park[s] + np.r_[0.4, np.zeros(6)] for s in park}
        threading.Timer(0.3, tw.abort).start()
        t0 = time.monotonic()
        timeline = tw.run([seg("approach", park, far, 3.0)])
        assert time.monotonic() - t0 < 1.0
        assert timeline[-1]["aborted"]
    finally:
        tw.stop()


def test_markers_are_seen_by_waiters_with_their_time():
    tw = T.Twin(lambda q, t: None)
    tw.start()
    try:
        park = tw.park_q7()
        got = {}
        th = threading.Thread(target=lambda: got.update(m=tw.wait_marker("mid", timeout_s=5)))
        th.start()
        tw.run([seg("a", park, park, 0.3), T.Marker("mid"), seg("b", park, park, 0.3)])
        th.join(5)
        assert got["m"] is not None and got["m"]["name"] == "mid"
    finally:
        tw.stop()


def test_the_joint_log_is_bounded():
    tw = T.Twin(lambda q, t: None, log_capacity=10)
    tw.start()
    try:
        time.sleep(0.5)
    finally:
        tw.stop()
    log = tw.log_arrays()
    assert len(log["t_mono"]) == 10 and tw.stats()["log_truncated"]


def test_an_abort_before_a_program_starts_is_kept_and_the_program_does_not_run():
    """Review round 1 (suggestion 1): run() used to reset the abort, so an abort that came between the loop's last
    check and the program's start was erased and the whole program ran. The abort is sticky until clear_abort()."""
    tw = T.Twin(lambda q, t: None)
    tw.start()
    try:
        park = tw.park_q7()
        far = {s: park[s] + np.r_[0.4, np.zeros(6)] for s in park}
        tw.abort()
        t0 = time.monotonic()
        timeline = tw.run([T.Marker("m"), seg("approach", park, far, 2.0)])
        assert time.monotonic() - t0 < 0.5
        assert timeline[-1]["aborted"] and timeline[-1]["abort_reason"] == "abort"
        assert all(e["name"] != "approach" for e in timeline)
        time.sleep(0.2)
        assert np.allclose(tw.q7("left"), park["left"], atol=0.01)  # nothing moved
        tw.clear_abort()
        timeline = tw.run([seg("still", park, park, 0.1)])
        assert not timeline[-1].get("aborted")
    finally:
        tw.stop()


def test_a_program_past_its_deadline_is_aborted_with_the_reason():
    tw = T.Twin(lambda q, t: None)
    tw.start()
    try:
        park = tw.park_q7()
        timeline = tw.run([seg("long", park, park, 3.0)], timeout_s=0.3)
        assert timeline[-1]["aborted"] and timeline[-1]["abort_reason"] == "deadline"
        st = tw.stats()
        assert st["wall_s_last_program"] > 0.25 and st["sim_s_last_program"] > 0.2
    finally:
        tw.stop()


def test_a_program_whose_deadline_passes_before_any_item_starts_is_aborted():
    """Review round 2, suggestion 1: on a twin whose thread is not running (dead, or never started) the deadline passes
    before any item starts, and run() used to return an empty timeline that carried no `aborted`, so the loop counted
    the program as complete. The timeline is now one aborted `not_started` entry with the reason."""
    tw = T.Twin(lambda q, t: None)  # not started
    park = tw.park_q7()
    t0 = time.monotonic()
    timeline = tw.run([T.Marker("s0:start"), seg("still", park, park, 0.1)], timeout_s=0.2)
    assert 0.15 < time.monotonic() - t0 < 2.0
    assert [e["name"] for e in timeline] == ["not_started"]
    assert timeline[-1]["aborted"] and timeline[-1]["abort_reason"] == "deadline"


# ---------------------------------------------------------------------------
# Review round 3 (PR #36), suggestion 1: a non-finite or malformed item never runs
# ---------------------------------------------------------------------------


def spoiled(kind, park):
    s = seg("approach", park, park, 0.3)
    q = {k: np.array(v, float) for k, v in s.q.items()}
    d = s.duration
    if kind == "nan_jaw":
        q["left"][0, 6] = np.nan
    elif kind == "inf_joint":
        q["right"][3, 1] = -np.inf
    elif kind == "nan_duration":
        d = float("nan")
    elif kind == "negative_duration":
        d = -1.0
    elif kind == "missing_arm":
        q.pop("left")
    elif kind == "empty":
        q["right"] = q["right"][:0]
    elif kind == "hold_nan":
        return T.Hold(float("nan"))
    elif kind == "arrive_unknown_arm":
        return T.Arrive(["middle"])
    elif kind == "not_an_item":
        return "approach"
    return MO.Segment(s.name, q, d, s.profile, s.jaw)


@pytest.mark.parametrize("kind", ["nan_jaw", "inf_joint", "nan_duration", "negative_duration", "missing_arm", "empty",
                                  "hold_nan", "arrive_unknown_arm", "not_an_item"])
def test_a_program_with_a_non_finite_or_malformed_item_is_refused_before_it_starts(kind):
    """A NaN in a segment's waypoints reaches the twin's ctrl, and MuJoCo's bad-control handling then zeroes all 14
    controls on every step: both arms swing toward the all-zero pose, which the mirror streams to both real arms. A NaN
    duration made run() raise in its wait with the program still set, so the twin thread kept running it. The twin now
    refuses the whole program (ValueError) before any item starts: no marker, no ctrl written, and the next good
    program runs."""
    tw = T.Twin(lambda q, t: None)
    tw.start()
    try:
        park = tw.park_q7()
        heard = []
        tw.marker_listeners.append(heard.append)
        with tw._lock:
            ctrl0 = tw.data.ctrl.copy()
        with pytest.raises(ValueError, match="refused"):
            tw.run([T.Marker("s0:start"), spoiled(kind, park), T.Marker("s0:end")])
        time.sleep(0.2)
        with tw._lock:
            assert tw._program is None
            ctrl = tw.data.ctrl.copy()
        assert np.isfinite(ctrl).all() and np.array_equal(ctrl, ctrl0)
        assert not heard
        for s in ("left", "right"):
            assert np.allclose(tw.q7(s), park[s], atol=0.01)
        timeline = tw.run([T.Marker("next"), seg("still", park, park, 0.1)])
        assert [e["name"] for e in timeline] == ["next", "still"] and not timeline[-1].get("aborted")
    finally:
        tw.stop()


def test_a_non_finite_deadline_is_refused():
    tw = T.Twin(lambda q, t: None)
    park = tw.park_q7()
    with pytest.raises(ValueError, match="refused"):
        tw.run([seg("still", park, park, 0.1)], timeout_s=float("nan"))
    assert tw._program is None
