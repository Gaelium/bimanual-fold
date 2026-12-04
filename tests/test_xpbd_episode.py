"""XPBD episode driver (decision 030): the keyframes reproduce flex's fold motion; chunks keep the step boundaries."""

import numpy as np
import pytest

from training.kinematics import grasp as kgrasp
from training.cloth.grasp import GraspNoise, draw_grasp
from training.cloth.scripted_fold import FoldMotion, _min_jerk, path_point
from training.cloth.xpbd_episode import (MAX_KEYS_CARRY, MAX_KEYS_DESCEND, MAX_KEYS_RISE, XpbdConfig, keys_in, step_timeline,
                                         tcp_quat)

DT = 1.0 / 60.0


def motion(carry_s=2.3, arc=None, lift=0.05) -> FoldMotion:
    rot = {g: kgrasp.top_down(y) for g, y in (("left", 0.3), ("right", -1.2))}
    pick = {"left": np.array([-0.2, 0.1, 0.011]), "right": np.array([0.1, -0.2, 0.011])}
    place = {"left": np.array([0.1, 0.1, 0.021]), "right": np.array([0.0, -0.2, 0.021])}
    return FoldMotion("left_side", rot, {"left": 0.3, "right": -1.2}, {g: p + [0, 0, 0.04] for g, p in pick.items()}, pick, place,
                      {g: p + [0, 0, 0.04] for g, p in place.items()}, 0.27, 0.2, carry_s, 0.15, 0.3, 0.5, arc, lift)


@pytest.mark.parametrize("carry_s,arc", [(2.3, None), (0.2, None), (9.0, 0.4)])
def test_timeline_follows_flex_paths_on_step_boundaries(carry_s, arc):
    mo = motion(carry_s, arc)
    tl = step_timeline(mo, DT)
    ps = tl.phase_start
    n = {k: max(1, round(getattr(mo, k + "_s") / DT)) for k in ("descend", "close", "carry", "release", "rise", "settle")}
    assert ps["close"] == n["descend"] and ps["carry"] == ps["close"] + n["close"]
    assert tl.n_steps == sum(n.values())
    for g, ks in tl.keyframes.items():
        t = np.array([k["t"] for k in ks])
        assert (np.diff(t) > 0).all() and len(ks) <= 1 + MAX_KEYS_DESCEND + 1 + MAX_KEYS_CARRY + 1 + MAX_KEYS_RISE <= 256
        steps = t / DT
        assert np.allclose(steps, np.round(steps))
        assert all(k["quat"] == tcp_quat(mo.rot[g]) for k in ks)
        for k in ks:
            i = round(k["t"] / DT)
            if ps["carry"] < i <= ps["release"]:
                s = float(_min_jerk((i - ps["carry"]) / n["carry"]))
                assert k["gripper"] == "closed"
                assert np.allclose(k["pos"], path_point(mo.pick[g], mo.place[g], s, mo.lift, mo.arc), atol=1e-12)
        # one close (open -> closed over the close phase) and one release (closed -> open from the carry's end)
        states = [k["gripper"] for k in ks]
        i_close = states.index("closed")
        assert round(ks[i_close - 1]["t"] / DT) == ps["close"] and round(ks[i_close]["t"] / DT) == ps["carry"]
        i_open = len(states) - states[::-1].index("closed")
        assert round(ks[i_open - 1]["t"] / DT) == ps["release"] and round(ks[i_open]["t"] / DT) == ps["rise"]
        assert np.allclose(ks[i_open]["pos"], mo.place[g]) and np.allclose(ks[-1]["pos"], mo.up[g])


def test_keys_in_rebases_a_chunk():
    tl = step_timeline(motion(), DT)
    ks = tl.keyframes["left"]
    lo, hi = 20, 40
    sub = keys_in(ks, lo, hi, DT)
    want = [k for k in ks if lo < round(k["t"] / DT) <= hi]
    assert len(sub) == len(want)
    for a, b in zip(sub, want):
        assert round(a["t"] / DT) == round(b["t"] / DT) - lo and a["pos"] == b["pos"] and a["gripper"] == b["gripper"]


def test_draw_grasp_uses_three_uniforms_per_close():
    rng_a, rng_b = np.random.default_rng(5), np.random.default_rng(5)
    noise = GraspNoise(p_miss=0.5, p_slip=0.5)
    d = draw_grasp(rng_a, noise)
    u = rng_b.uniform(size=3)
    assert d.missed == (u[0] < 0.5) and (d.slip_at is None) == (u[1] >= 0.5)
    if d.slip_at is not None:
        assert d.slip_at == pytest.approx(u[2])
    assert rng_a.uniform() == rng_b.uniform()


def test_config_fields_match_the_protocol():
    cfg = XpbdConfig()
    assert set(cfg.open_fields()) == {"dt", "substeps", "detectEvery", "vtCapacity", "eeCapacity"}
    r = cfg.reset_fields()
    assert set(r["material"]) == {"arealDensity", "bendingRigidity", "stretchCompliance", "damping"}
    assert r["table"]["height"] == 0.0 and r["self"]["thickness"] == 0.0015
    assert XpbdConfig(self_contact=False).reset_fields()["self"] is False


def _server_path(p0, keys, n):
    """xpbd-serve's floating-gripper motion over one command, at step boundaries 1..n (XPBD-SERVE.md "Keyframes"):
    a first keyframe at t = 0 replaces the start, the gripper moves linearly between keyframes and holds after the last."""
    pts = [(0, np.asarray(p0, float))]
    for k in keys:
        i = round(k["t"] / DT)
        if i == 0:
            pts = [(0, np.asarray(k["pos"], float))]
        else:
            pts.append((i, np.asarray(k["pos"], float)))
    out = []
    for s in range(1, n + 1):
        j = max(j for j, (i, _) in enumerate(pts) if i <= s)
        if j + 1 < len(pts):
            (ia, a), (ib, b) = pts[j], pts[j + 1]
            out.append(a + (s - ia) / (ib - ia) * (b - a))
        else:
            out.append(pts[j][1])
    return np.array(out)


def test_chunked_keyframes_give_the_one_command_motion():
    # the frame log splits a fold step into 2-step commands; a 9 s carry has more steps than keyframes (one per 3 steps),
    # so a chunk can hold no keyframe of its own. 20261204-001521-B-xpbd-render's seed 1043 left the one-command run
    # (20261203-234816-B-xpbd-grid) in the second fold: its grippers stood still through such chunks.
    tl = step_timeline(motion(9.0, 0.4), DT)
    for g, ks in tl.keyframes.items():
        assert len(ks) < tl.n_steps // 2  # sparse
        prev_end = np.asarray(ks[0]["pos"]) + [0.3, -0.1, 0.05]  # where the previous fold step left the gripper
        whole = _server_path(prev_end, ks, tl.n_steps)
        cur, got, lo = prev_end, [], 0
        while lo < tl.n_steps:
            hi = min(tl.n_steps, lo + 2)
            while any(a <= hi < b for a, b in tl.close_segments):
                hi += 1
            sub = keys_in(ks, lo, hi, DT)
            for k in sub:
                i = round(k["t"] / DT) + lo
                seg = [(a, b) for a, b in zip(ks, ks[1:]) if round(a["t"] / DT) <= i <= round(b["t"] / DT)]
                assert all(k["gripper"] in (a["gripper"], b["gripper"]) for a, b in seg)
            part = _server_path(cur, sub, hi - lo)
            got.append(part)
            cur, lo = part[-1], hi
        assert np.allclose(np.vstack(got), whole, atol=1e-12)


def test_candidate_capacities_are_the_servers():
    # xpbd-serve refuses capacities outside 1-64 (robot-sim src/clothXpbd/batch.ts XPBD_LIMITS.maxCandidates)
    XpbdConfig(vt_capacity=64, ee_capacity=64).validate()
    for bad in (0, 65):
        with pytest.raises(ValueError):
            XpbdConfig(vt_capacity=bad).validate()
        with pytest.raises(ValueError):
            XpbdConfig(ee_capacity=bad).validate()
