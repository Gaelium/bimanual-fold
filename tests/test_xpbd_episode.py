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
