"""real.calibration.session on synthetic Calibrate sessions (touch logs as capture.py writes them; decision 035).

Arms with known zeroing errors (pan included) and bases off nominal; the grid and shared steps must find
offsets, pan corrections and base errors, and the profiles they write must put the touch point where it is.
The camera step runs on rendered images in test_calib_render.py.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from real.calibration import charuco as ch
from real.calibration import frames as fr
from real.calibration import session as se
from real.calibration import shared
from real.calibration.arm import ArmKinematics, nominal_base_poses
from real.calibration.capture import load_touches
from real.calibration.servo_log import mapping_from_profile, ticks_to_rad
from real.calibration.synthetic import make_session

OFFSETS = {"left": np.radians([1.5, 1.5, -2.0, 2.5, -3.0, 2.0]), "right": np.radians([-2.0, -1.0, 1.5, -2.0, 2.5, -1.5])}


def _bases():
    nom = nominal_base_poses()
    return {"left": nom["left"] @ fr.planar(0.002, -0.001, math.radians(0.5)), "right": nom["right"] @ fr.planar(-0.001, 0.0015, math.radians(-0.4))}


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    d = tmp_path_factory.mktemp("calib")
    truth = make_session(d / "raw", offsets=OFFSETS, bases=_bases(), t_w_s0=fr.planar(0.004, -0.003, math.radians(2.0)),
                         rng=np.random.default_rng(21))
    out = d / "out"
    f = truth["files"]
    grids = {s: se.grid_step(s, f[s]["grid"], out, f[s]["profile"]) for s in ("left", "right")}
    sh = se.shared_step({s: f[s]["board"] for s in f}, {s: out / f"grid-{s}.json" for s in f}, out)
    return truth, out, grids, sh


def test_grid_step_fits_offsets_and_writes_a_new_profile(session):
    truth, out, grids, _ = session
    for s, r in grids.items():
        assert r["needs_offsets"] and r["pass"]
        fitted = np.radians([r["fit"]["offsets_deg"][j] for j in r["fit"]["offsets_deg"]])
        assert np.max(np.abs(np.degrees(fitted[1:] - OFFSETS[s][1:]))[:4]) < 1.0  # roll is loose (small lever)
        assert (out / r["profile_out"]).exists()
    with pytest.raises(FileExistsError):  # a session record is never overwritten
        se.grid_step("left", truth["files"]["left"]["grid"], out, truth["files"]["left"]["profile"])


def test_shared_step_finds_the_pan_and_passes(session):
    truth, out, _, sh = session
    assert sh["pass"], sh["check"]
    assert sh["check"]["rms_mm"] < 3.0
    for s in ("left", "right"):
        assert (out / f"{s}.calibrated.profile.json").exists()


def test_calibrated_profiles_put_the_touch_point_where_it_is(session):
    """Ticks of the check touches, read through the calibrated profile, through FK from the NOMINAL base."""
    truth, out, _, sh = session
    t_w_s0_est = np.array(sh["T_W_S0"])
    errs = []
    for s in ("left", "right"):
        prof = json.loads((out / f"{s}.calibrated.profile.json").read_text())
        m = mapping_from_profile(prof)[:6]
        lines = [json.loads(x) for x in truth["files"][s]["board"].read_text().splitlines()[1:]]
        arm = ArmKinematics(s)
        for ln, c in zip([x for x in lines if x["label"].startswith("C")], ch.CHECK_CORNERS):
            q = np.array([float(ticks_to_rad(ln["ticks"][str(mm["servoId"])], mm)) for mm in m])
            p_w = fr.apply(nominal_base_poses()[s], arm.point(q))
            true_w = fr.apply(t_w_s0_est, ch.corners_S()[c])  # where W (as the arms realise it) puts the corner
            errs.append(np.linalg.norm((p_w - true_w)[:2]))
    assert np.sqrt(np.mean(np.square(errs))) < 3e-3


def test_load_touches_reads_back_the_labels(session):
    truth, *_ = session
    t = load_touches(truth["files"]["left"]["board"])
    assert list(t["q"]) == list(ch.TOUCH_LABELS + ch.CHECK_LABELS)
    assert t["header"]["sheet"] == "board"


def test_shared_step_flags_a_misplaced_base(tmp_path):
    nom = nominal_base_poses()
    u = (nom["right"][:2, 3] - nom["left"][:2, 3]) / np.linalg.norm(nom["right"][:2, 3] - nom["left"][:2, 3])
    bases = {k: v.copy() for k, v in nom.items()}
    bases["right"][:2, 3] += 0.009 * u
    truth = make_session(tmp_path / "raw", offsets={s: np.zeros(6) for s in ("left", "right")}, bases=bases)
    f = truth["files"]
    out = tmp_path / "out"
    for s in f:
        se.grid_step(s, f[s]["grid"], out, f[s]["profile"])
    sh = se.shared_step({s: f[s]["board"] for s in f}, {s: out / f"grid-{s}.json" for s in f}, out)
    assert not sh["pass"] and not sh["check"]["pass_separation"]
    assert sh["check"]["separation_error_mm"] == pytest.approx(9.0, abs=1.0)


def test_cli_exit_codes(session, tmp_path):
    truth, *_ = session
    f = truth["files"]["right"]
    assert se.main(["grid", "--arm", "right", "--touches", str(f["grid"]), "--out", str(tmp_path)]) == 0
    assert shared.PAN_CORRECTION_MAX_DEG == 5.0


def test_tool_point_option_changes_the_kinematics(session, tmp_path):
    truth, *_ = session
    f = truth["files"]["left"]
    try:
        se.set_tool_point((-0.0343, -0.0001, 0.114), "longer")  # 10 mm further along z_F than the stock edge
        r = se.grid_step("left", f["grid"], tmp_path, None)
        assert r["touch_tool"]["name"] == "longer"
        assert r["fit"]["max_mm"] > 1.0  # the touches were made with the stock point: the wrong tool shows
    finally:
        se.set_tool_point(None)
