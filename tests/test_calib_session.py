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
from scipy.spatial.transform import Rotation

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


# ---------------------------------------------------------------------------
# The board touches may be captured through either profile (review of PR #22, required change 1)
# ---------------------------------------------------------------------------

REVIEW_OFFSETS = {"left": np.radians([2.0, 2.5, -2.5, 2.0, -2.5, 1.5]), "right": np.radians([-2.5, -2.0, 2.5, -1.5, 2.0, -2.5])}


def _reheader(src, profile: dict, dst):
    """The same raw ticks as if capture.py had been run with `profile`: only the header's mapping changes."""
    lines = src.read_text().splitlines()
    head = json.loads(lines[0])
    head["profile"] = {"profileId": profile.get("profileId"), "joints": mapping_from_profile(profile)}
    dst.write_text("\n".join([json.dumps(head, separators=(",", ":")), *lines[1:]]) + "\n")
    return dst


@pytest.fixture(scope="module")
def two_headers(tmp_path_factory):
    """One synthetic session; the board logs decoded through the wizard's profile and through <side>.grid.profile.json."""
    d = tmp_path_factory.mktemp("headers")
    truth = make_session(d / "raw", offsets=REVIEW_OFFSETS, bases=_bases(), rng=np.random.default_rng(8080))
    f = truth["files"]
    out = d / "out"
    for s in f:
        se.grid_step(s, f[s]["grid"], out, f[s]["profile"])
    via_grid = {s: _reheader(f[s]["board"], json.loads((out / f"{s}.grid.profile.json").read_text()), d / "raw" / f"{s}-board-gridprof.jsonl")
                for s in f}
    grids = {s: out / f"grid-{s}.json" for s in f}
    a = se.shared_step({s: f[s]["board"] for s in f}, grids, d / "wizard")
    b = se.shared_step(via_grid, grids, d / "gridprof")
    return truth, a, b


def test_board_touches_through_the_grid_profile_are_not_corrected_twice(two_headers):
    """docs/hardware/calibration.md step 2 captures with <side>.grid.profile.json: same raw ticks, same answer."""
    _, a, b = two_headers
    assert a["pass"], a["check"]
    assert b["pass"], b["check"]
    assert b["check"]["rms_mm"] == pytest.approx(a["check"]["rms_mm"], abs=0.05)
    assert b["check"]["separation_error_mm"] == pytest.approx(a["check"]["separation_error_mm"], abs=0.1)
    for s in ("left", "right"):
        assert np.allclose(np.array(b["T_W_base"][s])[:3, 3], np.array(a["T_W_base"][s])[:3, 3], atol=1e-4)
        assert b["pan_correction_deg"][s] == pytest.approx(a["pan_correction_deg"][s], abs=0.02)


def test_grid_step_refuses_a_profile_other_than_the_one_the_touches_were_captured_with(session, tmp_path):
    truth, out, *_ = session
    f = truth["files"]["left"]
    with pytest.raises(SystemExit, match="another profile"):
        se.grid_step("left", f["grid"], tmp_path, out / "left.grid.profile.json")


def test_a_board_log_from_an_unknown_profile_is_refused(session, tmp_path):
    """A third zero calibration (say the wizard re-run after the grid touches) would make the grid offsets stale."""
    truth, out, *_ = session
    f = truth["files"]
    prof = json.loads(f["left"]["profile"].read_text())
    for j in prof["joints"]:
        j["zeroOffsetTicks"] += 7
    odd = _reheader(f["left"]["board"], prof, tmp_path / "left-board-odd.jsonl")
    with pytest.raises(SystemExit, match="redo the grid step"):
        se.shared_step({"left": odd, "right": f["right"]["board"]}, {s: out / f"grid-{s}.json" for s in f}, tmp_path / "o")


def test_a_retouch_log_overrides_the_earlier_touch(session, tmp_path):
    """Re-touching one cross into a new log (capture --labels) and passing it after the old one replaces that touch."""
    truth, out, _, sh = session
    f = truth["files"]
    lines = f["left"]["board"].read_text().splitlines()
    head, rows = lines[0], [json.loads(x) for x in lines[1:]]
    bad = [dict(r) for r in rows]
    t1 = next(r for r in bad if r["label"] == "T1")
    t1["ticks"] = {k: v + 40 for k, v in t1["ticks"].items()}  # a slipped touch, about 3.5 deg on every joint
    slipped = tmp_path / "left-board-slipped.jsonl"
    slipped.write_text("\n".join([head, *map(json.dumps, bad)]) + "\n")
    retouch = tmp_path / "left-board-retouch.jsonl"
    retouch.write_text("\n".join([head, json.dumps(next(r for r in rows if r["label"] == "T1"))]) + "\n")
    grids = {s: out / f"grid-{s}.json" for s in f}
    failed = se.shared_step({"left": slipped, "right": f["right"]["board"]}, grids, tmp_path / "try1")
    assert not failed["pass"] and failed["check"]["failed"]
    assert not any((tmp_path / "try1").glob("*.calibrated.profile.json"))  # a failed step writes no profile
    fixed = se.shared_step({"left": [slipped, retouch], "right": [f["right"]["board"]]}, grids, tmp_path / "try2")
    assert fixed["pass"] and fixed["check"]["rms_mm"] == pytest.approx(sh["check"]["rms_mm"], abs=1e-9)
    assert (tmp_path / "try2" / "left.calibrated.profile.json").exists()


def test_shared_check_bars_base_height_and_tilt():
    """In the plane each base's deviation is half the separation error; height and tilt are barred on their own."""
    nom = nominal_base_poses()
    pts_s = ch.touch_points_S()
    for lift, tilt_deg, bar in ((0.006, 0.0, "position"), (0.0, 1.5, "tilt")):
        t_left = nom["left"] @ fr.hom(Rotation.from_rotvec([math.radians(tilt_deg), 0, 0]).as_matrix(), [0.0, 0.0, lift])
        p = {"left": fr.apply(fr.inv(t_left), pts_s), "right": fr.apply(fr.inv(nom["right"]), pts_s)}
        reg = shared.base_to_base(p["left"], p["right"])
        zone = shared.zone_frame(shared.arm_to_sheet(p["left"]).transform, shared.arm_to_sheet(p["right"]).transform)
        c = shared.check(reg, zone)
        assert not c["pass"] and f"left {bar}" in c["failed"], c["failed"]
        assert c["pass_separation"]


def test_grid_step_takes_a_retouch_log(session, tmp_path):
    truth, _, grids, _ = session
    f = truth["files"]["left"]
    lines = f["grid"].read_text().splitlines()
    rows = [json.loads(x) for x in lines[1:]]
    bad = [dict(r) for r in rows]
    p3 = next(r for r in bad if r["label"] == "P3")
    p3["ticks"] = {k: v + 30 for k, v in p3["ticks"].items()}
    slipped = tmp_path / "left-grid-slipped.jsonl"
    slipped.write_text("\n".join([lines[0], *map(json.dumps, bad)]) + "\n")
    retouch = tmp_path / "left-grid-retouch.jsonl"
    retouch.write_text("\n".join([lines[0], json.dumps(next(r for r in rows if r["label"] == "P3"))]) + "\n")
    assert not se.grid_step("left", slipped, tmp_path / "try1", f["profile"])["pass"]
    r = se.grid_step("left", [slipped, retouch], tmp_path / "try2", f["profile"])
    assert r["pass"] and r["fit"]["max_mm"] == pytest.approx(grids["left"]["fit"]["max_mm"], abs=1e-9)


# ---------------------------------------------------------------------------
# Review round 2 of PR #22: one offset rule, failed steps stop the chain, the touch point and the slots are checked
# ---------------------------------------------------------------------------

UNDER_BAR = {"left": np.radians([0.5, 0.0, 0.0, 0.0, 2.69, -2.61]), "right": np.radians([-0.5, 0.0, 0.0, 0.0, -2.5, 2.6])}


@pytest.fixture(scope="module")
def under_bar(tmp_path_factory):
    """A session whose grids are under spec E3's 5 mm bar as zeroed, with wrist errors of about 2.6 deg."""
    d = tmp_path_factory.mktemp("underbar")
    return make_session(d / "raw", offsets=UNDER_BAR, bases=_bases(), rng=np.random.default_rng(3)), d


def _grid_q(path):
    t = load_touches(path)
    return np.array([t["q"][lab] for lab in se.g.GRID_LABELS])


def test_grid_step_applies_the_shared_offset_rule(under_bar):
    """session.grid_step and the study both take the applied offsets from grid.grid_outcome with grid.OFFSET_RULE."""
    import inspect

    truth, d = under_bar
    f = truth["files"]
    assert inspect.signature(se.grid_step).parameters["offset_rule"].default == se.g.OFFSET_RULE
    for s in f:
        r = se.grid_step(s, f[s]["grid"], d / "default", f[s]["profile"])
        o = se.g.grid_outcome(ArmKinematics(s), _grid_q(f[s]["grid"]))
        assert r["offset_rule"] == se.g.OFFSET_RULE == o.rule
        assert not r["needs_offsets"] and r["pass"]  # under the bar as zeroed ...
        assert np.allclose(r["applied_offsets_rad"], o.offsets_rad) and np.any(np.abs(r["applied_offsets_rad"]) > 0.02)  # ... still applied
        assert r["after_max_mm"] == pytest.approx(o.max_error_m * 1e3)
        prof = json.loads((d / "default" / f"{s}.grid.profile.json").read_text())
        wiz = json.loads(f[s]["profile"].read_text())
        assert prof["joints"] != wiz["joints"]  # the grid profile carries the offsets


def test_grid_step_over_bar_rule_applies_nothing_under_the_bar(under_bar):
    truth, d = under_bar
    f = truth["files"]
    r = se.grid_step("left", f["left"]["grid"], d / "overbar", f["left"]["profile"], offset_rule="over_bar")
    assert r["offset_rule"] == "over_bar" and not r["needs_offsets"] and r["pass"]
    assert np.all(np.array(r["applied_offsets_rad"]) == 0.0)
    assert se.main(["grid", "--arm", "right", "--touches", str(f["right"]["grid"]), "--out", str(d / "overbar-cli"),
                    "--offset-rule", "over_bar"]) == 0
    assert json.loads((d / "overbar-cli" / "grid-right.json").read_text())["offset_rule"] == "over_bar"


def _bump(src, dst, label, joint, ticks):
    """A copy of a touch log with `ticks` added to one joint's raw reading at one label."""
    lines = src.read_text().splitlines()
    head = json.loads(lines[0])
    side = head["arm"]
    sid = str(next(m["servoId"] for m in head["profile"]["joints"] if m["jointName"] == f"{side}_{joint}"))
    rows = [json.loads(x) for x in lines[1:]]
    for r in rows:
        if r.get("label") == label:
            r["ticks"][sid] += ticks
    dst.write_text("\n".join([lines[0], *map(json.dumps, rows)]) + "\n")
    return dst


def test_a_failed_grid_writes_no_profile_and_the_shared_step_refuses_it(session, tmp_path):
    """The reviewer's reproduction: a misread elbow at P5 fails the grid (+14 ticks gave 6.07 mm on the reviewer's
    log; +20 ticks here, 7.5 mm). Before the fix the failed step still wrote left.grid.profile.json and the shared
    step passed on it."""
    truth, out, *_ = session
    f = truth["files"]
    bad = _bump(f["left"]["grid"], tmp_path / "left-grid-bad.jsonl", "P5", "elbow_flex", 20)
    r = se.grid_step("left", bad, tmp_path / "g", f["left"]["profile"])
    assert not r["pass"] and r["after_max_mm"] > 5.0
    assert not (tmp_path / "g" / "left.grid.profile.json").exists() and "profile_out" not in r
    with pytest.raises(SystemExit, match="did not pass"):
        se.shared_step({s: f[s]["board"] for s in f}, {"left": tmp_path / "g" / "grid-left.json", "right": out / "grid-right.json"},
                       tmp_path / "s")
    assert not (tmp_path / "s").exists()


def test_shared_step_refuses_a_grid_in_the_other_slot(session, tmp_path):
    truth, out, *_ = session
    f = truth["files"]
    with pytest.raises(SystemExit, match="right arm"):
        se.shared_step({s: f[s]["board"] for s in f}, {"left": out / "grid-right.json", "right": out / "grid-left.json"}, tmp_path / "s")


def test_camera_step_refuses_a_failed_shared_step(session, tmp_path):
    """Checked before any image is read: the images need not exist."""
    truth, out, *_ = session
    f = truth["files"]
    sh = json.loads((out / "shared.json").read_text())
    sh["pass"] = False
    bad = tmp_path / "shared-failed.json"
    bad.write_text(json.dumps(sh))
    imgs = [tmp_path / f"R{k}.png" for k in range(len(ch.PLACEMENTS_W))]
    with pytest.raises(SystemExit, match="did not pass"):
        se.camera_step(tmp_path / "K.json", imgs, bad, {s: f[s]["board"] for s in f}, tmp_path / "c")
    sh["pass"], sh["step"] = True, "grid"
    bad.unlink()
    bad.write_text(json.dumps(sh))
    with pytest.raises(SystemExit, match="not a shared"):
        se.camera_step(tmp_path / "K.json", imgs, bad, {s: f[s]["board"] for s in f}, tmp_path / "c")


def test_the_touch_point_must_be_the_same_in_every_step(session, tmp_path):
    """--tool-point goes to three commands: a step run with another touch point than the grid's is refused."""
    truth, out, *_ = session
    f = truth["files"]
    sh = json.loads((out / "shared.json").read_text())
    for s in f:
        assert sh["touch_tool"][s] == json.loads((out / f"grid-{s}.json").read_text())["touch_tool"]
    imgs = [tmp_path / f"R{k}.png" for k in range(len(ch.PLACEMENTS_W))]
    try:
        se.set_tool_point((-0.0343, -0.0001, 0.114), "longer")
        with pytest.raises(SystemExit, match="touch point"):
            se.shared_step({s: f[s]["board"] for s in f}, {s: out / f"grid-{s}.json" for s in f}, tmp_path / "s")
        with pytest.raises(SystemExit, match="touch point"):
            se.camera_step(tmp_path / "K.json", imgs, out / "shared.json", {s: f[s]["board"] for s in f}, tmp_path / "c")
    finally:
        se.set_tool_point(None)


@pytest.mark.parametrize("value", ["-34.3,-0.1,104", "0,0,0.35"])
def test_a_tool_point_in_millimetres_is_refused(session, tmp_path, value):
    truth, *_ = session
    f = truth["files"]["left"]
    try:
        with pytest.raises(SystemExit, match="metres"):
            se.main(["grid", "--arm", "left", "--touches", str(f["grid"]), "--out", str(tmp_path), f"--tool-point={value}"])
    finally:
        se.set_tool_point(None)
    assert not any(tmp_path.iterdir())


def test_readings_name_the_labels_touched_again(session, tmp_path):
    """A label in a later log (a re-touch) is reported, so the camera step can FAIL one that is still over 5 mm."""
    truth, out, *_ = session
    f = truth["files"]
    lines = f["left"]["board"].read_text().splitlines()
    again = tmp_path / "left-board-retouch.jsonl"
    again.write_text("\n".join([lines[0], next(x for x in lines[1:] if json.loads(x).get("label") == "C2")]) + "\n")
    gd = json.loads((out / "grid-left.json").read_text())
    seen = set()
    se._readings("left", [f["left"]["board"], again], gd["decode_mapping"], gd["known_mappings"], retouched=seen)
    assert seen == {"C2"}
