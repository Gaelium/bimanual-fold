"""End to end on MuJoCo renders (spec 9 E3, "Camera"): the board at the rig camera's pose with known extrinsics.

The rig scene and decision 008's camera (models/rig), the board as a textured sheet on the table at the five
placements (charuco.PLACEMENTS_W, shifted and turned a little), rendered by real.calibration.render (mono; decision
034's stereo renderer is not on main). Reports the detector's corner error and the pose-recovery error.
Heavy (renders): run under the heavy lock.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from real.calibration import charuco as ch
from real.calibration import frames as fr
from real.calibration import render as rr

YAWS = (3.0, -7.0, 7.0, -7.0, 7.0)


@pytest.fixture(scope="module")
def renders():
    with rr.BoardRenderer() as r:
        sheets = [r.sheet_pose(x + 0.01, y - 0.005, yw) for (x, y, _), yw in zip(ch.PLACEMENTS_W, YAWS)]
        imgs = [r.render(t) for t in sheets]
        assert imgs[0].shape == (r.height, r.width, 3)
        yield r.K, r.T_W_C, sheets, imgs


def test_texture_is_the_board():
    tex = rr.board_texture()
    det = ch.detect(tex)
    assert len(det.ids) == 24 and det.n_markers == 17


def test_detector_finds_every_corner_within_a_quarter_pixel(renders):
    k, t_w_c, sheets, imgs = renders
    for t, img in zip(sheets, imgs):
        d = ch.detect(img)
        assert len(d.ids) == 24
        err = np.linalg.norm(d.corners_px - rr.truth_corners_px(k, t_w_c, t)[d.ids], axis=1)
        assert err.max() < 0.25


def test_pose_recovery_from_renders(renders):
    k, t_w_c, sheets, imgs = renders
    fit = ch.fit_camera([ch.detect(i) for i in imgs], k)
    truth = fr.inv(sheets[0]) @ t_w_c
    assert math.degrees(fr.rotation_angle(fit.T_S0_C[:3, :3].T @ truth[:3, :3])) < 0.05
    assert np.linalg.norm(fit.T_S0_C[:3, 3] - truth[:3, 3]) < 1e-3
    assert fit.plane_max_m < 0.5e-3
    # Table-plane residual of the spec: touch-point truth against the camera's back-projection, every placement.
    t_w_c_fit = sheets[0] @ fit.T_S0_C
    for t, img in zip(sheets, imgs):
        d = ch.detect(img)
        res = ch.cross_check(d.corners_px, fr.apply(t, ch.corners_S()[d.ids]), k, t_w_c_fit)
        assert res.max() < ch.RESIDUAL_BAR_M / 3


@pytest.fixture(scope="module")
def rendered_session(renders, tmp_path_factory):
    """A synthetic Calibrate session at the rendered placements: touch logs (R0 and the far check touches at R1..R4),
    the five rendered images, K.json, and the grid and shared steps run."""
    import json

    import cv2

    from real.calibration import session as se
    from real.calibration.synthetic import make_session

    k, t_w_c, sheets, imgs = renders
    d = tmp_path_factory.mktemp("rendered_session")
    offsets = {"left": np.radians([1.0, 1.5, -2.0, 2.5, -3.0, 2.0]), "right": np.radians([-1.5, -1.0, 1.5, -2.0, 2.5, -1.5])}
    truth = make_session(d / "raw", offsets=offsets, t_w_s0=sheets[0], far_sheets=sheets[1:], rng=np.random.default_rng(5))
    f = truth["files"]
    out = d / "out"
    paths = []
    for i, im in enumerate(imgs):
        paths.append(d / f"R{i}.png")
        cv2.imwrite(str(paths[-1]), im[..., ::-1])
    (d / "K.json").write_text(json.dumps({"fx": k[0, 0], "fy": k[1, 1], "cx": k[0, 2], "cy": k[1, 2]}))
    grids = {s: se.grid_step(s, f[s]["grid"], out, f[s]["profile"]) for s in f}
    sh = se.shared_step({s: f[s]["board"] for s in f}, {s: out / f"grid-{s}.json" for s in f}, out)
    return {"truth": truth, "dir": d, "out": out, "images": paths, "K": d / "K.json", "grids": grids, "shared": sh}


def test_session_camera_step_on_renders(renders, rendered_session):
    """The Calibrate session end to end: synthetic touch logs, rendered board images, the three session steps."""
    from real.calibration import session as se

    k, t_w_c, sheets, imgs = renders
    rs = rendered_session
    f = rs["truth"]["files"]
    assert all(g["pass"] for g in rs["grids"].values())
    cam = se.camera_step(rs["K"], rs["images"], rs["out"] / "shared.json", {s: [f[s]["board"], f[s]["far"]] for s in f},
                         rs["dir"] / "cam-good")
    assert rs["shared"]["pass"] and cam["pass"] and cam["verdict"] == "PASS"
    assert cam["cross_check"]["r0"]["rms_mm"] < ch.RESIDUAL_BAR_M * 1e3
    assert cam["cross_check"]["far"]["rms_mm"] < ch.RESIDUAL_BAR_M * 1e3
    assert cam["cross_check"]["far"]["n"] == 2 * len(ch.FAR_CHECK_ARM)
    assert cam["camera_height_m"] == pytest.approx(t_w_c[2, 3], abs=0.005)
    assert se.main(["camera", "--intrinsics", str(rs["K"]), "--images", *map(str, rs["images"]),
                    "--shared", str(rs["out"] / "shared.json"), "--touches-left", str(f["left"]["board"]), str(f["left"]["far"]),
                    "--touches-right", str(f["right"]["board"]), str(f["right"]["far"]), "--out", str(rs["dir"] / "cam-cli-good")]) == 0


def test_session_camera_step_refuses_without_the_far_check_touches(rendered_session):
    from real.calibration import session as se

    rs = rendered_session
    f = rs["truth"]["files"]
    with pytest.raises(SystemExit, match="away from R0"):
        se.camera_step(rs["K"], rs["images"], rs["out"] / "shared.json", {s: f[s]["board"] for s in f}, rs["dir"] / "cam-nofar")


@pytest.mark.parametrize("axis,deg", [((1.0, 1.0, 0.0), 3.0), ((0.0, 0.0, 1.0), 1.0)], ids=["tilt3deg", "yaw1deg"])
def test_session_camera_step_fails_a_camera_turned_about_r0(rendered_session, axis, deg):
    """A deliberately bad camera, turned about R0's centre (3 deg of tilt: 8.8 mm off at the zone's corners; or
    1 deg of yaw: 7.0 mm): R0's touches still agree, the far ones do not."""
    from scipy.spatial.transform import Rotation

    from real.calibration import session as se

    rs = rendered_session
    f = rs["truth"]["files"]
    turn = fr.hom(Rotation.from_rotvec(np.radians(deg) * np.array(axis) / np.linalg.norm(axis)).as_matrix(), np.zeros(3))
    cam = se.camera_step(rs["K"], rs["images"], rs["out"] / "shared.json", {s: [f[s]["board"], f[s]["far"]] for s in f},
                         rs["dir"] / f"cam-bad-{deg}", fit_hook=lambda t_s0_c: turn @ t_s0_c)  # about S0's origin = R0's centre
    assert cam["cross_check"]["r0"]["pass"]  # the R0 check alone would have passed this camera
    assert not cam["cross_check"]["far"]["pass_rms"]
    assert not cam["pass"] and cam["verdict"] in ("FAIL", "RETOUCH")


def test_session_camera_step_through_the_grid_profiles(rendered_session):
    """Check touches captured through <side>.grid.profile.json give the same cross-check (offsets applied once)."""
    import json

    from real.calibration import session as se
    from real.calibration.servo_log import mapping_from_profile

    rs = rendered_session
    f = rs["truth"]["files"]

    def reheader(src, side):
        prof = json.loads((rs["out"] / f"{side}.grid.profile.json").read_text())
        lines = src.read_text().splitlines()
        head = json.loads(lines[0])
        head["profile"] = {"profileId": prof.get("profileId"), "joints": mapping_from_profile(prof)}
        dst = rs["dir"] / f"gridprof-{src.name}"
        dst.write_text("\n".join([json.dumps(head), *lines[1:]]) + "\n")
        return dst

    a = se.camera_step(rs["K"], rs["images"], rs["out"] / "shared.json", {s: [f[s]["board"], f[s]["far"]] for s in f},
                       rs["dir"] / "cam-wizard")
    b = se.camera_step(rs["K"], rs["images"], rs["out"] / "shared.json",
                       {s: [reheader(f[s]["board"], s), reheader(f[s]["far"], s)] for s in f}, rs["dir"] / "cam-gridprof")
    for part in ("r0", "far"):
        assert b["cross_check"][part]["rms_mm"] == pytest.approx(a["cross_check"][part]["rms_mm"], abs=0.05)
    assert b["pass"]
