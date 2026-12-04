"""MuJoCo-native stereo renderer, appearance sampling and cloth adapters (real/stereo_render; decision 034)."""

from __future__ import annotations

import dataclasses
import os

os.environ.setdefault("MUJOCO_GL", "cgl")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from real.depth import sgbm  # noqa: E402
from real.depth.calibration import ideal_calibration, make_rectifier  # noqa: E402
from real.depth.grid import GridSpec  # noqa: E402
from real.depth.pipeline import DepthPipeline  # noqa: E402
from real.stereo_render import appearance as ap  # noqa: E402
from real.stereo_render import cloth_logs as cl  # noqa: E402
from real.stereo_render import renderer as rr  # noqa: E402
from training.seeds import ReservedSeedError  # noqa: E402


def square_mesh(n: int = 11, size: float = 0.2, z: float = 0.02, x0: float = 0.0, y0: float = 0.0):
    xs = np.linspace(-size / 2, size / 2, n)
    X, Y = np.meshgrid(xs + x0, xs + y0)
    V = np.column_stack([X.ravel(), Y.ravel(), np.full(n * n, z)])
    F = []
    for j in range(n - 1):
        for i in range(n - 1):
            a, b, c, d = j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i
            F += [[a, b, c], [a, c, d]]
    uv = (V[:, :2] - V[:, :2].min(0)) / size
    return V, np.array(F), uv


def calm(seed: int = 7, **kw) -> ap.Appearance:
    """A sampled appearance with a well-textured table and no sensor noise (for exact checks)."""
    a = ap.sample_appearance(seed)
    base = dict(table_kind="speckle", table_contrast=0.4, noise_sigma=0.0, blur_sigma_px=0.0, right_gain=1.0,
                pose_dpos_m=(0.0, 0.0, 0.0), pose_drot_deg=(0.0, 0.0, 0.0))
    return dataclasses.replace(a, **{**base, **kw})


def small_rig() -> rr.StereoRig:
    n = rr.nominal_rig()
    return rr.StereoRig(552, 310, n.fx / 4, (552 - 1) / 2, (310 - 1) / 2, n.baseline_m, n.pose)


def test_appearance_is_seeded_and_guards_seeds() -> None:
    a, b = ap.sample_appearance(20100), ap.sample_appearance(20100)
    assert a == b and a != ap.sample_appearance(20101)
    with pytest.raises(ReservedSeedError):
        ap.sample_appearance(2_000_000_001)
    for s in range(200):
        x = ap.sample_appearance(s)
        assert abs(ap.luminance(x.shirt_rgb) - ap.luminance(x.table_rgb)) >= ap.SHIRT_MIN_CONTRAST
        assert 0.0 <= x.shirt_texture <= ap.SHIRT_TEXTURE_MAX
        assert max(abs(v) for v in x.pose_dpos_m) <= ap.POSE_TOL_M and max(abs(v) for v in x.pose_drot_deg) <= ap.POSE_TOL_DEG
    for k in ap.TABLE_KINDS:
        img = ap.table_texture(dataclasses.replace(a, table_kind=k))
        assert img.shape == (ap.TEX_TABLE_PX, ap.TEX_TABLE_PX, 3) and img.dtype == np.uint8
    flat = ap.shirt_texture(a.with_shirt_texture(0.0))
    assert (flat == 255).all()  # a perfectly solid shirt


def test_render_ground_truth_and_mask_on_a_flat_square() -> None:
    V, F, uv = square_mesh()
    rig = small_rig()
    with rr.RigStereoRenderer(F, uv, V, rig=rig, cad=False) as R:
        R.set_appearance(calm())
        o = R.render()
        for k in ("left", "right"):
            assert o[k].shape == (rig.height, rig.width, 3) and o[k].dtype == np.uint8
        assert o["depth"].shape == (rig.height, rig.width) and o["mask"].dtype == bool
        cam_z = rig.pose.t[2]
        top = 0.02 + rr.THICKNESS_M / 2
        np.testing.assert_allclose(o["depth"][o["mask"]], cam_z - top, atol=2e-4)
        expect_px = (0.2 * rig.fx / (cam_z - top)) ** 2
        assert o["mask"].sum() == pytest.approx(expect_px, rel=0.05)
        u, v, _ = rig.pose.project(np.array([[0.15, 0.1, 0.0]]), rig.K)  # a table point off the square
        assert o["depth"][int(round(v[0])), int(round(u[0]))] == pytest.approx(cam_z, abs=2e-4)
        assert not np.array_equal(o["left"], o["right"])
        R.set_cloth(None)
        assert not R.render()["mask"].any()
        V2 = V.copy()
        V2[:, 2] = 0.05
        R.set_cloth(V2)
        o2 = R.render()
        np.testing.assert_allclose(o2["depth"][o2["mask"]], cam_z - 0.05 - rr.THICKNESS_M / 2, atol=2e-4)
        with pytest.raises(ValueError):
            R.set_cloth(V[:-1])
        bad = V.copy()
        bad[0, 0] = np.nan
        with pytest.raises(ValueError):
            R.set_cloth(bad)
    with pytest.raises(ValueError):
        rr.RigStereoRenderer(F + 1000, uv, V, rig=rig, cad=False)


@pytest.mark.parametrize("shift", [(0.0, 0.0), (30.0, -20.0)])
def test_rendered_square_lands_where_the_rig_projects_it_also_off_centre(shift) -> None:
    """The renderer's principal point follows OpenCV's convention (renderer.py: principal_pixel), also off-centre.

    The hardware-phase refit puts the unit's factory cx, cy into the renderer; a sign or half-pixel slip there moves the
    cloth mask away from where `CameraPose.project` puts it (by 2 x the shift for a sign slip)."""
    c, a = np.array([0.04, -0.03]), np.deg2rad(27.0)  # turned, so its edges cross the pixel grid at every phase
    Rz = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    V, F, uv = square_mesh()
    V[:, :2] = V[:, :2] @ Rz.T + c
    n = small_rig()
    rig = rr.StereoRig(n.width, n.height, n.fx, n.cx + shift[0], n.cy + shift[1], n.baseline_m, n.pose)
    with rr.RigStereoRenderer(F, uv, V, rig=rig, cad=False) as R:
        R.set_appearance(calm())
        mask = R.render()["mask"]
    top = 0.02 + rr.THICKNESS_M / 2
    corners = np.array([[*(Rz @ (sx * 0.1, sy * 0.1) + c), top] for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    u, v, _ = rig.pose.project(corners, rig.K)
    cross = u * np.roll(v, -1) - np.roll(u, -1) * v  # the projected quadrilateral's area centroid (shoelace)
    area = cross.sum() / 2.0
    cu = ((u + np.roll(u, -1)) * cross).sum() / (6.0 * area)
    cv = ((v + np.roll(v, -1)) * cross).sum() / (6.0 * area)
    ys, xs = np.nonzero(mask)
    assert len(xs) == pytest.approx(abs(area), rel=0.03)
    # Measured 0.013 px in u and under 0.001 px in v, centred and shifted. 0.3 px catches a half-pixel slip of the image
    # centre (w / 2 for (w - 1) / 2) as well as a sign slip (60 px and 40 px off at this shift).
    assert xs.mean() == pytest.approx(cu, abs=0.3)
    assert ys.mean() == pytest.approx(cv, abs=0.3)


def test_layer_counts_of_stacked_squares() -> None:
    V1, F1, _ = square_mesh(n=5, size=0.1, z=0.0)
    V2, F2, _ = square_mesh(n=5, size=0.1, z=0.01, x0=0.05)
    V = np.vstack([V1, V2])
    F = np.vstack([F1, F2 + len(V1)])
    spec = GridSpec(cell_m=0.005, x_min=-0.1, x_max=0.15, y_min=-0.1, y_max=0.1)
    lc = cl.layer_count_grid(V, F, spec)
    X, Y = spec.centres()
    inner = np.abs(Y) < 0.045
    assert (lc[inner & (X > 0.005) & (X < 0.045)] == 2).all()
    assert (lc[inner & (X > -0.045) & (X < -0.005)] == 1).all()
    assert (lc[np.abs(Y) > 0.055] == 0).all()
    assert cl.interior_cells(lc).sum() > 0


def test_fold_logs_rebuild_the_mesh() -> None:
    root = cl.raw_runs_root() / cl.FOLD_RUN
    if not (root / "traj" / "20100.npz").exists():
        pytest.skip("Gate B's fold-run logs are not on this machine")
    cs = cl.load_fold_states(20100)
    assert cs.phases == cl.PHASES
    assert cs.positions.shape[1] == len(cs.uv) and cs.triangles.max() < len(cs.uv)
    with pytest.raises(ReservedSeedError):
        cl.load_fold_states(2_000_000_005)


def test_frozen_pipeline_meets_the_sim_bars_on_a_textured_table() -> None:
    """Full HD2K: the empty table's plane residual and the 10 mm step, through the frozen pipeline (decision 034).

    The plane residual is read over decision 008's fold region, as decision 034 reads E1's bar. Over the grid's whole
    rectangle it also takes the table pixels beside the parked arms, where the matcher fails at the occlusion boundary
    (up to 0.15 m off): there this capture reads 2.87 mm RMS with the frozen matcher, against 0.48 mm in the region."""
    from real.depth import e1_sim

    V, F, uv = square_mesh()
    rig0 = rr.nominal_rig()
    app = calm(pose_dpos_m=(0.0, 0.0, -0.0047), pose_drot_deg=(0.4, -0.3, 0.2))  # a fractional table disparity, tilted
    rig = rig0.perturbed(app.pose_dpos_m, app.pose_drot_deg)
    with rr.RigStereoRenderer(F, uv, V, rig=rig0, cad=False) as R:
        R.set_camera(rig)
        R.set_appearance(app)
        R.set_cloth(None)
        rect = make_rectifier(ideal_calibration("HD2K", rig.fx, rig.fx, rig.cx, rig.cy, rig.baseline_m))
        pipe = DepthPipeline(rect, rig.pose, params=sgbm.FROZEN)
        for kind, step in (("empty", None), ("step", (0.05, -0.03, 0.4))):
            R.set_step(step)
            o = R.render()
            t = e1_sim.truth(kind, o, rig, pipe, step=step)
            m = e1_sim.frame_metrics(kind, t, pipe.process(o["left"], o["right"], o["mask"]), rig)
            if kind == "empty":
                assert m["plane_region_rms_mm"] <= e1_sim.PLANE_BAR_MM
            else:
                assert abs(m["step_error_mm"]) <= e1_sim.STEP_BAR_MM
