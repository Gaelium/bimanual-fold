"""Policy 1's planner (training/student/keypoint_planner.py): the expert's Planner on the grid's mask cells, its frame
fitted to keypoints. Synthetic grids only (a flat seeded garment rasterised into decision 034's grid); no cloth episode
runs here, and the keypoints come from an oracle stub standing in for the keypoint network."""

from __future__ import annotations

import math

import numpy as np
import pytest

from real.depth.grid import DEFAULT_GRID
from real.loop.policy import LoopObservation
from training.cloth import scripted_fold as sf
from training.cloth.scene import SceneConfig
from training.eval import fold_metric
from training.expert.planner import Planner, PlannerConfig
from training.garment import flat_shirt as fs
from training.garment import randomize as rz
from training.student import keypoint_planner as KP

NY, NX = DEFAULT_GRID.shape


def rasterise(positions: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """(2, ny, nx) grid of a cloth state: decision 034's layout (rows from y_max down), height = the highest vertex in
    the cell's triangles' footprint approximated by the mean z (a flat shirt here)."""
    m = fold_metric.raster(positions[:, :2], triangles, (DEFAULT_GRID.x_min, DEFAULT_GRID.y_min), (NY, NX),
                           DEFAULT_GRID.cell_m)[::-1].astype(bool)
    g = np.zeros((2, NY, NX), np.float32)
    g[0] = m
    g[1] = m * float(np.clip(positions[:, 2].mean(), 0, 0.15))
    return g


def observation(mesh, step: int = 0, positions=None) -> LoopObservation:
    x = np.asarray(mesh.initial if positions is None else positions)
    return LoopObservation(step, rasterise(x, mesh.triangles), DEFAULT_GRID.to_dict(), {"index": step, "source": "test"},
                           {}, {})


def oracle_keypoints(mesh):
    """The true keypoints (shirt frame -> world through the start pose): a stub for the keypoint network."""
    pose = sf.start_pose(mesh)
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    kp = {n: np.array([pose.x + c * v[0] - s * v[1], pose.y + s * v[0] + c * v[1]])
          for n, v in fs.keypoints(mesh.params).items() if n in KP.KEYPOINTS}
    return kp, {n: 1.0 for n in kp}


@pytest.fixture(scope="module")
def mesh():
    return sf.seeded_garment(1000, tuck=False)


def test_umeyama_recovers_a_similarity_exactly():
    rng = np.random.default_rng(0)
    src = rng.normal(size=(10, 2))
    s, th, t = 1.07, 0.6, np.array([0.03, -0.11])
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    dst = (s * (R @ src.T)).T + t
    s2, th2, t2 = KP.umeyama_2d(src, dst, np.ones(10))
    assert math.isclose(s2, s, rel_tol=1e-12) and math.isclose(th2, th, abs_tol=1e-12) and np.allclose(t2, t)


def test_the_frame_fit_recovers_pose_and_size_and_downweights_hidden_keypoints():
    base = rz.target_params()
    pose = fold_metric.Pose2D(0.04, -0.02, 0.12)
    s = 1.06
    canon = fs.keypoints(base.scaled(s))
    c, sn = math.cos(pose.yaw), math.sin(pose.yaw)
    kp = {n: np.array([pose.x + c * v[0] - sn * v[1], pose.y + sn * v[0] + c * v[1]]) for n, v in canon.items()
          if n in KP.KEYPOINTS}
    got, params, info = KP.fit_frame(kp, base=base)
    assert abs(got.x - pose.x) < 1e-9 and abs(got.y - pose.y) < 1e-9 and abs(got.yaw - pose.yaw) < 1e-9
    assert math.isclose(info["scale"], s, rel_tol=1e-9) and math.isclose(params.body_width, base.body_width * s)
    bad = dict(kp)
    bad["sleeve_tip_left"] = bad["sleeve_tip_left"] + np.array([0.05, 0.05])  # a wrong guess for a hidden sleeve tip
    vis = {n: (0.1 if n == "sleeve_tip_left" else 0.95) for n in kp}
    got2, _, _ = KP.fit_frame(bad, vis, base=base)
    got3, _, _ = KP.fit_frame(bad, None, base=base)
    err = lambda p: math.hypot(p.x - pose.x, p.y - pose.y)  # noqa: E731
    assert err(got2) < 0.002 < err(got3)
    with pytest.raises(ValueError):
        KP.fit_frame({"hem_left": kp["hem_left"], "hem_right": kp["hem_right"]}, base=base)


def test_mask_points_are_the_cloth_cells_at_their_heights(mesh):
    obs = observation(mesh)
    pts = KP.mask_points(obs)
    assert len(pts) == int(obs.grid[0].sum()) > 1000
    area = len(pts) * DEFAULT_GRID.cell_m ** 2
    assert abs(area / fs.polygon_area(fs.outline(mesh.params)) - 1) < 0.1
    r, c, inside = DEFAULT_GRID.cell_index(pts[:, 0], pts[:, 1])
    assert inside.all() and obs.grid[0][r, c].all()
    np.testing.assert_array_equal(pts[:, 2], obs.grid[1][r, c])


def test_on_a_flat_shirt_the_first_step_is_the_experts(mesh):
    """With oracle keypoints, the grid planner's first step on the flat start is the expert's first step on the
    vertices: the same fold, the same arms, grasps and places within 2 cm (cells are 5 mm; the mask's extreme cells
    and the mesh's extreme vertices differ by about a cell and the mesh's edge spacing)."""
    pol = KP.KeypointPolicy(lambda o: oracle_keypoints(mesh))
    got = pol.act(observation(mesh))
    ref = Planner(mesh, SceneConfig(), PlannerConfig()).next_action(np.asarray(mesh.initial), 0)
    assert got.label == ref.label and got.acting == ref.acting and not got.done
    for arm in ref.acting:
        a, b = got.arms[arm], ref.arms[arm]
        assert np.linalg.norm(np.subtract(a.pick, b.pick)) < 0.02, (arm, a.pick, b.pick)
        assert np.linalg.norm(np.subtract(a.place, b.place)) < 0.02
        assert abs((a.yaw - b.yaw + math.pi) % (2 * math.pi) - math.pi) < 0.15
        assert a.mode == "pinch" and abs(a.lift - b.lift) < 0.02
    # the seed's proportions are drawn apart from its size (decision 027), so a similarity fits them to a few mm
    assert pol.fit["rms_m"] < 0.01 and abs(pol.fit["scale"] * rz.target_params().body_width - mesh.params.body_width) < 0.015


def test_the_frame_is_held_and_only_the_observation_is_read(mesh):
    calls = []

    def kp(o):
        calls.append(o.step)
        return oracle_keypoints(mesh)

    pol = KP.KeypointPolicy(kp)
    obs = observation(mesh)
    a0 = pol.act(obs)
    a1 = pol.act(LoopObservation(1, obs.grid, obs.grid_spec, obs.frame, {}, {}))
    assert calls == [0]  # the keypoints are read once, on the first observation
    assert a0.label == a1.label and pol.planner.attempts == 2  # the same unfinished fold, redone
    pol.reset()
    pol.act(obs)
    assert calls == [0, 0]


def test_an_empty_grid_ends_the_episode(mesh):
    pol = KP.KeypointPolicy(lambda o: oracle_keypoints(mesh))
    obs = observation(mesh)
    empty = LoopObservation(0, np.zeros_like(obs.grid), obs.grid_spec, obs.frame, {}, {})
    assert pol.act(empty).done


def test_keypoints_no_shirt_fits_end_the_episode_as_the_policys_done(mesh):
    """A keypoint network can predict points no shirt fits (an untrained one does): the policy cannot plan, so it says
    done with the reason, as with an empty grid; it is not an error of the episode (decision 043 counts errors)."""
    kp, vis = oracle_keypoints(mesh)
    far = {n: np.asarray(p) * 10.0 for n, p in kp.items()}  # a shirt ten times the target's size
    pol = KP.KeypointPolicy(lambda o: (far, vis))
    a = pol.act(observation(mesh))
    assert a.done and "keypoint fit" in a.label and pol.fit["error"].startswith("keypoint fit gave a size scale")
    assert pol.act(observation(mesh, 1)).done  # and it stays done for the episode


def test_the_grid_metric_matches_spec_1s_on_a_flat_shirt(mesh):
    """The mask-read IoU and area ratio against fold_metric.evaluate on the same flat state (both near their flat
    values: the IoU of a flat shirt with the target, the area ratio 1)."""
    pose = sf.start_pose(mesh)
    f = KP.GridFrame(pose, mesh.params)
    pts = KP.mask_points(observation(mesh))
    m = f.metric(pts, 0)
    ref = Planner(mesh, SceneConfig(), PlannerConfig()).f.metric(np.asarray(mesh.initial), 0)
    assert abs(m["iou"] - ref["iou"]) < 0.03 and abs(m["area_ratio"] - 1) < 0.1
    extra = f.extra_by_edge(pts)
    ref_extra = Planner(mesh, SceneConfig(), PlannerConfig()).f.extra_by_edge(np.asarray(mesh.initial))
    for e in extra:
        assert abs(extra[e] - ref_extra[e]) < 0.1 * max(ref_extra[e], 0.002) + 0.002
