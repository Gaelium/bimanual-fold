"""Spec 8's sim observation (training/student/observation.py): the policy's input is built only from the rendered stereo
pair and the rendered mask, through decision 034's frozen pipeline, into the real loop's own observation type; the
vertex state reaches it only through the renderer and the render's ground-truth depth never does."""

from __future__ import annotations

import dataclasses
import inspect
import os

os.environ.setdefault("MUJOCO_GL", "cgl")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from real.depth.grid import DEFAULT_GRID  # noqa: E402
from real.depth.sgbm import FROZEN  # noqa: E402
from real.loop.policy import LoopObservation  # noqa: E402
from real.stereo_render import appearance as ap  # noqa: E402
from training.cloth import scripted_fold as sf  # noqa: E402
from training.cloth import sweep  # noqa: E402
from training.garment import flat_shirt as fs  # noqa: E402
from training.seeds import HELDOUT_PATH, ReservedSeedError  # noqa: E402
from training.student import observation as O  # noqa: E402

FROZEN_DIGEST = "c40d351001c398fcc4e754c26c0bb9d0963a6e90a61657743a344d263c4f10e2"  # decision 034 (test_depth_frozen.py)
SEED = 1000  # a training seed (decision 042's development range)


@pytest.fixture(scope="module")
def shirt():
    return sf.seeded_garment(SEED, mesh_config=sweep.candidate_mesh(sweep.TRAINING_CLOTH))


@pytest.fixture(scope="module")
def real_capture(shirt):
    """One real render of the seed's start (the mesh's initial state) by decision 034's renderer, arms parked."""
    cam = O.SimCamera(shirt.triangles, O.cloth_uv(shirt), shirt.initial, ap.sample_appearance(SEED))
    try:
        obs = cam.observe(shirt.initial, 0, O.park_joints())
        yield {"capture": cam.last_capture, "obs": obs, "camera_describe": cam.describe(), "rig": cam.true_rig}
    finally:
        cam.close()


class FixedRenderer:
    """A renderer that ignores the cloth state: whatever set_cloth gets, render returns the same capture."""

    def __init__(self, capture):
        from real.stereo_render.renderer import nominal_rig

        self.rig0 = nominal_rig()
        self.cap = capture
        self.states = []

    def __call__(self, triangles, uv, init_vertices):
        return self

    def set_camera(self, rig):
        self.rig = rig

    def set_appearance(self, app):
        pass

    def set_step(self, s):
        pass

    def set_cloth(self, V):
        self.states.append(np.asarray(V).copy())

    def render(self, noise_seed=None):
        return dict(self.cap)

    def close(self):
        pass


def test_the_policy_input_is_the_real_loops_observation(real_capture):
    obs = real_capture["obs"]
    assert isinstance(obs, LoopObservation)
    assert {f.name for f in dataclasses.fields(obs)} == {"step", "grid", "grid_spec", "frame", "joints", "gripper"}
    assert obs.grid.shape == (2, *DEFAULT_GRID.shape) == (2, 136, 168) and obs.grid.dtype == np.float32
    assert set(obs.frame) <= {"index", "source", "mask_edge_px"}
    assert set(obs.joints) == {"left", "right"} and all(q.shape == (7,) for q in obs.joints.values())
    assert obs.gripper == {}


def test_the_pipeline_is_decision_034s_frozen_one(real_capture):
    d = real_capture["camera_describe"]["pipeline"]
    assert FROZEN.digest() == FROZEN_DIGEST == d["sgbm_digest"]
    assert d["grid"]["shape"] == [136, 168] and d["grid"]["cell_m"] == 0.005
    assert d["mask"]["name"] == "recorded"  # spec 8: in sim the mask comes from the render


def test_policy_input_reads_only_the_pair_and_the_rendered_mask(real_capture):
    """The render's ground-truth depth, or anything else put in a capture, never reaches the grid."""
    assert O.CAPTURE_KEYS == ("left", "right", "mask")
    assert list(inspect.signature(O.policy_input).parameters) == ["capture", "processor", "draw", "rng", "step",
                                                                   "joints", "gripper"]
    cap = real_capture["capture"]
    cam_proc = O.Processor(*_processor_args(real_capture))
    a = O.policy_input(cap, cam_proc, O.NOMINAL, None, 0, O.park_joints(), {})
    tampered = {**cap, "depth": np.zeros_like(cap["depth"]) + 7.0, "positions": np.ones((10, 3)), "seed": 3}
    b = O.policy_input(tampered, cam_proc, O.NOMINAL, None, 0, O.park_joints(), {})
    np.testing.assert_array_equal(a.grid, b.grid)


def _processor_args(real_capture):
    from real.camera.masks import RecordedMask
    from real.depth.calibration import ideal_calibration

    r = real_capture["rig"]  # nominal draw: the pose given is the pose rendered
    return ideal_calibration("HD2K", r.fx, r.fx, r.cx, r.cy, r.baseline_m), r.pose, RecordedMask()


def test_the_state_reaches_the_policy_only_through_the_render(real_capture, shirt):
    fake = FixedRenderer(real_capture["capture"])
    cam = O.SimCamera(shirt.triangles, O.cloth_uv(shirt), shirt.initial, ap.sample_appearance(SEED), renderer_factory=fake)
    a = cam.observe(shirt.initial, 0, O.park_joints())
    b = cam.observe(shirt.initial + np.array([0.05, -0.03, 0.02]), 0, O.park_joints())
    np.testing.assert_array_equal(a.grid, b.grid)  # another state, the same render: the same input
    assert len(fake.states) == 2  # the state went to the renderer, and only there
    np.testing.assert_array_equal(a.grid, real_capture["obs"].grid)


def test_a_flat_shirt_reads_as_its_footprint(real_capture, shirt):
    g = real_capture["obs"].grid
    on = g[0] >= 0.5
    X, Y = DEFAULT_GRID.centres()
    area = on.sum() * DEFAULT_GRID.cell_m ** 2
    flat = fs.polygon_area(fs.outline(shirt.params))
    assert abs(area / flat - 1.0) < 0.10, (area, flat)
    c = shirt.initial[:, :2].mean(axis=0)
    assert np.hypot(X[on].mean() - c[0], Y[on].mean() - c[1]) < 0.01
    assert 0.0 < float(np.median(g[1][on])) < 0.010  # a flat shirt: a few millimetres above the table
    assert np.all(g[1][~on] == 0.0)


def test_the_visibility_label_reads_the_render_depth(real_capture, shirt):
    depth, rig = real_capture["capture"]["depth"], real_capture["rig"]
    top = shirt.initial[shirt.initial[:, 2] > np.median(shirt.initial[:, 2])]  # the upper (front) panel's vertices
    seen = O.visible_from_camera(top, depth, rig)
    assert seen.mean() > 0.9
    c = shirt.initial[:, :2].mean(axis=0)
    inner = top[np.linalg.norm(top[:, :2] - c, axis=1) < 0.08].copy()  # well inside the outline
    inner[:, 2] = 0.0005  # under both panels, just above the table
    assert len(inner) > 20 and not O.visible_from_camera(inner, depth, rig).any()
    assert not O.visible_from_camera(np.array([[5.0, 5.0, 0.0]]), depth, rig).any()  # outside the image


def test_keypoint_labels_are_the_keypoint_vertices_and_what_the_rendered_camera_sees(real_capture, shirt):
    """Policy 1's labels (privileged, never an input): each of flat_shirt.FOLD_KEYPOINTS' vertex positions in the state,
    and whether the camera that rendered the capture sees it (`visible_from_camera` on the capture's depth)."""
    ids = O.keypoint_vertices(shirt)
    assert len(ids) == len(fs.FOLD_KEYPOINTS) == 10
    assert ids[fs.FOLD_KEYPOINTS.index("collar_back")] == shirt.keypoints["collar_back"]["back"]  # it has no front vertex
    assert ids[fs.FOLD_KEYPOINTS.index("hem_left")] == shirt.keypoints["hem_left"]["front"]
    fake = FixedRenderer(real_capture["capture"])
    cam = O.SimCamera(shirt.triangles, O.cloth_uv(shirt), shirt.initial, ap.sample_appearance(SEED), renderer_factory=fake)
    with pytest.raises(RuntimeError):
        cam.keypoint_labels(ids)  # nothing rendered yet
    cam.observe(shirt.initial, 0, O.park_joints())
    xyz, vis = cam.keypoint_labels(ids)  # the state the last capture rendered
    np.testing.assert_array_equal(xyz, shirt.initial[ids])
    assert vis.dtype == bool and vis.all()  # seed 1000's flat start: every keypoint on top or at the outline (measured)
    under = shirt.initial.copy()
    k = fs.FOLD_KEYPOINTS.index("armpit_left")
    under[ids[k]] = [*shirt.initial[:, :2].mean(axis=0), 0.0005]  # under both panels at the shirt's middle
    cam.observe(under, 1, O.park_joints())  # the fixed renderer draws the flat start again: the point is under it
    xyz, vis = cam.keypoint_labels(ids)
    np.testing.assert_array_equal(xyz[k], under[ids[k]])
    assert not vis[k] and vis.sum() == 9


def test_height_scale_and_offset_touch_only_cloth_cells():
    g = np.zeros((2, *DEFAULT_GRID.shape), np.float32)
    g[0, 10:20, 10:20] = 1.0
    g[1, 10:20, 10:20] = 0.004
    np.testing.assert_array_equal(O.randomize_heights(g, O.NOMINAL), g)
    out = O.randomize_heights(g, O.ObsDraw(height_scale=1.1, height_offset_m=0.002))
    np.testing.assert_allclose(out[1, 10:20, 10:20], 0.004 * 1.1 + 0.002, rtol=1e-6)
    assert np.all(out[1][g[0] < 0.5] == 0.0) and np.array_equal(out[0], g[0])
    low = O.randomize_heights(g, O.ObsDraw(height_offset_m=-0.01))
    assert low[1].min() == 0.0  # clipped to the grid's [0, h_max]


def test_the_mask_edge_moves_in_and_out():
    m = np.zeros((40, 40), bool)
    m[10:30, 10:30] = True
    assert np.array_equal(O.move_mask_edge(m, 0), m)
    assert O.move_mask_edge(m, 2).sum() > m.sum() > O.move_mask_edge(m, -2).sum()
    assert np.all(O.move_mask_edge(m, -1) <= m) and np.all(O.move_mask_edge(m, 1) >= m)


def test_randomization_draws_stay_in_their_ranges_and_are_seeded():
    rz = O.ObsRandomization()
    d = rz.draw(O.observation_rng(SEED))
    assert d == rz.draw(O.observation_rng(SEED))
    assert rz.height_scale[0] <= d.height_scale <= rz.height_scale[1]
    assert rz.height_offset_m[0] <= d.height_offset_m <= rz.height_offset_m[1]
    assert all(abs(v) <= rz.pose_error_m for v in d.pose_error_m)
    assert all(abs(v) <= rz.pose_error_deg for v in d.pose_error_deg)
    assert "UNVERIFIED" in rz.to_dict()["status"]


def test_a_pose_error_renders_the_camera_away_from_the_pose_the_pipeline_is_given(real_capture, shirt):
    fake = FixedRenderer(real_capture["capture"])
    cam = O.SimCamera(shirt.triangles, O.cloth_uv(shirt), shirt.initial, ap.sample_appearance(SEED),
                      draw=O.ObsDraw(pose_error_m=(0.006, 0.0, 0.0)), renderer_factory=fake)
    assert np.allclose(np.asarray(cam.true_rig.pose.t) - np.asarray(cam.known_rig.pose.t), [0.006, 0.0, 0.0])
    assert np.allclose(np.asarray(cam.processor.pose.t), np.asarray(cam.known_rig.pose.t))
    nominal = O.SimCamera(shirt.triangles, O.cloth_uv(shirt), shirt.initial, ap.sample_appearance(SEED), renderer_factory=fake)
    assert np.allclose(np.asarray(nominal.true_rig.pose.t), np.asarray(nominal.known_rig.pose.t))


def _first_reserved_seeds():
    import json

    d = json.loads(HELDOUT_PATH.read_text())
    return [int(v["seeds"][0]) for v in d["sets"].values()] + [d["reserved_range"][0]]


@pytest.mark.parametrize("seed", _first_reserved_seeds())
def test_the_observation_streams_refuse_every_reserved_seed(seed):
    with pytest.raises(ReservedSeedError):
        O.observation_rng(seed)
    with pytest.raises(ReservedSeedError):
        ap.sample_appearance(seed)


def test_floating_observations_carry_the_park_pose():
    from training.executor.scene import park_q

    pj = O.park_joints()
    for s, q in park_q().items():
        np.testing.assert_array_equal(pj[s][:6], q)
        assert pj[s][6] == 0.0
