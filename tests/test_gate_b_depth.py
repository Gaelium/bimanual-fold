"""Gate B depth render and layer count (training/cloth/gate_b_depth.py, decision 029)."""

from __future__ import annotations

import numpy as np
import pytest

from training.cloth import gate_b_depth as gd
from training.cloth.scene import SceneConfig
from training.studies.camera import zed
from training.studies.camera.pose import StereoPose


def _square(x0, x1, y0, y1, z, n=8):
    xs, ys = np.linspace(x0, x1, n), np.linspace(y0, y1, n)
    X, Y = np.meshgrid(xs, ys)
    pts = np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, z)])
    tris = []
    for j in range(n - 1):
        for i in range(n - 1):
            a = j * n + i
            tris += [[a, a + 1, a + n + 1], [a, a + n + 1, a + n]]
    return pts, np.array(tris)


def test_camera_is_the_rig_zed_left_straight_down():
    pose, mode, K = gd.load_camera()
    assert (mode.width, mode.height) == (2208, 1242)
    assert np.allclose(pose.left, [-0.0365, 0.0, 0.94]) and np.allclose(pose.R[:, 2], [0, 0, -1])
    u, v, z = pose.project(np.array([[pose.left[0], 0.0, 0.0]]), K)
    assert u[0] == pytest.approx(K[0, 2]) and v[0] == pytest.approx(K[1, 2]) and z[0] == pytest.approx(0.94)


def test_layer_count_image_counts_stacked_sheets_once_each():
    pose, mode, K = gd.load_camera()
    a, ta = _square(-0.1, 0.1, -0.1, 0.1, 0.002)
    b, tb = _square(-0.05, 0.15, -0.05, 0.05, 0.004)
    pts = np.vstack([a, b])
    tris = np.vstack([ta, tb + len(a)])
    E = gd.layer_count_image(pts, tris, pose, K, (mode.height, mode.width))
    def at(x, y):
        u, v, _ = pose.project(np.array([[x, y, 0.003]]), K)
        return int(E[int(round(v[0])), int(round(u[0]))])
    assert at(-0.08, 0.08) == 1 and at(0.0, 0.0) == 2 and at(0.13, 0.0) == 1 and at(0.3, 0.3) == 0
    # interior pixels of one sheet are never double counted along its own diagonals
    u, v, _ = pose.project(a, K)
    inside = E[int(v.min()) + 5:int(v.max()) - 5, int(u.min()) + 5:int(u.min()) + 40]
    assert inside.max() <= 2 and inside.min() >= 1


def test_depth_count_and_calibration_on_a_synthetic_stack():
    cam_h = 0.94
    cal = {"z1_m": 0.0018, "pitch_m": 0.0023, "offset_m": 0.0005}
    heights = np.array([0.0, cal["z1_m"] + cal["offset_m"], cal["z1_m"] + cal["offset_m"] + 3 * cal["pitch_m"] + 0.0009,
                        cal["z1_m"] + cal["offset_m"] + 7 * cal["pitch_m"] - 0.001])
    D = gd.depth_count((cam_h - heights).astype(np.float32)[None, :], cal, cam_h)[0]
    assert list(D) == [0, 1, 4, 8]
    panel = np.array([gd.BACK] * 4 + [gd.FRONT] * 4)
    pos = np.zeros((8, 3))
    pos[:4, 2], pos[4:, 2] = 0.0018, 0.0041
    depth = np.full((4, 4), cam_h - 0.0046, dtype=np.float32)
    E = np.full((4, 4), 2, dtype=np.uint8)
    c = gd.calibrate(pos, depth, E, panel, cam_h)
    assert c["z1_m"] == pytest.approx(0.0018) and c["pitch_m"] == pytest.approx(0.0023) and c["offset_m"] == pytest.approx(0.0005, abs=1e-6)


def test_interior_mask_drops_pixels_near_a_change_in_count():
    E = np.zeros((60, 60), dtype=np.uint8)
    E[10:50, 10:50] = 2
    E[10:50, 30:50] = 4
    m = gd.interior_mask(E, half=3)
    assert m[30, 20] and m[30, 40] and not m[30, 29] and not m[30, 31] and not m[11, 20] and not m[5, 5]


def test_score_and_summary_pass_rule():
    E = np.full((10, 10), 4, dtype=np.uint8)
    D = E.copy()
    D[0, :] = 3  # 10% wrong
    inner = np.ones_like(E, dtype=bool)
    s = gd.score(E, D, inner)
    assert s["interior"] == {"pixels": 100, "equal": 90, "within_1": 100}
    rec = {"seed": 1, "error": None, "interior": s["interior"], "cloth": s["cloth"], "confusion_E_D": s["confusion_E_D"].tolist(),
           "calibration": {"z1_m": 0.0018, "pitch_m": 0.0023, "offset_m": 0.0}, "start_D_equals_E_on_E2": 1.0,
           "target_core": {"E_mode": 4},
           "excess_hist_mm": {"counts": gd.excess_histogram(np.full(E.shape, 0.0018 + 0.0005 + 3 * 0.0023 + 0.0042), E, inner,
                                                            {"z1_m": 0.0018, "pitch_m": 0.0023, "offset_m": 0.0005}).tolist()}}
    out = gd.summarize([rec])
    assert out["interior"]["share_equal"] == pytest.approx(0.9) and out["passes"]
    assert out["per_E"][4]["excess_median_mm"] == pytest.approx(4.5) and out["excess_mm"]["median"] == pytest.approx(4.5)
    D[1, :] = 5
    s2 = gd.score(E, D, inner)
    out2 = gd.summarize([{**rec, "interior": s2["interior"], "cloth": s2["cloth"], "confusion_E_D": s2["confusion_E_D"].tolist()}])
    assert not out2["passes"] and out2["per_E"][4]["equal"] == 80


def test_flat_start_renders_two_layers(tmp_path):
    """The rendered flat start of a Gate B garment (no wrinkles, no tuck, no physics: decision 027's stacked start, back
    2 mm up and front 5 mm above it) reads two layers wherever the mesh has two."""
    from training.cloth import gate_b, sweep
    from training.cloth.scripted_fold import seeded_garment

    pose, mode, K = gd.load_camera()
    seed = 20000
    mesh = seeded_garment(seed, perturbation=False, tuck=False, mesh_config=sweep.candidate_mesh(gate_b.GATE_CONFIG))
    cfg, _, _ = gate_b.gate_scene(seed)
    model = gd.render_model(mesh, cfg, pose, mode)
    x = mesh.initial
    d = gd.render_depth(model, x, mode)
    assert d.shape == (1242, 2208) and d.dtype == np.float32
    E = gd.layer_count_image(x, mesh.triangles, pose, K, (mode.height, mode.width))
    assert (E == 2).sum() > 100000 and E.max() <= 4
    # the table: rendered depth equals the camera height where no cloth is (decision 008's check)
    u, v, _ = pose.project(np.array([[0.0, -0.38, 0.0]]), K)
    assert d[int(round(v[0])), int(round(u[0]))] == pytest.approx(0.94, abs=2e-4)
    cal = gd.calibrate(x, d, E, mesh.vertex_panel, float(pose.left[2]))
    assert cal["z1_m"] == pytest.approx(0.002, abs=2e-4) and cal["pitch_m"] == pytest.approx(0.005, abs=2e-4)
    D = gd.depth_count(d, cal, float(pose.left[2]))
    inner = gd.interior_mask(E)
    assert np.mean(D[inner & (E == 2)] == 2) > 0.95
    core = gd.target_core_mask(mesh, pose, K, (mode.height, mode.width))
    assert core.sum() > 50000 and np.all(E[core] >= 1)


def test_excess_histogram_bins_and_ends():
    cal = {"z1_m": 0.002, "pitch_m": 0.0025, "offset_m": 0.0005}
    E = np.array([[1, 2, 8, 8, 8]], dtype=np.uint8)
    nominal = np.array([0.0025, 0.005, 0.02, 0.02, 0.02])
    h = (nominal + np.array([0.0003, -0.0012, 0.0151, -0.5, 0.5]))[None, :]
    hist = gd.excess_histogram(h, E, np.ones_like(E, dtype=bool), cal)
    edges = gd.EXCESS_EDGES_MM
    assert hist.sum() == 5
    assert hist[1, int(np.searchsorted(edges, 0.3, side="right"))] == 1  # +0.3 mm in [0, 1)
    assert hist[2, int(np.searchsorted(edges, -1.2, side="right"))] == 1  # -1.2 mm in [-2, -1)
    assert hist[8, 0] == 1 and hist[8, -1] == 1  # far below and far above land in the end bins
    assert gd._hist_quantile(hist[1], 0.5) == pytest.approx(0.5)
    assert gd._hist_quantile(hist[8], 0.0) == edges[0] and gd._hist_quantile(np.zeros(len(edges) + 1, int), 0.5) is None
