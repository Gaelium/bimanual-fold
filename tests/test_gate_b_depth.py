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


def _order_case():
    """Two layers at about 5 mm and four (lofted) at about 14 mm, plus pixels that sit between them."""
    E = np.full((20, 20), 2, dtype=np.uint8)
    E[:, 10:] = 4
    h = np.where(E == 2, 0.005, 0.014).astype(float)
    h[0, 10:] = 0.009  # four layers that read lower than the midpoint of the two medians (9.5 mm): closer to two
    h[1, :10] = 0.0094  # two layers below the midpoint: still closer to two
    return h, E, np.ones_like(E, dtype=bool)


def test_order_score_reads_the_count_from_the_order_of_heights():
    """Decision 029's reading: a pixel matches if its height is closer to its own count group's median than to any
    other group's; the medians must rise with the count."""
    h, E, inner = _order_case()
    o = gd.order_score(h, E, inner)
    assert o["pixels"] == 400 and o["match"] == 390 and o["medians_increase"]
    g = {x["E"]: x for x in o["groups"]}
    assert g[2]["median_mm"] == pytest.approx(5.0) and g[4]["median_mm"] == pytest.approx(14.0)
    assert g[2]["match"] == 200 and g[4]["match"] == 190
    # a tie does not match; medians that fall with the count fail the order
    h2 = h.copy()
    h2[0, 10:] = 0.0095
    assert gd.order_score(h2, E, inner)["match"] == 390
    inv = gd.order_score(np.where(E == 2, 0.014, 0.005), E, inner)
    assert not inv["medians_increase"] and inv["match"] == 400
    # one group: every pixel is closest to its own median
    one = gd.order_score(np.full((4, 4), 0.01), np.full((4, 4), 3, dtype=np.uint8), np.ones((4, 4), bool))
    assert one["match"] == 16 and one["medians_increase"]
    # only the scored pixels count
    part = inner.copy()
    part[0, :] = False
    assert gd.order_score(h, E, part)["pixels"] == 380


def test_order_summary_pass_rule_and_heights_per_count():
    h, E, inner = _order_case()
    rec = {"seed": 1, "error": None, "order": gd.order_score(h, E, inner), "height_hist_mm": gd.height_histogram(h, E, inner)}
    out = gd.summarize_order([rec, {**rec, "seed": 2}])
    assert out["shirts"] == 2 and out["pixels"] == 800 and out["share_match"] == pytest.approx(0.975)
    assert out["shirts_medians_increase"] == 2 and out["passes"]
    assert out["per_E"][4]["share_match"] == pytest.approx(0.95) and out["per_E"][2]["shirts"] == 2
    assert out["per_E"][2]["height_mm"]["median"] == pytest.approx(5.25) and out["per_E"][4]["height_mm"]["median"] == pytest.approx(14.25)
    low = {**rec, "order": {**rec["order"], "match": 350}}
    assert not gd.summarize_order([low])["passes"]  # 87.5% < 90%
    flat = {**rec, "order": {**rec["order"], "medians_increase": False}}
    assert not gd.summarize_order([rec, flat])["passes"]  # every shirt's medians must rise
    assert gd.summarize_order([{"seed": 3, "error": "no final state"}])["passes"] is False


def test_height_histogram_bins_and_ends():
    E = np.array([[1, 1, 8, 8]], dtype=np.uint8)
    h = np.array([[0.0012, -0.001, 0.2, 0.0301]])
    hist = gd.height_histogram(h, E, np.ones_like(E, dtype=bool))
    assert set(hist) == {1, 8} and sum(hist[1]) == 2 and sum(hist[8]) == 2
    assert hist[1][0] == 1 and hist[8][-1] == 1  # below 0 and above 150 mm land in the end bins
    assert hist[1][int(np.searchsorted(gd.HEIGHT_EDGES_MM, 1.2, side="right"))] == 1


def test_depth_run_records_the_power_state(tmp_path, monkeypatch):
    """A timed run's registry line carries the Mac's power state at its start and end (the task's rule; the flex
    study measured 15-17% slower on battery). The render is stubbed: no MuJoCo rendering here."""
    import json

    src = tmp_path / "runs" / "SRC"
    (src / "traj").mkdir(parents=True)
    (src / "episodes.jsonl").write_text(json.dumps({"seed": 20000, "kind": "fold", "metric": {"success": True}}) + "\n")
    np.savez(src / "traj" / "20000.npz", phases=np.array(["start_settle"]), positions=np.zeros((1, 3, 3), np.float32))
    (tmp_path / "experiments").mkdir()
    (tmp_path / "experiments" / "registry.jsonl").write_text("")
    (tmp_path / "media" / "clips").mkdir(parents=True)
    (tmp_path / "media" / "manifest.csv").write_text("")
    h, E, inner = _order_case()

    def stub(seed, traj, pose, mode, K, keep=False):
        r = {"seed": seed, "error": None, "calibration": {"z1_m": 0.002, "pitch_m": 0.0025, "offset_m": 0.0005},
             "start_D_equals_E_on_E2": 1.0, "interior": {"pixels": 400, "equal": 400, "within_1": 400},
             "cloth": {"pixels": 400, "equal": 400, "within_1": 400},
             "confusion_E_D": np.zeros((gd.MAX_LAYERS + 1,) * 2, int).tolist(), "target_core": {"E_mode": 4},
             "excess_hist_mm": {"counts": np.zeros((gd.MAX_LAYERS + 1, len(gd.EXCESS_EDGES_MM) + 1), int).tolist()},
             "order": gd.order_score(h, E, inner), "height_hist_mm": gd.height_histogram(h, E, inner)}
        if keep:
            r["_arrays"] = {"depth": (0.94 - h).astype(np.float32), "E": E, "D": E, "interior": inner}
        return r

    monkeypatch.setattr(gd, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(gd, "episode_depth", stub)
    monkeypatch.setattr(gd.sweep, "_raw_root", lambda: None)
    monkeypatch.setattr(gd.sweep, "power_state", lambda: "AC Power; 100%; charged")
    import tools.robot_sim as trs

    monkeypatch.setattr(trs, "run_record_fields", lambda root: {"bimanual_fold_commit": "a" * 40, "robot_sim_commit": "b" * 40,
                                                                "robot_sim_matches_lock": True, "dirty": True})
    assert gd.main(["--source-run", "SRC", "--episodes", "1"]) == 0
    line = json.loads((tmp_path / "experiments" / "registry.jsonl").read_text().splitlines()[-1])
    assert line["power"] == {"start": "AC Power; 100%; charged", "end": "AC Power; 100%; charged"}
    assert line["metrics"]["order"]["passes"] and line["gate"] is None  # a dirty run decides nothing
    summ = json.loads(next((tmp_path / "runs").glob("*-B-gate-depth/summary.json")).read_text())
    assert summ["power"]["start"] == "AC Power; 100%; charged"


def test_depth_run_decides_only_over_the_protocol_s_50_fold_shirts(tmp_path, monkeypatch):
    """A depth run decides B-layering-depth only when it scored the protocol's shirts: the first 50 fold episodes, seeds
    20000-20049, each scored. A smoke run of fewer shirts decides nothing, even on a clean tree and passing, as the
    runner records its own smoke runs (PR #17, fourth review: `gate_b score` had the same fault)."""
    import json

    import tools.robot_sim as trs

    src = tmp_path / "runs" / "SRC"
    (src / "traj").mkdir(parents=True)
    (src / "episodes.jsonl").write_text("".join(json.dumps({"seed": s, "kind": "fold", "metric": {"success": True}}) + "\n"
                                                for s in range(20000, 20051)))
    for s in range(20000, 20051):
        np.savez(src / "traj" / f"{s}.npz", phases=np.array(["start_settle"]), positions=np.zeros((1, 3, 3), np.float32))
    (tmp_path / "experiments").mkdir()
    (tmp_path / "experiments" / "registry.jsonl").write_text("")
    _register(tmp_path, "SRC")  # the fold run registered clean (else: test_depth_run_decides_nothing_from_a_dirty_or_unregistered_source_run)
    (tmp_path / "media" / "clips").mkdir(parents=True)
    (tmp_path / "media" / "manifest.csv").write_text("")
    h, E, inner = _order_case()
    broken = set()

    def stub(seed, traj, pose, mode, K, keep=False):
        if seed in broken:
            return {"seed": seed, "error": "render failed"}
        r = {"seed": seed, "error": None, "calibration": {"z1_m": 0.002, "pitch_m": 0.0025, "offset_m": 0.0005},
             "start_D_equals_E_on_E2": 1.0, "interior": {"pixels": 400, "equal": 400, "within_1": 400},
             "cloth": {"pixels": 400, "equal": 400, "within_1": 400},
             "confusion_E_D": np.zeros((gd.MAX_LAYERS + 1,) * 2, int).tolist(), "target_core": {"E_mode": 4},
             "excess_hist_mm": {"counts": np.zeros((gd.MAX_LAYERS + 1, len(gd.EXCESS_EDGES_MM) + 1), int).tolist()},
             "order": gd.order_score(h, E, inner), "height_hist_mm": gd.height_histogram(h, E, inner)}
        if keep:
            r["_arrays"] = {"depth": (0.94 - h).astype(np.float32), "E": E, "D": E, "interior": inner}
        return r

    monkeypatch.setattr(gd, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(gd, "episode_depth", stub)
    monkeypatch.setattr(gd.sweep, "_raw_root", lambda: None)
    monkeypatch.setattr(gd.sweep, "power_state", lambda: "AC Power; 100%; charged")
    monkeypatch.setattr(trs, "run_record_fields", lambda root: {"bimanual_fold_commit": "a" * 40, "robot_sim_commit": "b" * 40,
                                                                "robot_sim_matches_lock": True, "dirty": False})

    def last():
        return json.loads((tmp_path / "experiments" / "registry.jsonl").read_text().splitlines()[-1])

    assert gd.main(["--source-run", "SRC", "--episodes", "2"]) == 0  # a smoke run: two shirts
    assert last()["metrics"]["order"]["passes"] and last()["gate"] is None and "decides nothing" in last()["notes"]
    assert gd.main(["--source-run", "SRC"]) == 0  # the protocol's 50
    line = last()
    assert line["seeds"] == list(range(20000, 20050)) and line["gate"] == "B-layering-depth"
    assert "decides nothing" not in line["notes"]
    broken.add(20007)  # one of the 50 not scored: the run scores 20050 in its place, not the protocol's shirts
    assert gd.main(["--source-run", "SRC"]) == 0
    assert last()["seeds"] == list(range(20000, 20051)) and last()["gate"] is None


def _register(root, run_id, **over):
    """A registry line for a finished Gate B fold run, as the runner writes it: a clean tree, the depth run's robot-sim
    commit ("b" * 40 in these tests), the candidate as it reads now; `over` changes its fields."""
    import json

    from training.cloth import gate_b, sweep

    cand = json.loads(json.dumps(sweep.candidate_record(gate_b.GATE_CONFIG), default=float))
    line = {"run_id": run_id, "kind": "eval", "phase": "B", "gate": None, "bimanual_fold_commit": "c" * 40,
            "robot_sim_commit": "b" * 40, "robot_sim_matches_lock": True, "dirty": False,
            "config": {"candidate": gate_b.GATE_CONFIG, "candidate_record": cand}}
    with (root / "experiments" / "registry.jsonl").open("a") as f:
        f.write(json.dumps({**line, **over}) + "\n")


def _depth_setup(tmp_path, monkeypatch, n_seeds=50):
    """A temporary repo with an unregistered fold run SRC of `n_seeds` fold shirts from 20000, on a clean tree at
    robot-sim "b" * 40, the render stubbed; returns a reader of the last registry line."""
    import json

    import tools.robot_sim as trs

    src = tmp_path / "runs" / "SRC"
    (src / "traj").mkdir(parents=True)
    (src / "episodes.jsonl").write_text("".join(json.dumps({"seed": s, "kind": "fold", "metric": {"success": True}}) + "\n"
                                                for s in range(20000, 20000 + n_seeds)))
    for s in range(20000, 20000 + n_seeds):
        np.savez(src / "traj" / f"{s}.npz", phases=np.array(["start_settle"]), positions=np.zeros((1, 3, 3), np.float32))
    (tmp_path / "experiments").mkdir()
    (tmp_path / "experiments" / "registry.jsonl").write_text("")
    (tmp_path / "media" / "clips").mkdir(parents=True)
    (tmp_path / "media" / "manifest.csv").write_text("")
    h, E, inner = _order_case()

    def stub(seed, traj, pose, mode, K, keep=False):
        r = {"seed": seed, "error": None, "calibration": {"z1_m": 0.002, "pitch_m": 0.0025, "offset_m": 0.0005},
             "start_D_equals_E_on_E2": 1.0, "interior": {"pixels": 400, "equal": 400, "within_1": 400},
             "cloth": {"pixels": 400, "equal": 400, "within_1": 400},
             "confusion_E_D": np.zeros((gd.MAX_LAYERS + 1,) * 2, int).tolist(), "target_core": {"E_mode": 4},
             "excess_hist_mm": {"counts": np.zeros((gd.MAX_LAYERS + 1, len(gd.EXCESS_EDGES_MM) + 1), int).tolist()},
             "order": gd.order_score(h, E, inner), "height_hist_mm": gd.height_histogram(h, E, inner)}
        if keep:
            r["_arrays"] = {"depth": (0.94 - h).astype(np.float32), "E": E, "D": E, "interior": inner}
        return r

    monkeypatch.setattr(gd, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(gd, "episode_depth", stub)
    monkeypatch.setattr(gd.sweep, "_raw_root", lambda: None)
    monkeypatch.setattr(gd.sweep, "power_state", lambda: "AC Power; 100%; charged")
    monkeypatch.setattr(trs, "run_record_fields", lambda root: {"bimanual_fold_commit": "a" * 40, "robot_sim_commit": "b" * 40,
                                                                "robot_sim_matches_lock": True, "dirty": False})
    return lambda: json.loads((tmp_path / "experiments" / "registry.jsonl").read_text().splitlines()[-1])


def test_depth_run_decides_nothing_from_a_dirty_or_unregistered_source_run(tmp_path, monkeypatch, capsys):
    """PR #17's fifth review: a depth run renders its source run's trajectory logs, so it decides B-layering-depth only
    when that fold run has a registry line from a clean tree at the depth run's robot-sim commit, recording the
    candidate as it reads now (`gate_b.source_provenance`), even over the protocol's 50 shirts on a clean tree. A
    `--no-record` run prints the gate it would decide and writes no line."""
    last = _depth_setup(tmp_path, monkeypatch)
    reg = tmp_path / "experiments" / "registry.jsonl"
    assert gd.main(["--source-run", "SRC"]) == 0  # SRC was a --no-record run: no line
    line = last()
    assert line["seeds"] == list(range(20000, 20050)) and line["metrics"]["order"]["passes"]
    assert line["gate"] is None and "decides nothing (source run SRC unregistered)" in line["notes"]
    assert not line["metrics"]["source_run_provenance"]["ok"]
    reg.write_text("")
    _register(tmp_path, "SRC", dirty=True)
    assert gd.main(["--source-run", "SRC"]) == 0
    assert last()["gate"] is None and "decides nothing (source run SRC dirty)" in last()["notes"]
    reg.write_text("")
    _register(tmp_path, "SRC", robot_sim_commit="c" * 40)
    assert gd.main(["--source-run", "SRC"]) == 0
    assert last()["gate"] is None and "source run SRC at robot-sim ccccccc, not bbbbbbb" in last()["notes"]
    reg.write_text("")
    _register(tmp_path, "SRC")
    capsys.readouterr()
    assert gd.main(["--source-run", "SRC", "--no-record"]) == 0
    assert '"gate": "B-layering-depth"' in capsys.readouterr().out and len(reg.read_text().splitlines()) == 1
    assert gd.main(["--source-run", "SRC"]) == 0
    line = last()
    assert line["gate"] == "B-layering-depth" and line["metrics"]["source_run_provenance"]["ok"]
    assert "decides nothing" not in line["notes"]
