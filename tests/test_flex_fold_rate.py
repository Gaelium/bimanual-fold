"""The flex fold-rate item (Connor, 4 Dec 2026): Connor's test candidate, the paired test, ideal kinematic folds, where
the IoU is lost, and episodes with step-boundary states (training/cloth/fold_rate.py)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from training.cloth import fold_rate as fr
from training.cloth import scripted_fold as sf
from training.cloth import sweep
from training.cloth.scene import SceneConfig, with_overrides
from training.eval import fold_metric
from training.garment import flat_shirt as fs
from training.garment.mesh import MeshConfig


# --- Connor's test candidate -----------------------------------------------------------------------------------------

def test_connors_candidate_is_the_gate_b_cloth_with_cloth_cloth_friction_only():
    """emp256_m0.5_2k already has elliptic cones (from elliptic_margin); what Connor's test changes is the cloth-cloth
    contacts' condim, 1 (frictionless) -> 3, so decision 026's 0.404 (already in the record) acts. Nothing else."""
    gate, _ = sweep.candidate("emp256_m0.5_2k")
    mu, script = sweep.candidate("emp256_m0.5_2k_mu")
    assert gate.cone == mu.cone == "elliptic"
    assert gate.cloth_condim == 1 and mu.cloth_condim == 3
    assert gate.friction_cloth == mu.friction_cloth == pytest.approx(0.404)
    assert mu.to_dict() | {"cloth_condim": 1} == gate.to_dict()
    assert script == sweep.candidate("emp256_m0.5_2k")[1]
    assert sweep.candidate_mesh("emp256_m0.5_2k_mu") == sweep.candidate_mesh("emp256_m0.5_2k") == MeshConfig(target_vertices=2000)


def test_arena_variant_differs_from_connors_candidate_only_in_the_arena():
    """At 64 MB, 39 of 50 episodes of emp256_m0.5_2k_mu overflowed MuJoCo's constraint buffer (run
    20261204-192313-B-flex-fold-rate); the arena variant changes <size memory> and nothing else."""
    mu, s1 = sweep.candidate("emp256_m0.5_2k_mu")
    big, s2 = sweep.candidate("emp256_m0.5_2k_mu_mem256")
    assert mu.memory_mb == 64 and big.memory_mb == 256
    assert big.to_dict() | {"memory_mb": 64} == mu.to_dict() and s1 == s2
    assert sweep.candidate_mesh("emp256_m0.5_2k_mu_mem256") == sweep.candidate_mesh("emp256_m0.5_2k_mu")
    assert 'size memory="256M"' in __import__("training.cloth.scene", fromlist=["scene_xml"]).scene_xml(
        sf.seeded_garment(1000, tuck=False), big)


def test_arena_overflow_clears_every_constraint_row_of_the_step():
    """What the pinned MuJoCo does on a step whose constraint rows do not fit the arena (mjWARN_CNSTRFULL, as in 39 of
    the 50 episodes of run 20261204-192313-B-flex-fold-rate): it does not stop adding rows; arenaAllocEfc warns and
    calls mj_clearEfc, so that step has no constraint row and no constraint force at all (every contact, the plane's
    included, and every equality), while the contact list itself is kept. Toy scene: 400 overlapping spheres at
    condim 3 with an elliptic cone on a plane, and one connect equality."""
    import mujoco

    bodies = "".join(f'<body name="b{i}" pos="{(i % 20) * 0.04} {(i // 20) * 0.04} 0.02"><freejoint/>'
                     f'<geom type="sphere" size="0.021" condim="3"/></body>' for i in range(400))

    def steps(memory: str) -> list[tuple[int, int, float, int]]:
        m = mujoco.MjModel.from_xml_string(
            f'<mujoco><size memory="{memory}"/><option cone="elliptic"/><worldbody><geom type="plane" size="2 2 0.1"/>'
            f'{bodies}</worldbody><equality><connect body1="b0" body2="b1" anchor="0.02 0 0"/></equality></mujoco>')
        d = mujoco.MjData(m)
        out = []
        for _ in range(3):
            mujoco.mj_step(m, d)
            out.append((d.ncon, d.nefc, float(np.abs(d.qfrc_constraint).max()),
                        int(d.warning[mujoco.mjtWarning.mjWARN_CNSTRFULL].number)))
        return out

    fits, overflows = steps("64M"), steps("3M")
    for (ncon, nefc, force, warned), (ncon_small, nefc_small, force_small, warned_small) in zip(fits, overflows):
        assert ncon == ncon_small > 400 and nefc == 3 * ncon + 3 and force > 0 and warned == 0  # every row fits
        assert nefc_small == 0 and force_small == 0.0  # the overflowing step keeps its contacts but no row of any kind
    assert [w for *_, w in overflows] == [1, 2, 3]  # one warning per overflowing step


@pytest.mark.parametrize("name, ratio", [("emp256_m0.5_2k_hem_arc0.4", 0.4), ("emp256_m0.5_2k_hem_arc0.2", 0.2)])
def test_hem_arc_variants_change_only_the_hem_folds_arc(name, ratio):
    """The script variants keep the Gate B cloth exactly and change the hem fold's arc height only."""
    gate_cfg, gate_script = sweep.candidate("emp256_m0.5_2k")
    cfg, script = sweep.candidate(name)
    assert cfg.to_dict() == gate_cfg.to_dict() and cfg.hash() == gate_cfg.hash()
    assert sweep.candidate_mesh(name) == sweep.candidate_mesh("emp256_m0.5_2k")
    assert script.to_dict() == {**gate_script.to_dict(), "hem_arc_height_ratio": ratio}
    assert script.carry(sf.HEM_STEP) == (gate_script.carry_speed, ratio)
    assert script.carry("left_side") == gate_script.carry("left_side") == (0.30, 0.8)


def test_new_candidates_leave_every_recorded_stage_default_alone(monkeypatch):
    """The grid stage still runs decision 028's 39 candidates as its runs had them, and no layer stage picks up the new one."""
    assert len(sweep.GRID_CANDIDATES) == 39 and "emp256_m0.5_2k_mu" not in sweep.GRID_CANDIDATES
    assert not set(sweep.FOLD_RATE_CANDIDATES) & set(sweep.LAYER_CANDIDATES)
    got = {}

    class Stop(Exception):
        pass

    def fake_run(stage, configs, *a, **k):
        got[stage] = configs
        raise Stop

    monkeypatch.setattr(sweep, "run", fake_run)
    for stage in ("grid", "screen", "layer-grid"):
        with pytest.raises(Stop):
            sweep.main([stage, "--processes", "2", "--no-record"])
        assert "emp256_m0.5_2k_mu" not in got[stage]
    assert got["grid"] == list(sweep.GRID_CANDIDATES)


def test_default_seeds_pair_with_decision_028s_grid_and_avoid_gate_b():
    assert fr.SEEDS == sweep.STAGE_SEEDS["grid"] == sweep.STAGE_SEEDS["layer-grid"] == (1000, 50)
    lo, n = fr.SEEDS
    assert lo + n <= 20000  # Gate B's paired seeds are 20000-21999 (decision 029); the held-out range is far above


# --- success conditions and the paired test --------------------------------------------------------------------------

def _rec(seed, success, iou_ok=None, area_ok=True, ok=True):
    iou_ok = success if iou_ok is None else iou_ok
    return {"seed": seed, "ok": ok, "metric": {"success": success, "iou_ok": iou_ok, "area_ok": area_ok,
                                               "on_table_ok": True, "steps_ok": True}}


def test_condition_table_counts_each_failing_combination():
    rs = [_rec(1, True), _rec(2, False), _rec(3, False, area_ok=False), _rec(4, False, iou_ok=True, area_ok=False)]
    t = fr.condition_table(rs)
    assert t["success"] == 1 and t["episodes"] == 4
    assert t["combinations"] == {"iou_ok": 1, "iou_ok+area_ok": 1, "area_ok": 1, "success": 1}
    assert t["failing"] == {"iou_ok": 2, "area_ok": 2, "on_table_ok": 0, "steps_ok": 0}
    assert not t["every_failure_fails_iou"]
    assert fr.condition_table(rs[:3])["every_failure_fails_iou"]


def test_paired_exact_test_on_discordant_seeds():
    new = {s: s < 8 for s in range(10)}  # 8 successes
    ref = {s: s in (0, 9) for s in range(10)}  # 2 successes: seed 0 both, seed 9 lost, seeds 1-7 gained
    p = fr.paired(new, ref)
    assert (p["gained"], p["lost"], p["new_success"], p["ref_success"]) == (7, 1, 8, 2)
    assert p["p_exact"] == pytest.approx(2 * 9 / 256)  # two-sided binomial, k = 1 of n = 8
    assert fr.paired({1: True}, {1: True})["p_exact"] == 1.0
    with pytest.raises(ValueError):
        fr.paired({1: True}, {2: True})


# --- ideal kinematic folds -------------------------------------------------------------------------------------------

def test_fold_once_mirrors_the_moving_side_and_stacks_it_on_top():
    x = np.array([[-0.3, 0.0, 0.002], [-0.2, 0.0, 0.005], [0.0, 0.0, 0.002]])
    out = fr.fold_once(x, 0, -0.1, -1.0, thickness=0.001)
    assert out[:, 0] == pytest.approx([0.1, 0.0, 0.0])
    assert out[2] == pytest.approx(x[2])  # the fixed side does not move
    top = 0.005
    assert out[0, 2] == pytest.approx(2 * top + 0.001 - 0.002) and out[1, 2] == pytest.approx(2 * top + 0.001 - 0.005)
    assert out[0, 2] > out[1, 2] > top  # the moving layers' order reverses, above the stack


def test_ideal_fold_lines_are_the_scripted_folds():
    """The ideal folds mirror across the same lines the scripted fold picks and places across (decision 005)."""
    mesh = sf.seeded_garment(1000, tuck=False)
    lines = fr.fold_lines(mesh.params)
    rs = fr.rest_shirt(mesh)
    plan = sf.plan_steps(mesh, rs, sf.FoldScript())
    for (axis, value, side), (name, picks, places) in zip(lines, plan):
        for g, v in picks.items():
            pick = rs[v, :2]
            mirrored = pick.copy()
            mirrored[axis] = 2 * value - pick[axis]
            if name == "hem_up":  # the hem picks are the hem vertices nearest the strip's corners, within one edge
                assert np.linalg.norm(mirrored - places[g]) <= 2 * mesh.edge_length
            else:
                assert mirrored == pytest.approx(places[g], abs=1e-9)


def test_ideal_fold_of_the_flat_shirt_lands_on_the_target_and_passes():
    mesh = sf.seeded_garment(1000, tuck=False)
    cfg = SceneConfig()
    rect = fs.target_rect(mesh.params)
    for band in (False, True):
        fin = fr.ideal_fold(mesh, None, band)
        local = fr.to_shirt(mesh, fin)
        assert local[:, 1].min() >= -1e-9  # the hem fold leaves nothing below its line
        if band:
            assert local[:, 0].min() >= rect.xmin - 1e-9 and local[:, 0].max() <= rect.xmax + 1e-9
        m = fr.score(mesh, fin, cfg)
        assert m["success"] and m["iou"] > 0.9


def test_score_is_run_episodes_metric():
    """fold_rate.score must call fold_metric.evaluate exactly as scripted_fold.run_episode does."""
    mesh = sf.seeded_garment(1001)
    cfg = SceneConfig()
    pose = sf.start_pose(mesh)
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    d = mesh.rest[:, :2] - np.array([pose.x, pose.y])
    rest = np.column_stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], mesh.rest[:, 2]])
    hx, hy = cfg.table_half
    want = fold_metric.evaluate(mesh.initial, mesh.triangles, rest, mesh.params, pose, (-hx, hx, -hy, hy), 3)
    assert fr.score(mesh, mesh.initial, cfg) == want


# --- where the IoU is lost -------------------------------------------------------------------------------------------

def test_iou_loss_sums_to_one_minus_the_metrics_iou():
    mesh = sf.seeded_garment(1002)
    cfg = SceneConfig()
    for pos in (fr.ideal_fold(mesh), fr.ideal_fold(mesh, mesh.initial), mesh.initial):
        loss = fr.iou_loss(mesh, pos, cfg)
        assert loss["iou"] == pytest.approx(fr.score(mesh, pos, cfg)["iou"], abs=1e-12)
        assert sum(loss["loss"].values()) == pytest.approx(1.0 - loss["iou"], abs=1e-9)


def test_iou_loss_charges_a_shift_to_the_edges_it_crosses():
    """The ideal fold moved 3 cm in +x: cloth past the right edge, target uncovered at the left edge, about 3 cm."""
    mesh = sf.seeded_garment(1003, tuck=False)
    cfg = SceneConfig()
    pose = sf.start_pose(mesh)
    shift = np.array([math.cos(pose.yaw), math.sin(pose.yaw), 0.0]) * 0.03
    loss = fr.iou_loss(mesh, fr.ideal_fold(mesh, None, band=True) + shift, cfg)
    assert loss["loss"]["right"] > 0.05 and loss["loss"]["left"] > 0.05
    assert loss["loss"]["right"] > 5 * loss["loss"]["bottom"]
    assert loss["reach_max_m"]["right"] == pytest.approx(0.03, abs=0.003)
    assert loss["missed_by_edge_m2"]["left"] > 0.9 * 0.03 * fs.target_rect(mesh.params).height


def test_side_overflow_counts_cloth_past_each_side_line_by_half():
    """The ideal fold moved 3 cm in +x: about 3 cm x the target's height past the right line, above the hem-fold line;
    nothing past the left line and nothing below y = 0. Unfolded, the right half lies past the right line in both halves."""
    mesh = sf.seeded_garment(1003, tuck=False)
    cfg = SceneConfig()
    pose = sf.start_pose(mesh)
    rect = fs.target_rect(mesh.params)
    shift = np.array([math.cos(pose.yaw), math.sin(pose.yaw), 0.0]) * 0.03
    o = fr.side_overflow(mesh, fr.ideal_fold(mesh, None, band=True) + shift, cfg)
    assert o["upper_right_m2"] == pytest.approx(0.03 * rect.height, rel=0.15)
    assert o["upper_right_p95_m"] == pytest.approx(0.03, abs=0.004)
    assert o["upper_left_m2"] < 5e-4 and o["lower_left_m2"] < 5e-4 and o["lower_right_m2"] < 5e-4
    flat = fr.side_overflow(mesh, fr.to_world(mesh, fr.rest_shirt(mesh)), cfg)
    for half in ("lower", "upper"):
        for side in ("left", "right"):
            assert flat[f"{half}_{side}_m2"] > 0.01 and flat[f"{half}_{side}_p95_m"] > 0.05


def test_landing_measures_along_the_pick_to_place_direction():
    """A state where every picked vertex sits 1 cm short of its place (toward its pick) reads along = -1 cm."""
    mesh = sf.seeded_garment(1004, tuck=False)
    rs = fr.rest_shirt(mesh)
    plan = sf.plan_steps(mesh, rs, sf.FoldScript())
    states = {"start_settle": mesh.rest.copy()}
    x = rs.copy()
    for name, picks, places in plan:
        before = x.copy()
        for g, v in picks.items():
            u = places[g] - before[v, :2]
            x[v, :2] = places[g] - 0.01 * u / np.linalg.norm(u)
        states[f"{name}:carry"] = states[f"{name}:settle"] = fr.to_world(mesh, x)
    out = fr.landing(mesh, states)
    assert set(out) == set(fr.FOLDS)
    for rec in out.values():
        for g in rec.values():
            assert g["along_m"] == pytest.approx(-0.01, abs=1e-9) and g["across_m"] == pytest.approx(0.0, abs=1e-9)
            assert g["slide_m"] == pytest.approx(0.0, abs=1e-12)


# --- episodes with step-boundary states ------------------------------------------------------------------------------

FAST = sf.FoldScript(start_settle=0.05, approach_height=0.02, descend_speed=0.4, close_time=0.05, carry_speed=2.0,
                     release_time=0.03, rise_time=0.03, settle_time=0.05, final_settle=0.05)
CFG = with_overrides(SceneConfig(), timestep=0.01)


def test_boundary_recorder_keeps_every_phase_and_changes_nothing():
    mesh = sf.seeded_garment(7, tuck=False)
    plain = sf.run_episode(mesh, CFG, FAST, rng=sf.episode_rng(7))
    rec = fr.BoundaryRecorder()
    got = sf.run_episode(mesh, CFG, FAST, rng=sf.episode_rng(7), recorder=rec)
    assert got["metric"] == plain["metric"] and got["physics_steps"] == plain["physics_steps"]
    assert [s.get("layering") for s in got["steps"]] == [s.get("layering") for s in plain["steps"]]
    phases, pos = rec.arrays()
    assert list(phases) == list(fr.PHASES)
    assert pos.shape == (len(fr.PHASES), mesh.n_vertices, 3) and pos.dtype == np.float32
    # the last state recorded is the one scored
    assert fr.score(mesh, pos[-1].astype(float), CFG)["iou"] == pytest.approx(got["metric"]["iou"], abs=0.01)


def test_boundary_recorder_refuses_an_unknown_phase():
    with pytest.raises(ValueError):
        fr.BoundaryRecorder().capture(None, "somewhere_else")


def test_run_refuses_more_than_ten_processes(tmp_path):
    with pytest.raises(ValueError):
        fr.run(["elliptic_margin"], [1000], 11, tmp_path)


def test_registry_lines_record_the_locks_robot_sim_commit(monkeypatch):
    import tools.robot_sim as rsim

    monkeypatch.setattr(rsim, "run_record_fields", lambda root: {"bimanual_fold_commit": "a" * 40,
                                                                 "robot_sim_commit": "b" * 40,
                                                                 "robot_sim_matches_lock": False, "dirty": False})
    rec = fr.record_fields()
    lock = json.loads((fr.REPO_ROOT / "robot_sim.lock.json").read_text())["commit"]
    assert rec["robot_sim_commit"] == lock and rec["robot_sim_checkout_head"] == "b" * 40


def test_this_items_registry_lines_avoid_gate_b_and_reserved_seeds():
    """Gate B's 20000-21999 stay fresh for PR #17's test, and no line touches the held-out range."""
    held = json.loads((fr.REPO_ROOT / "experiments" / "heldout_seeds.json").read_text())
    lo, hi = held["reserved_range"]
    renders = set()
    for line in (fr.REPO_ROOT / "experiments" / "registry.jsonl").read_text().splitlines():
        r = json.loads(line)
        rid = r["run_id"]
        is_render = "-B-flex-render" in rid and r.get("notes", "").startswith("Flex fold rate (Connor, 4 Dec 2026)")
        if "-B-flex-fold-rate" not in rid and "-B-flex-ideal-fold" not in rid and not is_render:
            continue
        if is_render:
            renders.add(rid)
        seeds = r["seeds"]
        if isinstance(seeds, dict):  # {"range": [a, b]}, b exclusive as fold_rate writes it
            a, b = seeds["range"]
            spans = [(a, b - 1)]
        else:  # an explicit list, as render.py writes it
            assert seeds and all(isinstance(s, int) for s in seeds), rid
            spans = [(s, s) for s in seeds]
        for a, b in spans:  # closed spans; neither may overlap Gate B's seeds or the reserved range
            assert b < 20000 or a > 21999, rid
            assert b < lo or a > hi, rid
    # this item's two clips' render lines (seed 1023) are checked, not skipped; a later item's render lines with the
    # same notes are checked too and do not break this
    assert THIS_ITEMS_RENDERS <= renders


THIS_ITEMS_RENDERS = {"20261204-202212-B-flex-render", "20261204-202336-B-flex-render"}


def test_ideal_fold_run_records_the_power_state(monkeypatch, tmp_path):
    """A timed run records the power state at its start and end (the memory rule; battery runs are slower), in the
    registry line and in summary.json, as the fold-rate runs do."""
    states = iter(["AC Power; 100%; charged", "AC Power; 99%; charging"])
    monkeypatch.setattr(sweep, "power_state", lambda: next(states))
    monkeypatch.setattr(fr, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(fr, "record_fields", lambda: {"bimanual_fold_commit": "a" * 40, "robot_sim_commit": "b" * 40,
                                                      "dirty": False})
    lines = []
    monkeypatch.setattr(fr, "_append_registry", lines.append)
    monkeypatch.setattr(fr, "_copy_raw", lambda out, run_id: None)
    monkeypatch.setattr(fr, "ideal_summary", lambda records: {"n": len(records)})

    class _Pool:  # in-process stand-in for the spawn pool; no cloth is simulated or folded here
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def imap_unordered(self, fn, tasks, chunksize=1):
            return ({"seed": s, "mesh": m} for s, m in tasks)

    class _Ctx:
        def Pool(self, processes):
            return _Pool()

    monkeypatch.setattr(fr, "mp", type("_Mp", (), {"get_context": staticmethod(lambda kind: _Ctx())}))
    assert fr.main(["ideal", "--meshes", "1.5k", "--seed-start", "1000", "--seeds", "2", "--processes", "1"]) == 0
    (line,) = lines
    assert line["power"] == {"start": "AC Power; 100%; charged", "end": "AC Power; 99%; charging"}
    summary = json.loads((tmp_path / "runs" / line["run_id"] / "summary.json").read_text())
    assert summary["power"] == line["power"]


# --- the study's figure script (figures/flex_fold_rate.py) -----------------------------------------------------------

def _fig():
    import importlib.util

    spec = importlib.util.spec_from_file_location("flex_fold_rate_fig", fr.REPO_ROOT / "figures" / "flex_fold_rate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_overlay_colours_cloth_outside_the_target_and_target_left_uncovered():
    fig = _fig()
    mesh = sf.seeded_garment(1003, tuck=False)
    pose = sf.start_pose(mesh)
    shift = np.array([math.cos(pose.yaw), math.sin(pose.yaw), 0.0]) * 0.03
    img, ext, rect = fig.overlay_image(mesh, fr.ideal_fold(mesh, None, band=True) + shift)
    assert img.shape[2] == 3 and ext[0] <= rect.xmin and ext[1] >= rect.xmax
    colours = {tuple(np.round(c, 3)) for c in img.reshape(-1, 3)}
    for c in (fig.INSIDE, fig.OUTSIDE, fig.MISSED):
        assert tuple(np.round(fig._rgb(c), 3)) in colours


def test_figure_tables_pair_and_charge_losses():
    fig = _fig()
    loss = {"iou": 0.6, "loss": {"left": 0.1, "right": 0.2, "bottom": 0.1, "top": 0.0}, "extra_m2": 0.004, "missed_m2": 0.002,
            "reach_p95_m": {"left": 0.01, "right": 0.03, "bottom": 0.0, "top": 0.0}}
    rows = {"emp256_m0.5_2k_mu": [{"seed": s, "success": s < 3, "loss": loss,
                                   "metric": {"success": s < 3, "iou": 0.6, "area_ratio": 0.3, "iou_ok": s < 3, "area_ok": True,
                                              "on_table_ok": True, "steps_ok": True}} for s in range(5)]}
    ref = {"emp256_m0.5_2k": [_rec(s, s == 4) for s in range(5)], "elliptic_margin": [_rec(s, True) for s in range(5)]}
    t = fig.success_table(rows, ref)
    assert "+3 / −1" in t and "+0 / −2" in t and "iou_ok: 2" in t
    lt = fig.loss_table(rows)
    assert "0.400" in lt and "0.100 / 0.200 / 0.100 / 0.000" in lt and "3.0" in lt


def test_figure_phase_table_sums_both_halves_and_reads_the_collar():
    fig = _fig()
    zero = {f"{h}_{sd}_{k}": 0.0 for h in ("lower", "upper") for sd in ("left", "right") for k in ("m2", "p95_m")}

    def state(ll=0.0, ul=0.0, ur=0.0, top=0.0, reach=(0.0, 0.0)):
        return {**zero, "lower_left_m2": ll, "upper_left_m2": ul, "upper_right_m2": ur, "top_extra_m2": top,
                "lower_left_p95_m": reach[0], "upper_left_p95_m": reach[1]}

    row = {"seed": 1, "left_side:settle": state(), "right_side:settle": state(0.0088, 0.0052, 0.0012, reach=(0.04, 0.042)),
           "hem_up:carry": state(ul=0.0085, ur=0.0069, top=0.0038), "hem_up:release": state(top=0.005),
           "final_settle": state(ul=0.0102, ur=0.0071, top=0.0045)}
    t = fig.phase_table({"emp256_m0.5_2k": [row]})
    assert "| `emp256_m0.5_2k` | 0 → 140 → 85 → 102 | 12 → 69 → 71 | 38 → 50 → 45 | 4.0 / 4.2 |" in t


# --- the study's clips (training/cloth/render.py: --notes, the lock's robot-sim commit) ------------------------------

def _fake_render(monkeypatch, tmp_path, lock: bool):
    import tools.robot_sim as rsim
    from training.cloth import render

    repo = tmp_path / "bimanual-fold"
    (repo / "experiments").mkdir(parents=True)
    (repo / "media").mkdir()
    if lock:
        (repo / "robot_sim.lock.json").write_text(json.dumps({"commit": "1" * 40}))
    monkeypatch.setattr(render, "REPO_ROOT", repo)
    monkeypatch.setattr(render, "power_state", lambda: "AC Power; 100%; charged")
    monkeypatch.setattr(rsim, "run_record_fields", lambda root: {"bimanual_fold_commit": "c0ffee", "robot_sim_commit": "2" * 40,
                                                                 "dirty": False})
    monkeypatch.setattr(rsim, "_main_checkout_root", lambda root: repo)
    monkeypatch.setattr(render, "seeded_garment", lambda *a, **k: None)
    monkeypatch.setattr(render, "build_scene", lambda *a, **k: None)

    def fake_episode(mesh, cfg, script, rng=None, recorder=None):
        recorder.frames.append({"phase": "hem_up:carry"})
        return {"metric": {"iou": 0.6, "area_ratio": 0.3, "success": False}, "steps": [{"layering": {"fraction": 0.001}}],
                "peak_stretch": 1.2, "rest_stretch": 1.05, "rtf": 0.15, "grasp_log": []}

    def fake_view(scene, frames, view, title, fps, raw, clips, name="first-fold"):
        raw.mkdir(parents=True, exist_ok=True)
        return len(frames)

    monkeypatch.setattr(render, "run_episode", fake_episode)
    monkeypatch.setattr(render, "write_view", fake_view)
    return render, repo


def test_render_records_the_locks_commit_and_its_own_notes(monkeypatch, tmp_path):
    render, repo = _fake_render(monkeypatch, tmp_path, lock=True)
    assert render.main(["--seed", "1006", "--config", "emp256_m0.5_2k", "--clip-name", "t", "--notes", "Flex fold rate: a failure"]) == 0
    line = json.loads((repo / "experiments" / "registry.jsonl").read_text().splitlines()[-1])
    assert line["notes"] == "Flex fold rate: a failure"
    assert line["robot_sim_commit"] == "1" * 40 and line["robot_sim_checkout_head"] == "2" * 40
    rows = (repo / "media" / "manifest.csv").read_text().splitlines()
    assert rows and all(("1" * 40) in r for r in rows)


def test_render_without_notes_or_lock_keeps_its_old_line(monkeypatch, tmp_path):
    render, repo = _fake_render(monkeypatch, tmp_path, lock=False)
    assert render.main(["--seed", "1006", "--config", "emp256_m0.5_2k", "--clip-name", "t"]) == 0
    line = json.loads((repo / "experiments" / "registry.jsonl").read_text().splitlines()[-1])
    assert line["notes"].startswith("Flex layering attempts (decision 028 addendum)")
    assert line["robot_sim_commit"] == "2" * 40 and "robot_sim_checkout_head" not in line


def test_render_writes_its_own_scene_label_to_the_manifest(monkeypatch, tmp_path):
    """--scene sets the manifest rows' scene column (this item's renders are not decision 028's addendum); without it
    the label stays the milestone's or the layering addendum's."""
    import csv

    label = "flex scripted fold (decision 028), candidate emp256_m0.5_2k (flex fold-rate study)"
    scenes = {}
    for key, extra in (("own", ["--scene", label]), ("default", [])):
        render, repo = _fake_render(monkeypatch, tmp_path / key, lock=True)
        assert render.main(["--seed", "1006", "--config", "emp256_m0.5_2k", "--clip-name", "t", *extra]) == 0
        rows = list(csv.reader((repo / "media" / "manifest.csv").read_text().splitlines()))
        assert len(rows) == 8  # two views: raw MP4, raw frames, clip, final still
        scenes[key] = {r[5] for r in rows}
    assert scenes == {"own": {label}, "default": {"flex scripted fold, candidate emp256_m0.5_2k (decision 028 addendum)"}}
