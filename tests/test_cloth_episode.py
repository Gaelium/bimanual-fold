"""Scripted fold episode: determinism per seed, seed guard, fold plan (training/cloth/scripted_fold.py, decision 028)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from training.cloth import scripted_fold as sf
from training.cloth.grasp import GraspNoise
from training.cloth.scene import SceneConfig, build_scene, with_overrides
from training.garment import flat_shirt as fs
from training.seeds import ReservedSeedError

# a short, coarse episode so the test stays quick; determinism does not depend on the durations
FAST = sf.FoldScript(start_settle=0.05, approach_height=0.02, descend_speed=0.4, close_time=0.05, carry_speed=2.0,
                     release_time=0.03, rise_time=0.03, settle_time=0.05, final_settle=0.05)
CFG = with_overrides(SceneConfig(), timestep=0.01)


def test_tier1_zone_is_decision_020():
    assert sf.TIER1_POS_RANGE_M == 0.02
    assert sf.TIER1_YAW_RANGE_RAD == pytest.approx(math.radians(7.5))


def test_seeded_garment_is_in_the_zone_and_deterministic():
    a, b = sf.seeded_garment(11), sf.seeded_garment(11)
    assert np.array_equal(a.initial, b.initial) and a.meta["tier1"] == b.meta["tier1"]
    t = a.meta["tier1"]
    assert abs(t["x"]) <= 0.02 and abs(t["y"]) <= 0.02 and abs(t["yaw"]) <= math.radians(7.5)
    assert a.meta["placement"] == {"x": t["x"], "y": t["y"], "yaw": t["yaw"], "table_z": 0.0}


def test_no_tuck_option_drops_only_the_tuck():
    seed = next(s for s in range(200) if sf.seeded_garment(s, perturbation=True).meta.get("tuck"))
    tucked, flat = sf.seeded_garment(seed), sf.seeded_garment(seed, tuck=False)
    assert tucked.meta["tuck"] and not flat.meta["tuck"]
    assert tucked.meta["wrinkles"] == flat.meta["wrinkles"] and tucked.meta["size_scale"] == flat.meta["size_scale"]


def test_reserved_seeds_are_refused():
    with pytest.raises(ReservedSeedError):
        sf.seeded_garment(2_000_000_000)
    with pytest.raises(ReservedSeedError):
        sf.episode_rng(2_000_000_001)


def test_fold_plan_follows_decision_005():
    mesh = sf.seeded_garment(3, tuck=False)
    pose = sf.start_pose(mesh)
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    d = mesh.rest[:, :2] - np.array([pose.x, pose.y])
    rest_shirt = np.column_stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], mesh.rest[:, 2]])
    plan = sf.plan_steps(mesh, rest_shirt, sf.FoldScript())
    assert [p[0] for p in plan] == ["left_side", "right_side", "hem_up"]
    kp = mesh.keypoints
    assert plan[0][1] == {"left": kp["sleeve_tip_left"]["front"], "right": kp["hem_left"]["front"]}
    assert plan[1][1] == {"right": kp["sleeve_tip_right"]["front"], "left": kp["hem_right"]["front"]}
    w, length = mesh.params.body_width, mesh.params.body_length
    assert plan[0][2]["right"] == pytest.approx([0.0, -length / 2])  # left hem corner onto the centre line
    assert plan[2][2]["left"] == pytest.approx([-w / 4, length / 2]) and plan[2][2]["right"] == pytest.approx([w / 4, length / 2])
    hem = np.asarray(mesh.openings["hem"])
    for g, xy in (("left", [-w / 4, -length / 2]), ("right", [w / 4, -length / 2])):
        v = plan[2][1][g]
        assert v in hem
        assert np.linalg.norm(rest_shirt[v, :2] - xy) <= mesh.edge_length
    # sleeve tips go to their mirror images across the fold lines (sleeve_place="mirror")
    steps = fs.fold_plan(mesh.params)
    assert plan[0][2]["left"] == pytest.approx(steps[0].places["sleeve_tip_left"])


@pytest.fixture(scope="module")
def two_runs():
    return [sf.seeded_episode(7, CFG, FAST, noise=((0.0, 0.3), (0.0, 0.3))) for _ in range(2)]


def test_episode_is_deterministic_per_seed(two_runs):
    a, b = two_runs
    assert a["noise"] == b["noise"]
    assert a["metric"] == b["metric"]
    assert a["peak_stretch"] == b["peak_stretch"] and a["physics_steps"] == b["physics_steps"]
    assert [s.get("layering") for s in a["steps"]] == [s.get("layering") for s in b["steps"]]
    assert a["grasp_log"] == b["grasp_log"]


def test_episode_reports_what_gate_b_needs(two_runs):
    r = two_runs[0]
    for k in ("finite", "exploded", "warnings", "rest_stretch", "peak_stretch", "rtf", "sim_time_s", "layering_start", "metric"):
        assert k in r
    assert len(r["steps"]) == 3 and r["metric"]["steps"] == 3
    assert 0.0 <= r["noise"]["p_miss"] <= 0.3 and 0.0 <= r["noise"]["p_slip"] <= 0.3


def test_recorder_captures_every_n_steps():
    """Frames are evenly spaced at `every` physics steps, so a clip played at 1 / (every x timestep) fps runs in real time."""
    rec = sf.EpisodeRecorder(every=3)
    mesh = sf.seeded_garment(7, tuck=False)
    sf.run_episode(mesh, CFG, FAST, rng=sf.episode_rng(7), recorder=rec)
    t = np.array([f["time"] for f in rec.frames])
    assert len(t) > 10
    assert np.allclose(np.diff(t), 3 * CFG.timestep, atol=1e-9)


def _rest_in_shirt_frame(mesh):
    pose = sf.start_pose(mesh)
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    d = mesh.rest[:, :2] - np.array([pose.x, pose.y])
    return pose, np.column_stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], mesh.rest[:, 2]])


def test_slipped_lists_only_the_slips_of_its_own_step():
    """A slip during step 1 is reported in step 1 only: step 2, whose grasps cannot slip, reports none (PR #12 review)."""
    mesh = sf.seeded_garment(7, tuck=False)
    scene = build_scene(mesh, CFG)
    pose, rest_shirt = _rest_in_shirt_frame(mesh)
    ep = sf.Episode(scene, FAST, GraspNoise(p_slip=1.0), np.random.default_rng(0))
    assert ep.step_physics(int(round(FAST.start_settle / CFG.timestep)), "start_settle")
    plan = sf.plan_steps(mesh, rest_shirt, FAST)
    name, picks, places = plan[0]
    s1 = ep.fold_step(name, picks, {g: sf._to_world(pose, xy) for g, xy in places.items()})
    assert s1["ok"] and all(n > 0 for n in s1["held"].values())
    assert sorted(s1["slipped"]) == ["left", "right"]  # p_slip = 1: every grasp that held lets go during its carry
    ep.grasp.noise = GraspNoise()  # step 2 cannot slip
    name, picks, places = plan[1]
    s2 = ep.fold_step(name, picks, {g: sf._to_world(pose, xy) for g, xy in places.items()})
    assert s2["ok"] and all(n > 0 for n in s2["held"].values())
    assert not any(e["event"] == "slip" for e in ep.grasp.log[-4:])
    assert s2["slipped"] == []


def test_episode_reports_rest_stretch_after_every_settle(two_runs):
    """Gate B's "worst edge stretch < 1.3x at rest" covers folded states: measured after each fold's settle and the final settle."""
    r = two_runs[0]
    assert r["ok"]
    rest = [r["rest_stretch"]]
    for s in r["steps"]:
        assert math.isfinite(s["rest_stretch"]) and s["rest_stretch"] > 0.5
        rest.append(s["rest_stretch"])
    assert math.isfinite(r["final_rest_stretch"]) and r["final_rest_stretch"] > 0.5
    rest.append(r["final_rest_stretch"])
    assert r["rest_stretch_worst"] == max(rest)


def test_explicit_tier1_zone_equals_tier1_defaults():
    """The zone is applied explicitly (it predates tier1.py's decision 020 defaults); both must stay the same draws."""
    from training.garment import tier1

    cfg, default = sf.tier1_config(), tier1.Tier1Config()
    assert (cfg.pos_range, cfg.yaw_range) == (tier1.POS_RANGE_M, tier1.YAW_RANGE_RAD) == (default.pos_range, default.yaw_range)
    assert cfg == default


def test_carry_time_is_bounded_by_the_table():
    """A pick far off the table (an exploded state) cannot stretch an episode: a carry takes at most the time of the
    longest fold arc between two points of the table top, so every phase has a constant bound, and so does a
    recorder's frame count (2 Dec 2026: arrays sized by simulated data swapped the machine to a halt)."""
    import mujoco

    mesh = sf.seeded_garment(7, tuck=False)
    scene = build_scene(mesh, CFG)
    pose, rest_shirt = _rest_in_shirt_frame(mesh)
    ep = sf.Episode(scene, FAST)
    name, picks, places = sf.plan_steps(mesh, rest_shirt, FAST)[0]
    scene.data.qpos[scene.vert_qadr[picks["left"]]] += np.array([1000.0, 0.0, 0.0])  # the sleeve tip, 1 km away
    mujoco.mj_forward(scene.model, scene.data)
    out = ep.fold_step(name, picks, {g: sf._to_world(pose, xy) for g, xy in places.items()})
    hx, hy = CFG.table_half
    longest = 0.5 * math.pi * max(1.0, FAST.arc_height_ratio) * 2.0 * math.hypot(hx, hy)
    assert out["carry_s"] <= longest / FAST.carry_speed + 1e-9
    assert not out["ok"] and ep.stats["exploded"]


# --- review round 2: the layering threshold moved with decision 026's merged thickness ---------------------------------

def test_episode_reports_layering_at_extra_thresholds_on_the_same_states():
    """The layering threshold is decision 026's nominal fabric thickness, 0.8345 mm since PR #9 merged; every recorded run
    measured at 0.919 mm. An episode can report the fraction at extra thresholds on the same states, so a re-run pairs with
    the records: at the default threshold the answer is the default's, a larger threshold flags at least as many vertices,
    and piercing does not depend on the threshold."""
    from training.cloth import priors

    t_rec, t_nom = 9.19e-4, priors.nominal("thickness")
    mesh = sf.seeded_garment(7, tuck=False)
    r = sf.run_episode(mesh, CFG, FAST, rng=sf.episode_rng(7), layering_also_tau=(t_rec, t_nom))
    pairs = [(r["layering_start"], r["layering_start_also"])] + [(s["layering"], s["layering_also"]) for s in r["steps"] if "layering" in s]
    assert len(pairs) == 4
    for lay, also in pairs:
        assert lay["tau_m"] == t_nom
        assert [a["tau_m"] for a in also] == [t_rec, t_nom]
        assert also[1]["fraction"] == lay["fraction"] and also[1]["shell_fraction"] == lay["shell_fraction"]
        assert also[0]["fraction"] >= lay["fraction"] and also[0]["shell_fraction"] >= lay["shell_fraction"]
        assert also[0]["pierce_fraction"] == also[1]["pierce_fraction"] == lay["pierce_fraction"]


def test_episode_without_extra_thresholds_reports_only_the_default(two_runs):
    r = two_runs[0]
    assert "layering_start_also" not in r and all("layering_also" not in s for s in r["steps"])
