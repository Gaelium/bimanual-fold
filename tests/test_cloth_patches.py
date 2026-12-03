"""Decision 028 addendum: the last flex layering attempts. Collision patches, the hem fold's own carry, spec 6's vertex
budget, and the sweep's layer stages (training/cloth/scene.py, scripted_fold.py, sweep.py)."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from training.cloth import bending, sweep
from training.cloth import scripted_fold as sf
from training.cloth.scene import (ADDITIVE_DEFAULTS, PATCH_CONTYPE, SceneConfig, build_scene, check_start_clearance,
                                  patch_labels, with_overrides)
from training.garment.mesh import BACK, FRONT, MeshConfig
from training.garment.randomize import nominal_garment

EM = with_overrides(SceneConfig(), cone="elliptic", margin=0.0003)
EMF = with_overrides(EM, sphere_selfcollide="auto")
P16 = with_overrides(EM, patch_grid=(4, 2))


@pytest.fixture(scope="module")
def mesh():
    return nominal_garment(1.0).placed(0.0, 0.0, 0.0)


@pytest.fixture(scope="module")
def p16(mesh):
    return build_scene(mesh, P16)


@pytest.fixture(scope="module")
def em(mesh):
    return build_scene(mesh, EM)


# --- configuration -----------------------------------------------------------------------------------------------------

def test_new_fields_are_left_out_of_the_record_at_their_defaults():
    """Every earlier candidate keeps the scene hash and script its run recorded (also checked against the registry in
    tests/test_cloth_scene.py); the new fields appear only when a candidate sets them."""
    d = SceneConfig().to_dict()
    assert not set(ADDITIVE_DEFAULTS) & set(d)
    assert P16.to_dict()["patch_grid"] == (4, 2) and "patch_radius" not in P16.to_dict()
    assert P16.hash() != EM.hash()
    s = sf.FoldScript()
    assert not set(sf.SCRIPT_ADDITIVE) & set(s.to_dict())
    assert sf.FoldScript(hem_carry_speed=0.15).to_dict()["hem_carry_speed"] == 0.15


@pytest.mark.parametrize("kw", [{"patch_grid": (2, 0)}, {"patch_grid": (-1, 2)},
                                {"patch_grid": (2, 2), "sphere_selfcollide": "auto"},
                                {"patch_grid": (2, 2), "collision": "flex_self"},
                                {"patch_grid": (2, 2), "patch_selfcollide": "maybe"},
                                {"patch_grid": (2, 2), "patch_border_bending": "half"}])
def test_invalid_patch_configurations_are_refused(kw):
    with pytest.raises(ValueError):
        with_overrides(SceneConfig(), **kw)


def test_patch_contact_distance_must_clear_the_stacked_start(mesh):
    check_start_clearance(mesh, P16)
    with pytest.raises(ValueError):
        check_start_clearance(mesh, with_overrides(P16, patch_radius=0.002, patch_margin=0.0006))  # 5.2 mm >= 5 mm gap


# --- partition ---------------------------------------------------------------------------------------------------------

def test_patch_labels_cover_every_triangle_and_never_mix_panels(mesh):
    lab = patch_labels(mesh, (4, 2))
    assert lab.shape == (len(mesh.triangles),)
    k = int(lab.max()) + 1
    assert sorted(set(lab.tolist())) == list(range(k)) and 2 <= k <= 16
    for i in range(k):
        assert len(set(mesh.triangle_panel[lab == i].tolist())) == 1
    front = set(lab[mesh.triangle_panel == FRONT].tolist())
    assert front == set(range(len(front)))  # front panel first
    assert not front & set(lab[mesh.triangle_panel == BACK].tolist())


def test_patch_labels_follow_the_shirt_not_its_placement():
    flat = nominal_garment(1.0)
    a = patch_labels(flat.placed(0.0, 0.0, 0.0), (4, 2))
    b = patch_labels(flat.placed(0.013, -0.017, math.radians(7.0)), (4, 2))
    assert np.array_equal(a, b)


# --- scene -------------------------------------------------------------------------------------------------------------

def test_patches_are_collision_only_flexes_over_the_garments_own_vertex_bodies(p16, mesh):
    m = p16.model
    lab = patch_labels(mesh, (4, 2))
    k = int(lab.max()) + 1
    assert m.nflex == 1 + k and p16.build_info["patches"] == k
    assert m.nv == build_scene(mesh, EM).model.nv  # no new bodies or joints
    assert p16.flex_id == 0
    assert m.flex_contype[0] == 0 and m.flex_conaffinity[0] == 2 and m.flex_selfcollide[0] == 0
    garment_bodies = set(p16.vert_body.tolist())
    seen = []
    for f in range(1, m.nflex):
        assert m.flex_contype[f] == m.flex_conaffinity[f] == PATCH_CONTYPE
        assert m.flex_selfcollide[f] != 0
        adr, num = int(m.flex_vertadr[f]), int(m.flex_vertnum[f])
        bodies = m.flex_vertbodyid[adr:adr + num]
        assert set(bodies.tolist()) <= garment_bodies
        el = m.flex_elem[m.flex_elemdataadr[f]:m.flex_elemdataadr[f] + 3 * m.flex_elemnum[f]].reshape(-1, 3)
        seen += [tuple(sorted(t)) for t in bodies[el].tolist()]
        # no elasticity: no bending, no stiffness, no edge equality
        assert not np.any(m.flex_bending.reshape(-1, 17)[m.flex_edgeadr[f]:m.flex_edgeadr[f] + m.flex_edgenum[f]])
        assert not np.any(m.flex_stiffness.reshape(-1, 21)[m.flex_elemadr[f]:m.flex_elemadr[f] + m.flex_elemnum[f]])
        assert m.flex_edgeequality[f] == 0
    garment = [tuple(sorted(t)) for t in p16.vert_body[mesh.triangles].tolist()]
    assert sorted(seen) == sorted(garment)  # every triangle in exactly one patch


def test_patches_leave_the_elastic_flex_and_its_forces_unchanged(p16, em):
    """The cloth's elasticity is the elastic flex's alone: same bending matrices, and the same passive forces at a
    deformed state (the patches' Rayleigh damping multiplies zero stiffness)."""
    a, b = em.model, p16.model
    na = int(a.flex_edgenum[0])
    assert np.array_equal(a.flex_bending.reshape(-1, 17)[:na], b.flex_bending.reshape(-1, 17)[:na])
    rng = np.random.default_rng(3)
    qpos = a.qpos0 + rng.normal(0, 0.002, a.nq)
    qvel = rng.normal(0, 0.05, a.nv)
    out = []
    for s in (em, p16):
        d = mujoco.MjData(s.model)
        d.qpos[:], d.qvel[:] = qpos, qvel
        mujoco.mj_forward(s.model, d)
        out.append((d.qfrc_passive.copy(), d.qfrc_spring.copy(), d.qfrc_damper.copy()))
    for x, y in zip(*out):
        assert np.array_equal(x, y)


def test_border_bending_zero_removes_exactly_the_stencils_across_patch_borders(mesh, p16):
    cfg = with_overrides(P16, patch_border_bending="zero")
    s = build_scene(mesh, cfg)
    lab = patch_labels(mesh, (4, 2))
    border = bending.seam_edges(s.model, lab, 0)
    seams = bending.seam_edges(s.model, mesh.triangle_panel, 0)
    assert set(seams.tolist()) < set(border.tolist())  # the seams are borders too (front and back never share a patch)
    assert s.build_info["patch_border_edges_zeroed"] == len(border)
    bend = s.model.flex_bending.reshape(-1, 17)
    keep = p16.model.flex_bending.reshape(-1, 17)
    assert not bend[border].any()
    other = np.setdiff1d(np.arange(int(s.model.flex_edgenum[0])), border)
    assert np.array_equal(bend[other], keep[other])


def _overlapped(scene):
    """The flat garment with every front vertex pressed onto the back layer: front and back triangles interpenetrate."""
    d = scene.data
    mujoco.mj_resetData(scene.model, d)
    x = scene.mesh.rest.copy()
    x[:, 2] = scene.mesh.config.back_height
    d.qpos[scene.vert_qadr] = x - scene.model.body_pos[scene.vert_body]  # slide joints: displacement from the rest body
    mujoco.mj_forward(scene.model, d)
    n = d.ncon
    el, fl = d.contact.elem[:n], d.contact.flex[:n]
    ee = (el[:, 0] >= 0) & (el[:, 1] >= 0)
    return fl[ee]


def test_patches_multiply_mujocos_contact_cap(mesh, p16):
    """MuJoCo 3.7.0 keeps at most 50 element-element contacts per flex pair: the flex's own self-collision is capped at
    50 for the whole shirt, the patches at 50 per patch pair."""
    emf = build_scene(mesh, EMF)
    assert len(_overlapped(emf)) == sf.MAX_CONTACTS_PER_PAIR
    fl = _overlapped(p16)
    assert len(fl) > 3 * sf.MAX_CONTACTS_PER_PAIR
    pairs, counts = np.unique(fl, axis=0, return_counts=True)
    assert len(pairs) > 3 and counts.max() <= sf.MAX_CONTACTS_PER_PAIR
    assert (pairs >= 1).all()  # only patches make element-element contacts, never the elastic flex


FAST = sf.FoldScript(start_settle=0.05, approach_height=0.02, descend_speed=0.4, close_time=0.05, carry_speed=2.0,
                     release_time=0.03, rise_time=0.03, settle_time=0.05, final_settle=0.05)
CFG = with_overrides(SceneConfig(), timestep=0.01)


# --- the contact-cap count (scripted_fold.Episode: cap_steps, ee_contacts_max) ---------------------------------------------

def _pressed(scene, radius):
    """The flat garment with the front-layer vertices within `radius` (in plan) of its centre pressed onto the back layer.
    Returns the element-element contacts per flex pair, counted here without the Episode's code."""
    d, cfg = scene.data, scene.mesh.config
    mujoco.mj_resetData(scene.model, d)
    x = scene.mesh.rest.copy()
    near = np.linalg.norm(x[:, :2] - x[:, :2].mean(axis=0), axis=1) < radius
    near &= x[:, 2] > cfg.back_height + 0.75 * cfg.layer_gap  # front layer only (seam vertices sit halfway)
    x[near, 2] = cfg.back_height
    d.qpos[scene.vert_qadr] = x - scene.model.body_pos[scene.vert_body]
    mujoco.mj_forward(scene.model, d)
    return _pair_counts(d)


def _pair_counts(d):
    n = d.ncon
    el, fl = d.contact.elem[:n], d.contact.flex[:n]
    ee = (el[:, 0] >= 0) & (el[:, 1] >= 0)
    return np.unique(fl[ee], axis=0, return_counts=True)[1] if ee.any() else np.zeros(0, dtype=int)


def test_cap_count_counts_a_physics_step_with_a_flex_pair_at_mujocos_cap(mesh):
    """The study's 'hem steps at the cap' column: a physics step counts when some flex pair holds MuJoCo's 50
    element-element contacts. Front pressed through the back: EMF's single self-collision pair and P16's patch pairs."""
    for cfg in (EMF, P16):
        scene = build_scene(mesh, cfg)
        ep = sf.Episode(scene)
        assert ep.track_cap and ep.stats["cap_steps"] == 0 and ep.stats["ee_contacts_max"] == 0
        assert ep.step_physics(2, "rest")  # the stacked start: layers 5 mm apart, no element-element contact
        assert ep.stats["cap_steps"] == 0 and ep.stats["ee_contacts_max"] == 0
        fl = _overlapped(scene)  # contacts of this state are the ones the next step computes and keeps
        counts = np.unique(fl, axis=0, return_counts=True)[1]
        assert counts.max() == sf.MAX_CONTACTS_PER_PAIR
        assert ep.step_physics(1, "overlapped")
        assert ep.stats["physics_steps"] == 3 and ep.stats["cap_steps"] == 1
        assert ep.stats["ee_contacts_max"] == len(fl) == int(counts.sum())
    assert len(fl) > 3 * sf.MAX_CONTACTS_PER_PAIR  # P16: the largest number of contacts in one step, not one pair's


def test_cap_count_is_per_flex_pair_not_per_step_total(mesh):
    """A small pressed patch: P16 makes more than 50 element-element contacts in all, spread over pairs that each stay
    under 50, so the step does not count; EMF's one pair is cut to 50 by MuJoCo and does."""
    p16, emf = build_scene(mesh, P16), build_scene(mesh, EMF)
    a, b = sf.Episode(p16), sf.Episode(emf)
    counts = _pressed(p16, 0.02)
    assert counts.sum() > sf.MAX_CONTACTS_PER_PAIR > counts.max()
    assert a.step_physics(1, "pressed")
    assert a.stats["cap_steps"] == 0 and a.stats["ee_contacts_max"] == int(counts.sum())
    assert list(_pressed(emf, 0.02)) == [sf.MAX_CONTACTS_PER_PAIR]
    assert b.step_physics(1, "pressed")
    assert b.stats["cap_steps"] == 1 and b.stats["ee_contacts_max"] == sf.MAX_CONTACTS_PER_PAIR


def test_cap_count_is_off_where_no_flex_pair_can_reach_the_cap(mesh):
    """EM (one flex, no self-collision) and decision 028's default scene: no cap count, and no cap keys in the record,
    so the episodes recorded before the addendum keep their fields."""
    for cfg in (EM, SceneConfig()):
        ep = sf.Episode(build_scene(mesh, cfg))
        assert not ep.track_cap and "cap_steps" not in ep.stats and "ee_contacts_max" not in ep.stats
    r = sf.run_episode(sf.seeded_garment(7, tuck=False), with_overrides(EM, timestep=0.01), FAST, rng=sf.episode_rng(7))
    assert r["ok"] and "cap_steps" not in r and "ee_contacts_max" not in r
    assert all("cap_steps" not in s and "physics_steps" not in s for s in r["steps"])


def test_cap_steps_per_fold_step_add_up_to_the_episode_and_match_an_independent_count(monkeypatch):
    """Over a whole episode with patches: every physics step is recounted here, from MuJoCo's contacts after the step;
    each fold step's cap_steps and physics_steps are exactly its own steps, and with the start and final settles they
    add up to the episode's totals."""
    cfg = with_overrides(P16, timestep=0.005)
    seen: list[tuple[bool, int]] = []
    step = mujoco.mj_step

    def counted(m, d, *a):
        step(m, d, *a)
        c = _pair_counts(d)
        seen.append((bool(c.size and c.max() >= sf.MAX_CONTACTS_PER_PAIR), int(c.sum())))

    monkeypatch.setattr(sf.mujoco, "mj_step", counted)
    r = sf.run_episode(sf.seeded_garment(7, tuck=False), cfg, FAST, rng=sf.episode_rng(7))
    assert r["ok"] and [s["step"] for s in r["steps"]] == ["left_side", "right_side", "hem_up"]
    n0 = round(FAST.start_settle / cfg.timestep)
    n_final = round(FAST.final_settle / cfg.timestep)
    per_step = [s["physics_steps"] for s in r["steps"]]
    assert len(seen) == r["physics_steps"] == n0 + sum(per_step) + n_final
    at_cap = [c for c, _ in seen]
    assert r["cap_steps"] == sum(at_cap) and r["ee_contacts_max"] == max(n for _, n in seen)
    i = n0
    for s, n in zip(r["steps"], per_step):
        assert s["cap_steps"] == sum(at_cap[i:i + n]), s["step"]
        i += n
    # the rest are the start settle's (the front layer landing on the back) and the final settle's
    assert r["cap_steps"] - sum(s["cap_steps"] for s in r["steps"]) == sum(at_cap[:n0]) + sum(at_cap[i:])
    # the count discriminates: some fold step has steps both at and below the cap
    assert any(0 < s["cap_steps"] < s["physics_steps"] for s in r["steps"])


# --- hem carry -----------------------------------------------------------------------------------------------------------


def test_hem_carry_settings_apply_to_the_hem_fold_only():
    s = sf.FoldScript(carry_speed=0.3, arc_height_ratio=0.8, hem_carry_speed=0.15, hem_arc_height_ratio=1.2)
    assert s.carry("left_side") == s.carry("right_side") == (0.3, 0.8)
    assert s.carry(sf.HEM_STEP) == (0.15, 1.2)
    assert sf.FoldScript().carry(sf.HEM_STEP) == (0.3, 0.8)


def test_slower_hem_carry_takes_longer_and_leaves_the_side_folds_unchanged():
    from dataclasses import replace

    slow = replace(FAST, hem_carry_speed=FAST.carry_speed / 2, hem_arc_height_ratio=1.2)
    a = sf.run_episode(sf.seeded_garment(7, tuck=False), CFG, FAST, rng=sf.episode_rng(7))
    b = sf.run_episode(sf.seeded_garment(7, tuck=False), CFG, slow, rng=sf.episode_rng(7))
    assert [s["step"] for s in b["steps"]] == ["left_side", "right_side", "hem_up"]
    for i in (0, 1):  # identical physics up to the hem fold
        assert a["steps"][i]["carry_s"] == b["steps"][i]["carry_s"]
        assert a["steps"][i]["layering"] == b["steps"][i]["layering"]
    # same picks and places; half the speed along an arc 1.2 / max(1, 0.8) times as long
    assert b["steps"][2]["carry_s"] == pytest.approx(a["steps"][2]["carry_s"] * 2 * 1.2, rel=1e-9)


def test_carry_bound_covers_the_hem_folds_higher_arc():
    hi = sf.FoldScript(hem_arc_height_ratio=1.5)
    assert sf.max_carry_distance(CFG, hi) > sf.max_carry_distance(CFG, sf.FoldScript())
    assert sf.max_carry_distance(CFG, sf.FoldScript(hem_arc_height_ratio=0.5)) == sf.max_carry_distance(CFG, sf.FoldScript())


# --- vertex budget -------------------------------------------------------------------------------------------------------

def test_vertex_budget_keeps_the_seeds_shirt_and_start():
    """Spec 6's upper vertex budget (1,000-2,000): the same seed gives the same shirt size, proportions, Tier-1 start and
    tuck at either resolution, with about 2,000 vertices and edges about 1.7 cm."""
    a = sf.seeded_garment(1001)
    b = sf.seeded_garment(1001, mesh_config=MeshConfig(target_vertices=2000))
    assert 1900 <= b.n_vertices <= 2000 and b.n_vertices > 1.25 * a.n_vertices
    assert b.edge_length < a.edge_length and 0.014 < b.edge_length < 0.019
    for k in ("tier1", "placement", "size_scale", "proportion_factors", "params"):
        assert a.meta[k] == b.meta[k], k
    assert (a.meta["tuck"] or {}).get("target") == (b.meta["tuck"] or {}).get("target")


# --- sweep ---------------------------------------------------------------------------------------------------------------

def test_layer_stages_pair_with_the_grid_seed_by_seed():
    g0, gn = sweep.STAGE_SEEDS["grid"]
    s0, sn = sweep.STAGE_SEEDS["layer-screen"]
    assert sweep.STAGE_SEEDS["layer-grid"] == (g0, gn)
    assert s0 == g0 and sn < gn
    r0, rn = sweep.STAGE_SEEDS["layer-replicate"]
    used = [range(a, a + n) for k, (a, n) in sweep.STAGE_SEEDS.items() if k != "layer-replicate"]
    assert rn == 50 and not any(set(range(r0, r0 + rn)) & set(u) for u in used)  # fresh seeds


def test_layer_candidates_start_from_decision_028s_two_configurations():
    em, _ = sweep.candidate("elliptic_margin")
    emf, _ = sweep.candidate("elliptic_margin_flexself")
    for name in sweep.LAYER_CANDIDATES:
        cfg, script = sweep.candidate(name)
        cfg.validate()
        base = emf if cfg.sphere_selfcollide != "none" else em
        d = cfg.to_dict()
        for k in set(ADDITIVE_DEFAULTS) & set(d):
            del d[k]
        if name.endswith("_iter200"):  # the one solver change screened (round 3)
            assert d.pop("iterations") == 200
            d["iterations"] = base.iterations
        assert d == base.to_dict(), name
        assert sweep.candidate_record(name)["scene_hash"] == cfg.hash()
    assert sweep.candidate_mesh("emf_2k") == MeshConfig(target_vertices=2000)
    assert sweep.candidate_mesh("elliptic_margin") is None
    assert "garment_mesh" not in sweep.candidate_record("elliptic_margin")


def test_layer_stage_defaults_run_the_new_candidates_and_the_two_controls(monkeypatch):
    got = {}

    class Stop(Exception):
        pass

    def fake_run(stage, configs, seeds, *a, **k):
        got.update(stage=stage, configs=configs, seeds=seeds)
        raise Stop

    monkeypatch.setattr(sweep, "run", fake_run)
    with pytest.raises(Stop):
        sweep.main(["layer-screen", "--processes", "2", "--no-record"])
    assert got["configs"][:2] == ["elliptic_margin", "elliptic_margin_flexself"]
    assert got["configs"][2:] == list(sweep.LAYER_CANDIDATES)
    assert got["seeds"] == [1000, 1001, 1002, 1003, 1004]
    with pytest.raises(Stop):
        sweep.main(["grid", "--processes", "2", "--no-record"])
    assert not set(got["configs"]) & set(sweep.LAYER_CANDIDATES)  # decision 028's grid as its runs had it


def test_timed_runs_record_the_power_state(monkeypatch):
    """Battery power measured 15-17% slower (study section 3.9): a sweep's registry line carries pmset's state."""
    import subprocess

    class R:
        stdout = "Now drawing from 'Battery Power'\n -InternalBattery-0 (id=1)\t87%; discharging; 3:10 remaining present: true\n"

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: R())
    assert sweep.power_state() == "Battery Power; 87%; discharging"

    def missing(*a, **k):
        raise OSError("no pmset")

    monkeypatch.setattr(subprocess, "run", missing)
    assert sweep.power_state() is None


# --- clips of one fold ---------------------------------------------------------------------------------------------------

def test_clips_can_show_one_fold_under_their_own_name(monkeypatch, tmp_path):
    """The addendum's hem-fold clips keep only the hem fold's frames and do not overwrite the first-fold milestone."""
    import cv2

    from training.cloth import render

    class FakeRenderer:
        def __init__(self, model, height, width):
            self.img = np.full((height, width, 3), 128, dtype=np.uint8)

        def update_scene(self, *a):
            pass

        def render(self):
            return self.img.copy()

        def close(self):
            pass

    frames = [{"phase": p} for p in ("start_settle", "left_side:carry", "hem_up:descend", "hem_up:carry", "final_settle")]
    kept = render.keep_phases(frames, ("hem_up", "final_settle"))
    assert [f["phase"] for f in kept] == ["hem_up:descend", "hem_up:carry", "final_settle"]
    assert render.keep_phases(frames, ()) == frames
    monkeypatch.setattr(render.mujoco, "Renderer", FakeRenderer)
    scene = build_scene(sf.seeded_garment(7, tuck=False), with_overrides(P16, timestep=0.01))
    d = scene.data
    fr = {"time": 0.0, "phase": "hem_up:carry", "qpos": d.qpos.copy(), "mocap_pos": d.mocap_pos.copy(), "mocap_quat": d.mocap_quat.copy()}
    n = render.write_view(scene, [fr] * 4, "top", "t", 30.0, tmp_path / "raw", tmp_path / "clips", big=(160, 120),
                          small=(80, 60), name="flex-hem-best")
    assert n == 4
    assert (tmp_path / "clips" / "flex-hem-best-top.mp4").exists() and (tmp_path / "raw" / "flex-hem-best-top.mp4").exists()
    assert cv2.imread(str(tmp_path / "clips" / "flex-hem-best-top-final.png")).shape == (60, 80, 3)
    assert not list(tmp_path.rglob("first-fold*"))


def test_render_runs_record_the_power_state(monkeypatch, tmp_path):
    """A render's registry line carries its rtf and episode wall, so it records the Mac's power state as the sweeps do."""
    import json

    import tools.robot_sim as rsim
    from training.cloth import render

    repo = tmp_path / "bimanual-fold"
    (repo / "experiments").mkdir(parents=True)
    (repo / "media").mkdir()
    states = iter(["AC Power; 100%; charged", "AC Power; 99%; charging"])
    monkeypatch.setattr(render, "REPO_ROOT", repo)
    monkeypatch.setattr(render, "power_state", lambda: next(states))
    monkeypatch.setattr(rsim, "run_record_fields", lambda root: {"bimanual_fold_commit": "c0ffee", "robot_sim_commit": "4d71bb4",
                                                                 "dirty": False})
    monkeypatch.setattr(rsim, "_main_checkout_root", lambda root: repo)
    monkeypatch.setattr(render, "seeded_garment", lambda *a, **k: None)
    monkeypatch.setattr(render, "build_scene", lambda *a, **k: None)

    def fake_episode(mesh, cfg, script, rng=None, recorder=None):
        recorder.frames.append({"phase": "hem_up:carry"})
        return {"metric": {"iou": 0.8, "area_ratio": 0.5, "success": True}, "steps": [{"layering": {"fraction": 0.001}}],
                "peak_stretch": 1.2, "rest_stretch": 1.05, "rtf": 0.3, "grasp_log": []}

    def fake_view(scene, frames, view, title, fps, raw, clips, name="first-fold"):
        raw.mkdir(parents=True, exist_ok=True)
        return len(frames)

    monkeypatch.setattr(render, "run_episode", fake_episode)
    monkeypatch.setattr(render, "write_view", fake_view)
    assert render.main(["--seed", "7", "--config", "elliptic_margin", "--clip-name", "t", "--phases", "hem_up"]) == 0
    line = json.loads((repo / "experiments" / "registry.jsonl").read_text().splitlines()[-1])
    assert line["power"] == {"start": "AC Power; 100%; charged", "end": "AC Power; 99%; charging"}
    assert line["metrics"]["rtf"] == 0.3
