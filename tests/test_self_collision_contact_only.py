"""Decision 045's addendum, option (e) in place of departure 3 (decided in Connor's place by the orchestrator on 7 Dec;
decision 048): the gripper-internal pairs are checked for contact only (no margin), the jaw's two designed contacts
exempt (the pads at the close; the upper tip block on the upper stage at the end of its flexure's travel). And PR #37's
review follow-up: the self check's closest pair equals a brute-force scan's.

Each test of option (e) failed on the code before decision 048 (5869b87): the gripper-internal pairs were exempt."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from hardware.gripper import model as M
from training.executor import motion as MO
from training.executor import selfcheck as SCK
from training.executor.scene import park_q
from training.kinematics.collision import SELF_MARGIN_M, CollisionChecker


@pytest.fixture(scope="module")
def kin():
    return MO.Kinematics()


def _rig_checker(jaw_q: float) -> CollisionChecker:
    rig = M.compose_cloth_rig(MO.placements(), table=True, jaw_q=jaw_q)
    pairs = {f"{s}_": SCK.checked_pairs(rig.model, rig.geom_ids(f"{s}_"), f"{s}_") for s in MO.SIDES}
    contact = {f"{s}_": SCK.contact_only_pairs(rig.model, rig.geom_ids(f"{s}_"), f"{s}_") for s in MO.SIDES}
    return CollisionChecker(rig, self_pairs=pairs, self_contact_pairs=contact)


def _labels(cc, v, p="left_"):
    return SCK.pair_key(SCK.geom_label(cc.model, v.geom_a, p), SCK.geom_label(cc.model, v.geom_b, p))


def test_the_contact_only_pairs_are_the_gripper_internal_ones_but_the_two_designed_contacts():
    data = SCK.load()
    internal = {SCK.pair_key(p["a"], p["b"]) for p in data["pairs"] if p["class"] == "gripper_internal"}
    touching = {SCK.pair_key(p["a"], p["b"]) for p in data["pairs"]
                if p["class"] == "gripper_internal" and (p["contact_fraction"] > 0 or p["right"]["contact_fraction"] > 0)}
    assert SCK.DESIGNED_CONTACTS == {("lower_wedge_grip", "upper_tip_block"), ("upper_stage", "upper_tip_block")}
    # the exempt pairs are exactly the gripper-internal pairs the measurement saw touch (decision 031's mechanism)
    assert touching == SCK.DESIGNED_CONTACTS
    assert SCK.contact_only_labels() == internal - SCK.DESIGNED_CONTACTS and len(internal) == 86
    c = MO.config()
    assert c["self_contact_only_pairs"] == 84 and c["self_designed_contacts"] == sorted(map(list, SCK.DESIGNED_CONTACTS))


def test_the_parks_and_both_openings_have_no_gripper_internal_contact(kin):
    for jaw in ("open", "closed"):
        cc = kin.check[jaw]
        assert all(len(v) == 84 for v in cc.self_contact_pairs.values())
        cc.set_config({f"{s}_": kin.park_q[s] for s in MO.SIDES})
        r = cc.self_contact_now()
        assert r.ok and 0.0 <= r.min_distance < SELF_MARGIN_M  # e.g. the rack 0.45 mm over the jaw's base


def test_a_jaw_closed_past_its_pads_fails_on_a_contact_only_pair_and_not_on_the_designed_one():
    """3 mm past pads touching (a changed jaw or a slide past its stop): the lower wedge's grip face goes into the
    upper tip, which option (e) catches; the pads' own overlap (the designed contact) is not counted."""
    cc = _rig_checker(MO.JAW_CLOSED_Q + 0.003)
    cc.set_config({f"{s}_": park_q()[s] for s in MO.SIDES})
    r = cc.self_contact_now()
    assert not r.ok
    names = {_labels(cc, v) for v in r.contacts if v.body_a.startswith("left_")}
    assert ("lower_wedge_grip", "upper_tip") in names and ("lower_wedge_grip", "upper_tip_block") not in names
    assert cc.self_now().ok  # the 5 mm pairs are unaffected
    ok = _rig_checker(MO.JAW_CLOSED_Q)
    ok.set_config({f"{s}_": park_q()[s] for s in MO.SIDES})
    assert ok.self_contact_now().ok


def test_the_contact_only_check_equals_a_brute_force_scan():
    rng = np.random.default_rng(48)
    for jaw_q in (0.0, MO.JAW_CLOSED_Q, MO.JAW_CLOSED_Q + 0.003):
        cc = _rig_checker(jaw_q)
        for _ in range(15):
            cc.set_config({f"{s}_": rng.uniform(-math.pi, math.pi, 6) for s in MO.SIDES})
            r = cc.self_contact_now()
            brute = [(cc.geom_distance(int(a), int(b)), int(a), int(b)) for p in cc.self_contact_pairs.values() for a, b in p]
            dmin = min(d for d, *_ in brute)
            assert r.min_distance == pytest.approx(dmin, abs=1e-12)
            assert (r.closest.geom_a, r.closest.geom_b) in {(a, b) for d, a, b in brute if abs(d - dmin) <= 1e-12}
            bad = {(a, b) for d, a, b in brute if d < 0.0}
            assert {(v.geom_a, v.geom_b) for v in r.violations} == bad and r.ok == (not bad)


def test_a_trajectory_check_with_self_fails_on_a_contact_only_pair_and_reports_its_minimum(kin):
    cc = _rig_checker(MO.JAW_CLOSED_Q + 0.003)
    park = {f"{s}_": kin.park_q[s] for s in MO.SIDES}
    tr = cc.trajectory([park, park], check_self=True)
    assert not tr.ok and tr.min_self_contact < 0
    tr = kin.check["closed"].trajectory([park, park], check_self=True)
    assert tr.ok and 0.0 <= tr.min_self_contact < SELF_MARGIN_M and tr.min_self >= SELF_MARGIN_M


def test_the_executor_rejects_a_segment_with_a_gripper_internal_contact(kin):
    from training.cloth import scripted_fold as sf
    from training.cloth import sweep
    cfg, script = sweep.candidate(sweep.TRAINING_CLOTH)
    ex = MO.Executor(script, park_q(), sf.max_carry_distance(cfg, script), kin=kin)
    a = {s: np.r_[ex.park[s], 0.0] for s in MO.SIDES}
    seg = MO.Segment("t", ex._joint_line(a, a), 1.0)
    rec = ex._check(seg)
    assert rec["ok"] and rec["open"]["min_self_contact_m"] >= 0.0
    past = MO.Kinematics.__new__(MO.Kinematics)
    past.__dict__.update(kin.__dict__)
    past.check = dict(kin.check, open=_rig_checker(MO.JAW_CLOSED_Q + 0.003))
    past.allowed = dict(kin.allowed, open=kin.allowed["closed"])
    ex2 = MO.Executor(script, park_q(), sf.max_carry_distance(cfg, script), kin=past)
    rec = ex2._check(seg)
    assert not rec["ok"] and rec["kind"] == "self"
    assert any("upper_tip" in str(p["geoms"]) for p in rec["self_pairs"])
    assert ex2._clear("left", np.array([ex.park["left"]]), "open") == "self"


def test_the_runtime_count_sees_a_gripper_internal_contact():
    import dataclasses

    from training.cloth import scripted_fold as sf
    from training.cloth import sweep
    from training.executor.scene import build_arm_scene

    cfg, _ = sweep.candidate(sweep.TRAINING_CLOTH)
    mc = dataclasses.replace(sweep.candidate_mesh(sweep.TRAINING_CLOTH), target_vertices=300)
    sc = build_arm_scene(sf.seeded_garment(1000, tuck=False, mesh_config=mc), cfg)
    mon = SCK.SelfContactMonitor(sc.model, sc.arms)
    mon.update(sc.data, "settle")
    r = mon.result()
    assert r["contact_steps"] == {"left": 0, "right": 0} and r["contact_only_pairs_checked"] == {"left": 84, "right": 84}
    sc.set_arm("left", np.r_[sc.park["left"], MO.JAW_CLOSED_Q + 0.003])  # the slide's range runs to 52 mm
    mujoco.mj_forward(sc.model, sc.data)
    mon.update(sc.data, "close")
    r = mon.result()
    assert r["contact_steps"] == {"left": 1, "right": 0}
    assert "left: lower_wedge_grip / upper_tip (contact only)" in r["contact_steps_by_pair"]
    assert not any("upper_tip_block" in k and "lower_wedge_grip" in k for k in r["contact_steps_by_pair"])
    assert r["min_contact_only_distance_m"]["left"] < 0.0 <= r["min_contact_only_distance_m"]["right"]


# -- PR #37's review: the closest pair --------------------------------------------------------------------------------


def test_the_self_checks_closest_pair_is_a_closest_pair_of_the_brute_force_scan(kin):
    """tests/test_self_collision.py's brute-force test says "minimum, closest pair and violation list"; this asserts
    the closest pair (ties: any pair at the minimum)."""
    rng = np.random.default_rng(45)
    for jaw in ("open", "closed"):
        cc = kin.check[jaw]
        qs = [{f"{s}_": kin.park_q[s] for s in MO.SIDES}]
        qs += [{f"{s}_": rng.uniform(-math.pi, math.pi, 6) for s in MO.SIDES} for _ in range(40)]
        for q in qs:
            cc.set_config(q)
            r = cc.self_now()
            brute = [(cc.geom_distance(int(a), int(b)), int(a), int(b)) for p in cc.self_pairs.values() for a, b in p]
            dmin = min(d for d, *_ in brute)
            assert r.closest.distance == pytest.approx(dmin, abs=1e-12)
            assert (r.closest.geom_a, r.closest.geom_b) in {(a, b) for d, a, b in brute if abs(d - dmin) <= 1e-12}
