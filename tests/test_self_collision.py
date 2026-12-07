"""One arm against itself: decision 006's per-arm self-collision check on decision 031's cloth arm (decision 045's
addendum; training/kinematics/collision.py and training/executor/selfcheck.py)."""

from __future__ import annotations

import itertools
import math

import mujoco
import numpy as np
import pytest

from hardware.gripper import model as M
from training.executor import motion as MO
from training.executor import selfcheck as SCK
from training.executor.scene import park_q
from training.kinematics.collision import (
    ARM_ARM_MARGIN_M,
    ARM_TABLE_MARGIN_M,
    SELF_MARGIN_M,
    TRAJ_MAX_SWEEP_M,
    CollisionChecker,
)
from training.kinematics.ik import load_planning_limits
from training.kinematics.rig import ArmPlacement, compose_rig

FACING = [ArmPlacement("left", (-0.28, 0.0, 0.0), math.pi / 2), ArmPlacement("right", (0.28, 0.0, 0.0), -math.pi / 2)]
# Synthetic self-collisions (joint angles beyond the planning limits, which no plan uses): the wrist folded back into
# the upper arm, and the jaw folded into the forearm.
WRIST_INTO_UPPER_ARM = np.array([0.0, 0.0, 0.093, -2.459, 0.0, 0.0])
JAW_INTO_FOREARM = np.array([0.0, 0.0, 0.0, 2.9, 0.0, 0.0])


def _label(m, g, p):
    return SCK.geom_label(m, g, p)


@pytest.fixture(scope="module")
def cloth():
    """Decision 031's two arms at the rig-cloth bases, jaw open, with the executor's self pairs."""
    kin = MO.Kinematics()
    return kin


def _brute(cc: CollisionChecker, prefixes=None):
    out = []
    for p, pairs in cc.self_pairs.items():
        if prefixes is not None and p not in prefixes:
            continue
        for a, b in pairs:
            out.append((cc.geom_distance(int(a), int(b)), int(a), int(b)))
    return out


def test_the_self_margin_is_5_mm_and_decision_006s_sampling_keeps_checked_pairs_apart_between_samples():
    assert SELF_MARGIN_M == 0.005
    assert SELF_MARGIN_M - TRAJ_MAX_SWEEP_M / 2 == 0.0


def test_without_self_pairs_nothing_changes():
    """Every earlier caller (no self pairs): no self check, and the trajectory result's self minimum stays infinite."""
    rig = compose_rig(FACING, "box")
    cc = CollisionChecker(rig)
    assert cc.self_pairs == {}
    r = cc.self_now()
    assert r.ok and r.min_distance == math.inf and r.violations == []
    q0 = {"left_": np.zeros(6), "right_": np.zeros(6)}
    tr = cc.trajectory([q0, {"left_": np.full(6, 0.2), "right_": np.zeros(6)}], check_self=True)
    assert tr.min_self == math.inf


@pytest.mark.parametrize("q, pair", [(WRIST_INTO_UPPER_ARM, ("link:Upper_Arm", "link:wrist_yaw")),
                                     (JAW_INTO_FOREARM, ("base", "link:Lower_Arm"))])
@pytest.mark.parametrize("jaw", ["open", "closed"])
def test_synthetic_self_collisions_fail_the_check_and_name_the_pair(cloth, q, pair, jaw):
    cc = cloth.check[jaw]
    cc.set_config({"left_": q, "right_": cloth.park_q["right"]})
    r = cc.self_now()
    assert not r.ok and r.min_distance < 0
    named = {tuple(sorted((_label(cc.model, v.geom_a, "left_"), _label(cc.model, v.geom_b, "left_")))) for v in r.contacts}
    assert tuple(sorted(pair)) in named
    assert all(v.body_a.startswith("left_") and v.body_b.startswith("left_") for v in r.violations)
    # the other arm at park is clear of itself
    assert cc.self_now(prefixes=["right_"]).ok


def test_both_parks_pass_the_self_check_at_both_openings(cloth):
    for jaw in ("open", "closed"):
        cc = cloth.check[jaw]
        cc.set_config({f"{s}_": cloth.park_q[s] for s in MO.SIDES})
        r = cc.self_now()
        assert r.ok, [(v.body_a, v.body_b, v.distance) for v in r.violations]
        assert r.min_distance >= SELF_MARGIN_M


def test_the_self_check_equals_a_brute_force_scan(cloth):
    """Minimum, closest pair and violation list equal the scan over every checked pair, at random joint angles (a full
    turn, so self-collisions are frequent) and at the parks."""
    rng = np.random.default_rng(45)
    seen_bad = 0
    for jaw in ("open", "closed"):
        cc = cloth.check[jaw]
        qs = [{f"{s}_": cloth.park_q[s] for s in MO.SIDES}]
        qs += [{f"{s}_": rng.uniform(-math.pi, math.pi, 6) for s in MO.SIDES} for _ in range(60)]
        for q in qs:
            cc.set_config(q)
            r = cc.self_now()
            brute = _brute(cc)
            dmin = min(d for d, *_ in brute)
            assert r.min_distance == pytest.approx(dmin, abs=1e-12)
            bad = sorted((d, a, b) for d, a, b in brute if d < SELF_MARGIN_M)
            got = sorted((v.distance, v.geom_a, v.geom_b) for v in r.violations)
            assert {(a, b) for _, a, b in got} == {(a, b) for _, a, b in bad}
            assert [d for d, *_ in got] == pytest.approx([d for d, *_ in bad], abs=1e-12)
            assert r.ok == (not bad)
            seen_bad += bool(bad)
            for p in cc.self_pairs:  # one arm alone
                rp = cc.self_now(prefixes=[p])
                assert rp.min_distance == pytest.approx(min(d for d, *_ in _brute(cc, [p])), abs=1e-12)
    assert seen_bad > 20  # the scan did find self-collisions


def test_arm_arm_and_arm_table_results_are_unchanged_by_the_self_pairs(cloth):
    """The same configurations and trajectories give the same arm-arm and arm-table results with and without self
    pairs (decision 006's facing fixture and the cloth rig)."""
    rng = np.random.default_rng(7)
    lim = load_planning_limits()
    for jaw in ("open", "closed"):
        with_self = cloth.check[jaw]
        plain = CollisionChecker(cloth.rig_open if jaw == "open" else cloth.rig_closed)
        assert plain.self_pairs == {} and with_self.self_pairs
        for _ in range(40):
            q = {f"{s}_": lim[:, 0] + rng.random(6) * (lim[:, 1] - lim[:, 0]) for s in MO.SIDES}
            a, b = plain.arm_arm(q), with_self.arm_arm(q)
            assert (a.ok, a.min_distance, a.closest, a.violations) == (b.ok, b.min_distance, b.closest, b.violations)
            a, b = plain.arm_table(q, cloth.allowed[jaw]), with_self.arm_table(q, cloth.allowed[jaw])
            assert (a.ok, a.min_distance, a.closest, a.violations) == (b.ok, b.min_distance, b.closest, b.violations)
        park = {f"{s}_": cloth.park_q[s] for s in MO.SIDES}
        for _ in range(5):
            far = {f"{s}_": lim[:, 0] + rng.random(6) * (lim[:, 1] - lim[:, 0]) for s in MO.SIDES}
            t0 = plain.trajectory([park, far], allowed=cloth.allowed[jaw])
            t1 = with_self.trajectory([park, far], allowed=cloth.allowed[jaw])  # check_self defaults off
            assert t0 == t1
            t2 = with_self.trajectory([park, far], allowed=cloth.allowed[jaw], check_self=True)
            assert t2.n_samples == t0.n_samples
            if t2.ok:
                assert (t2.min_arm_arm, t2.min_arm_table) == (t0.min_arm_arm, t0.min_arm_table)
            else:  # stopped earlier at a self-colliding sample, or at the same failing sample
                assert t0.first_bad_sample is None or t2.first_bad_sample <= t0.first_bad_sample
    # decision 006's own facing rig: the margins and results of its fixture are untouched
    rig = compose_rig(FACING, "box")
    cc = CollisionChecker(rig)
    assert (cc.arm_margin, cc.table_margin) == (ARM_ARM_MARGIN_M, ARM_TABLE_MARGIN_M)


def test_a_trajectory_through_a_self_collision_fails_only_with_check_self(cloth):
    cc = cloth.check["open"]
    park = {f"{s}_": cloth.park_q[s] for s in MO.SIDES}
    bad = dict(park, left_=WRIST_INTO_UPPER_ARM)
    plain = cc.trajectory([park, bad], check_table=False)
    checked = cc.trajectory([park, bad], check_table=False, check_self=True)
    assert not checked.ok and checked.min_self < SELF_MARGIN_M and plain.min_self == math.inf
    assert plain.ok or plain.first_bad_sample >= checked.first_bad_sample


# -- the exemptions (training/executor/self_collision.json) ------------------------------------------------------------


def test_the_exemption_file_covers_every_pair_of_the_cloth_arm_once():
    data = SCK.load()
    assert data["margin_m"] == SELF_MARGIN_M
    keys = [SCK.pair_key(p["a"], p["b"]) for p in data["pairs"]]
    assert len(keys) == len(set(keys))
    for side in MO.SIDES:
        rig = M.compose_cloth_rig([ArmPlacement(side)], table=False, jaw_q=0.0)
        m = rig.model
        p = f"{side}_"
        cc = CollisionChecker(rig)
        labels = {_label(m, g, p) for g in cc.arm_geoms[p]}
        universe = {SCK.pair_key(a, b) for a, b in itertools.combinations(sorted(labels), 2)}
        assert universe == set(keys)
    assert {p["class"] for p in data["pairs"]} <= set(SCK.CLASSES)


def test_exempt_contact_everywhere_pairs_touch_at_random_configurations_and_checked_pairs_have_a_witness():
    """Each 'contact_everywhere' pair is in contact at 200 fresh random configurations of the measurement model (every
    joint in its range); each checked pair's recorded witness configuration puts it at least the margin apart."""
    data = SCK.load()
    mm = SCK.measurement_model("left")
    rng = np.random.default_rng(2026)
    qs = [mm.random_q(rng) for _ in range(200)]
    for p in data["pairs"]:
        a, b = mm.geom(p["a"]), mm.geom(p["b"])
        if p["class"] == "contact_everywhere":
            for q in qs:
                mm.set(q)
                assert mm.distance(a, b) <= 0.0, (p["a"], p["b"])
        elif p["class"] == "checked":
            mm.set(np.asarray(p["witness_q"], float))
            assert mm.distance(a, b) >= SELF_MARGIN_M - 1e-9, (p["a"], p["b"])


def test_collider_artefact_pairs_are_inside_the_margin_at_a_park_pose_and_gripper_pairs_are_moved_by_no_arm_joint():
    data = SCK.load()
    park = park_q()
    for p in data["pairs"]:
        if p["class"] == "collider_artefact":
            assert min(p["park_m"].values()) < SELF_MARGIN_M, (p["a"], p["b"])
            for side in MO.SIDES:
                mm = SCK.measurement_model(side)
                mm.set(mm.q_at(park[side]))
                assert mm.distance(mm.geom(p["a"]), mm.geom(p["b"])) == pytest.approx(p["park_m"][side], abs=1e-9)
        if p["class"] == "gripper_internal":
            assert set(p["path_dofs"]) <= {"gripper", "lower_z", "upper_z"}
        if p["class"] == "checked":
            assert min(p["park_m"].values()) >= SELF_MARGIN_M


def test_the_executors_checked_pairs_are_the_files_checked_pairs(cloth):
    data = SCK.load()
    checked = {SCK.pair_key(p["a"], p["b"]) for p in data["pairs"] if p["class"] == "checked"}
    for jaw in ("open", "closed"):
        cc = cloth.check[jaw]
        for s in MO.SIDES:
            got = {SCK.pair_key(_label(cc.model, a, f"{s}_"), _label(cc.model, b, f"{s}_")) for a, b in cc.self_pairs[f"{s}_"]}
            assert got == checked
    # the jaw against the forearm and the wrist against the upper arm are checked, the adjacent links are not
    assert SCK.pair_key("base", "link:Lower_Arm") in checked
    assert SCK.pair_key("link:Upper_Arm", "link:wrist_yaw") in checked
    assert SCK.pair_key("link:Upper_Arm", "link:Lower_Arm") not in checked


# -- a collider artefact needs its evidence (review of PR #37) --------------------------------------------------------


def _artefact(a: str, b: str, servo_free_min_m=None) -> dict:
    rec = {"a": a, "b": b, "class": "collider_artefact", "evidence": {}}
    if servo_free_min_m is not None:
        rec["evidence"]["servo_free_wrist_box"] = {"min_m": servo_free_min_m}
    return rec


def test_a_collider_artefact_is_accepted_only_as_wrist_yaws_box_clear_of_the_part_without_the_servo():
    """A pair below the margin at a park is exempt as a box artefact only when it is wrist_yaw's box against another
    geom and wrist_yaw's box without the gripper servo's shells is clear of that geom (distance > 0). Anything else
    below the margin at a park is refused, so a changed arm cannot exempt a real near-contact without evidence."""
    SCK.require_artefact_evidence(_artefact("deck", "link:wrist_yaw", 0.0293))
    SCK.require_artefact_evidence(_artefact("link:wrist_yaw", "pinion", 0.0021))
    with pytest.raises(RuntimeError, match="collider_artefact"):
        SCK.require_artefact_evidence(_artefact("base", "link:Lower_Arm"))  # not wrist_yaw's box
    with pytest.raises(RuntimeError, match="collider_artefact"):
        SCK.require_artefact_evidence(_artefact("deck", "link:wrist_yaw"))  # no servo-free evidence
    with pytest.raises(RuntimeError, match="collider_artefact"):
        SCK.require_artefact_evidence(_artefact("deck", "link:wrist_yaw", 0.0))  # the servo-free box touches the part
    with pytest.raises(RuntimeError, match="collider_artefact"):
        SCK.require_artefact_evidence(_artefact("deck", "link:wrist_yaw", -0.001))


def test_the_committed_collider_artefacts_carry_their_evidence_on_both_arms():
    arts = [p for p in SCK.load()["pairs"] if p["class"] == "collider_artefact"]
    assert len(arts) == 4
    for p in arts:
        SCK.require_artefact_evidence(p)
        assert p["evidence"]["servo_free_wrist_box_right_min_m"] > 0.0, (p["a"], p["b"])


def test_measure_refuses_a_collider_artefact_whose_servo_free_box_is_not_clear(monkeypatch):
    """measure() itself applies the rule: with wrist_yaw's servo-free box made to touch every part, the wrist_yaw–jaw
    pairs below the margin at a park have no evidence, and the measurement stops instead of exempting them. A coarse
    measurement (small grids, 200 random configurations, the CAD maps stubbed) is enough to reach them."""
    monkeypatch.setattr(SCK, "GRID_POINTS", {1: 5, 2: 3, 3: 3})
    monkeypatch.setattr(SCK, "_measure_cad_map", lambda mm, la, lb, joints: {"joints": list(joints), "stub": True})
    monkeypatch.setattr(SCK, "_servo_free_distance", lambda mm, wy, other, box: 0.0)
    with pytest.raises(RuntimeError, match="collider_artefact"):
        SCK.measure(200, 4500)
