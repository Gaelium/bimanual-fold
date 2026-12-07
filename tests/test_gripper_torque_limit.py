"""The gripper servo's lowered torque limit (Connor, 7 Dec 2026, answers 15 and 17; decision 049).

"Keep the 1.0 mm blades and lower the gripper servo's torque limit so tip force tops out near 10 N. That puts the
blade near 0.6 of buckling and also caps thick bundles."

Decision 031's force path: the servo turns a 20-tooth module-1.25 pinion (pitch radius 12.5 mm), so the force on the
rack, the carriage, the grip x-flexure and the pads is the servo torque over 12.5 mm; the grip flexure sets the force
below the limit (1.679 N/mm times 4 mm of overtravel plus the bundle). The limit is a second cap below the variant's
1.765 N m one (0.6 of stall, the bridge's cap, which stays): in the profile it is a new per-joint key, in the model
the gripper joint's actuator force range (MuJoCo's `actuatorfrcrange`), so the actuator's own forcerange, which
tests/test_gripper_model.py pins at +-141.2 N, is unchanged.
"""

from __future__ import annotations

import json

import mujoco
import numpy as np
import pytest

from hardware.gripper import checks as C
from hardware.gripper import model as M
from hardware.gripper.cad import params as P
from tools import arm_model as am

TIP_FORCE_N = 10.0  # Connor's "near 10 N", taken as 10.0 N exactly (decision 049)
R_M = P.R_PITCH / 1000.0


def test_the_limit_is_10_N_at_the_tips_and_0_125_N_m_at_the_servo() -> None:
    assert M.GRIPPER_TIP_FORCE_LIMIT_N == TIP_FORCE_N
    assert M.gripper_torque_limit_n_m() == pytest.approx(0.125, abs=1e-12)
    s = json.loads((am.REPO_ROOT / "models" / "servos.json").read_text())
    stall = float(s["servos"]["STS3215"]["derived"]["stall_torque_N_m"])
    cap = float(s["servos"]["STS3215"]["derived"]["capped_torque_N_m"])
    assert M.gripper_torque_limit_n_m() / stall == pytest.approx(0.0425, abs=5e-4)
    assert M.gripper_torque_limit_n_m() / cap == pytest.approx(0.0708, abs=5e-4)
    assert M.gripper_torque_limit_n_m() < cap  # stricter than the bridge's 0.6 cap, which stays


@pytest.mark.parametrize("side", am.SIDES)
def test_the_cloth_profiles_carry_the_limit_and_keep_the_cap(side: str) -> None:
    prof = json.loads(M.variant_profile_path(side).read_text())
    g = prof["actuatorConfig"]["perJoint"][f"{side}_gripper"]
    assert g["actuatorfrcrange"] == [-TIP_FORCE_N, TIP_FORCE_N]
    assert g["forcerange"] == [-141.2, 141.2]  # the variant's 0.6-of-stall cap (decision 031), unchanged
    assert g["actuatorfrcrange"][1] * R_M == pytest.approx(M.gripper_torque_limit_n_m(), abs=1e-12)
    for name, entry in prof["actuatorConfig"]["perJoint"].items():  # only the gripper gets the second cap
        assert ("actuatorfrcrange" in entry) == name.endswith("gripper"), name


@pytest.mark.parametrize("side", am.SIDES)
def test_the_stock_profiles_have_no_second_cap(side: str) -> None:
    prof = json.loads(am.profile_path(side).read_text())
    assert all("actuatorfrcrange" not in e for e in prof["actuatorConfig"].get("perJoint", {}).values())


def _gripper(m: mujoco.MjModel, prefix: str) -> tuple[int, int, int]:
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, prefix + "gripper")
    a = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, prefix + "gripper")
    return j, a, int(m.jnt_dofadr[j])


def _models() -> list[tuple[str, mujoco.MjModel, str]]:
    from tools import rig_model as rmod

    rig = rmod.load_rig(M.RIG_DIR / "rig.xml")
    single = M.actuated_variant_spec("left", "left_").compile()
    composed = rmod.compose(json.loads((M.RIG_DIR / "rig.json").read_text())).compile()
    return [("rig.xml", rig, "left_"), ("rig.xml", rig, "right_"), ("actuated_variant_spec", single, "left_"),
            ("compose(rig-cloth)", composed, "right_")]


def test_the_cloth_models_clamp_the_slide_force_at_the_limit() -> None:
    """Every way the cloth arm is built (rig.xml, the composed manifest the executor's arm_spec uses, the single-arm
    variant of decision 031's checks) clamps the force the gripper actuator puts on the slide at +-10 N; below it the
    actuator's force passes unchanged."""
    for label, m, prefix in _models():
        j, a, dof = _gripper(m, prefix)
        assert m.jnt_actfrclimited[j], label
        assert m.jnt_actfrcrange[j].tolist() == pytest.approx([-TIP_FORCE_N, TIP_FORCE_N], abs=1e-9), label
        assert m.actuator_forcerange[a].tolist() == pytest.approx([-141.2, 141.2], abs=1e-9), label
        kp = float(m.actuator_gainprm[a, 0])
        for demand, applied in ((5.0, 5.0), (12.9, TIP_FORCE_N), (30.0, TIP_FORCE_N), (-20.0, -TIP_FORCE_N)):
            d = mujoco.MjData(m)
            q = 0.02
            d.qpos[m.jnt_qposadr[j]] = q
            d.ctrl[a] = q + demand / kp
            mujoco.mj_forward(m, d)
            assert d.qfrc_actuator[dof] == pytest.approx(applied, abs=1e-6), (label, demand)


def test_the_arm_joints_have_no_second_cap() -> None:
    for label, m, prefix in _models():
        for jn in am.JOINTS[:6]:
            j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, prefix + jn)
            assert not m.jnt_actfrclimited[j], (label, jn)


def test_the_lower_blade_is_near_0_6_of_its_euler_load_at_the_limit() -> None:
    """Decision 031's blade-pair check at the limit: the more compressed lower z-blade with the force at the
    fingertips (the worst line) carries 0.615 of its Euler load (0.92 at C4's 15 N); 0.508 at the pad's centroid.
    The upper z-flexure's worst blade is at 0.264; both pairs at 0.34-0.36 of their sway loads."""
    worst = C.z_blades_under_grip("lower_z", TIP_FORCE_N)
    assert worst["force_line"] == "tip"
    assert worst["compression_frac_euler"] == pytest.approx(0.615, abs=0.001)
    assert C.z_blades_under_grip("lower_z", TIP_FORCE_N, "pad_centroid")["compression_frac_euler"] == pytest.approx(0.508, abs=0.001)
    assert C.z_blades_under_grip("lower_z", TIP_FORCE_N, "pad_top")["compression_frac_euler"] == pytest.approx(0.582, abs=0.001)
    up = C.z_blades_under_grip("upper_z", TIP_FORCE_N)
    assert up["compression_frac_euler"] == pytest.approx(0.264, abs=0.001)
    assert worst["frac_sway"] == pytest.approx(0.342, abs=0.001) and up["frac_sway"] == pytest.approx(0.357, abs=0.001)
    lim = C.grip_limit(TIP_FORCE_N)
    assert lim["lower_blade_frac_euler_worst"] == worst["compression_frac_euler"]


def test_c4_holds_at_the_limit_and_the_limit_caps_thick_bundles() -> None:
    """C4's 5-15 N at the pads: empty 6.72 N (the flexure's preload, below the limit), and 10 N at Tier-1's four layers
    (12.89 N without the limit). The limit binds from a 1.955 mm bundle (two layers of the 0.919 mm cloth, 1.838 mm,
    close at 9.80 N); at the limit the grip flexure is 5.955 mm deflected, short of its 8.8 mm stop, so a bundle over
    4.8 mm (which reached the stop before) also gets 10 N, and the servo stalls at its limit short of its command."""
    lim = C.grip_limit(TIP_FORCE_N)
    rows = {r["layers"]: r for r in lim["rows"]}
    assert rows[0]["pad_force_N"] == pytest.approx(6.717, abs=1e-3) and not rows[0]["at_limit"]
    assert rows[2]["pad_force_N"] == pytest.approx(9.804, abs=1e-3) and not rows[2]["at_limit"]
    assert rows[4]["pad_force_N"] == TIP_FORCE_N and rows[4]["at_limit"]
    assert rows[4]["pad_force_without_limit_N"] == pytest.approx(12.89, abs=1e-2)
    assert all(C.C4_RANGE_N[0] <= rows[n]["pad_force_N"] <= C.C4_RANGE_N[1] for n in (0, 4))
    assert lim["bundle_at_limit_mm"] == pytest.approx(1.955, abs=1e-3)
    assert lim["flexure_at_limit_mm"] == pytest.approx(5.955, abs=1e-3)
    assert lim["flexure_at_limit_mm"] < P.BLADE["upper_x"]["travel"]
    thick = C.grip_limit(TIP_FORCE_N, bundles_mm=(4.8, 6.0, 10.0))["bundles"]
    for b in thick:
        assert b["pad_force_N"] == TIP_FORCE_N and b["at_limit"] and not b["flexure_at_stop"]
        assert b["horn_short_of_command_mm"] == pytest.approx(P.OVERTRAVEL_CMD + b["bundle_mm"] - 5.955, abs=1e-3)


def test_without_the_limit_a_bundle_past_the_stop_is_set_by_the_servo_not_the_flexure() -> None:
    """Without the limit, a bundle over 4.8 mm puts the grip flexure on its 8.8 mm stop and the servo's position loop
    sets the force, up to the 141.2 N cap (decision 031, question 4): the flexure's linear force is not the force
    there, so the row gives none and says so. Below the stop the without-limit force is the flexure's."""
    rows = {b["bundle_mm"]: b for b in C.grip_limit(TIP_FORCE_N, bundles_mm=(4.0, 4.8, 6.0, 10.0))["bundles"]}
    assert rows[4.0]["pad_force_without_limit_N"] == pytest.approx(1.6793 * 8.0, abs=1e-2)
    assert not rows[4.0]["without_limit_flexure_at_stop"]
    for b in (4.8, 6.0, 10.0):
        assert rows[b]["without_limit_flexure_at_stop"], b
        assert rows[b]["pad_force_without_limit_N"] is None, b
