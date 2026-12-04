"""The servo-load check of Gate C and C5 (decision 031; review of PR #21, round 3).

The variant model caps every wrist and gripper actuator at 1.765 N m = 0.59993 of stall, so "force <= 60% of stall"
alone can never fail: a servo pinned at its cap reads 0.5999. The check also fails a step at the cap, and reports the
unclipped demand."""

from __future__ import annotations

import json

import mujoco
import numpy as np
import pytest

from hardware.gripper import servo_load as SL
from hardware.gripper import sim_checks as S
from hardware.gripper.cad import params as P
from tools import arm_model as am

RESULTS = am.REPO_ROOT / "hardware" / "gripper" / "results" / "sim_checks.json"


@pytest.fixture(scope="module")
def arm() -> tuple[mujoco.MjModel, np.ndarray]:
    """The C2 press model's rigid left arm: the variant's servos, the table, no self contacts."""
    m = S.press_model("left", False)
    aid = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"left_{j}") for j in am.JOINTS])
    return m, aid


def _monitor(m, aid) -> SL.ServoLoad:
    return S.servo_load_monitor(m, aid)


def _hold(m, aid, offset: dict[str, float], seconds: float = 0.3) -> dict:
    d = mujoco.MjData(m)
    q0 = np.zeros(len(am.JOINTS))
    q0[1] = 0.5  # shoulder lifted: the wrist carries the gripper's weight
    qadr = [m.jnt_qposadr[m.actuator_trnid[a, 0]] for a in aid]
    d.qpos[qadr] = q0
    ctrl = q0.copy()
    for j, v in offset.items():
        ctrl[am.JOINTS.index(j)] += v
    d.ctrl[aid] = ctrl
    mon = _monitor(m, aid)
    for _ in range(int(seconds / m.opt.timestep)):
        mujoco.mj_step(m, d)
        mon.update(d)
    return mon.result()


def test_the_variant_caps_the_wrist_and_gripper_just_under_60_percent_of_stall(arm) -> None:
    """Why the force alone cannot fail the row: the cap itself is 0.59993 of stall."""
    m, aid = arm
    caps = _monitor(m, aid).result()["cap_frac_stall"]
    for j in ("wrist_flex", "wrist_yaw_joint", "wrist_roll", "gripper"):
        assert caps[j] == pytest.approx(0.59993, abs=1e-4), (j, caps[j])
        assert caps[j] < SL.LIMIT_FRAC


def test_servo_load_fails_a_saturated_wrist_although_its_force_reads_under_60_percent(arm) -> None:
    """Command wrist_flex 1 rad from where it is: the servo pins at its cap. Its force reads <= 0.6 of stall, the demand
    far above, and the check fails."""
    m, aid = arm
    r = _hold(m, aid, {"wrist_flex": 1.0}, seconds=0.05)
    wf = r["joints"]["wrist_flex"]
    assert wf["max_frac_stall"] <= SL.LIMIT_FRAC  # the clipped force alone would pass
    assert wf["steps_at_cap"] > 0 and wf["steps_failed"] == wf["steps_at_cap"]
    assert wf["max_demand_frac_stall"] > 1.0
    assert not r["pass"] and r["failed"] == ["wrist_flex"]


def _gripper_state(m, aid, q: float, ctrl: float, qdot: float = 0.0) -> mujoco.MjData:
    d = mujoco.MjData(m)
    g = aid[am.JOINTS.index("gripper")]
    j = m.actuator_trnid[g, 0]
    d.qpos[m.jnt_qposadr[j]] = q
    d.qvel[m.jnt_dofadr[j]] = qdot
    d.ctrl[aid] = 0.0
    d.ctrl[g] = ctrl
    mujoco.mj_forward(m, d)
    return d


def test_servo_load_fails_the_gripper_past_its_grip_flexure_stop(arm) -> None:
    """The slide's kp is the grip flexure: ctrl - q is its deflection, and past the 8.8 mm stop the real servo pushes on
    to its cap while the model's spring force stays low. 10 mm of error fails; 8 mm (13.4 N) passes."""
    m, aid = arm
    assert S.servo_load_monitor(m, aid).result()["stop_error"]["gripper"] == pytest.approx(
        P.BLADE["upper_x"]["travel"] / 1000.0)
    for err, ok in ((0.008, True), (0.010, False)):
        mon = _monitor(m, aid)
        mon.update(_gripper_state(m, aid, 0.02, 0.02 + err))
        g = mon.result()["joints"]["gripper"]
        assert g["max_frac_stall"] < 0.1  # the spring force alone: 1679 N/m x 10 mm on 12.5 mm is 0.07 of stall
        assert (g["steps_failed"] == 0) is ok and g["steps_past_stop"] == (0 if ok else 1), (err, g)


def test_servo_load_fails_a_gripper_at_its_force_cap(arm) -> None:
    """The cap rule on the slide: a state whose demand exceeds 141.2 N (the jaw opening at 8 m/s against a closing
    command; kv is 30.5 N s/m) is at the cap, and its force on the pinion still reads under 60% of stall."""
    m, aid = arm
    mon = _monitor(m, aid)
    mon.update(_gripper_state(m, aid, 0.0, 0.005, qdot=-8.0))
    g = mon.result()["joints"]["gripper"]
    assert g["steps_at_cap"] == 1 and g["steps_failed"] == 1 and g["steps_past_stop"] == 0
    assert g["max_frac_stall"] <= SL.LIMIT_FRAC < g["max_demand_frac_stall"]


def test_servo_load_passes_a_held_pose_and_its_demand_is_the_applied_force(arm) -> None:
    """Holding a pose under gravity: nothing at its cap, the check passes, and below the cap the unclipped demand equals
    the force MuJoCo applies."""
    m, aid = arm
    r = _hold(m, aid, {})
    assert r["pass"] and r["failed"] == []
    for j, v in r["joints"].items():
        assert v["steps_at_cap"] == 0, j
        assert v["max_demand_frac_stall"] == pytest.approx(v["max_frac_stall"], abs=1e-4), j
    d = mujoco.MjData(m)
    d.qpos[m.jnt_qposadr[m.actuator_trnid[aid[1], 0]]] = 0.5
    d.ctrl[aid] = 0.0
    d.ctrl[aid[1]] = 0.5
    d.qvel[:] = 0.01
    mujoco.mj_forward(m, d)
    dm = SL.demand(m, d, aid)
    below = np.abs(dm) < m.actuator_forcerange[aid, 1]
    assert below.any()
    assert np.allclose(dm[below], d.actuator_force[aid][below], atol=1e-9)


def test_servo_load_fails_over_the_limit_without_a_cap(arm) -> None:
    """An actuator without a force cap fails when its torque exceeds 60% of stall."""
    m, aid = arm
    m2 = S.press_model("left", False)
    a = aid[am.JOINTS.index("wrist_flex")]
    m2.actuator_forcelimited[a] = 0
    d = mujoco.MjData(m2)
    mon = _monitor(m2, aid)
    assert mon.result()["cap_frac_stall"]["wrist_flex"] == float("inf")
    d.ctrl[a] = 1.0
    mujoco.mj_step(m2, d)
    mon.update(d)
    wf = mon.result()["joints"]["wrist_flex"]
    assert wf["steps_at_cap"] == 0 and wf["steps_over_limit"] == 1 and wf["steps_failed"] == 1


@pytest.fixture(scope="module")
def results() -> dict:
    if not RESULTS.exists():
        pytest.skip("hardware/gripper/results/sim_checks.json not written yet (python -m hardware.gripper.sim_checks)")
    return json.loads(RESULTS.read_text())


def test_registered_run_every_press_carries_the_per_step_servo_load(results: dict) -> None:
    press = [c for c in results["press"] if "hold_frac_stall" in c]
    assert press
    for c in press:
        sl = c["servo_load"]
        assert sl["steps"] > 0 and set(sl["joints"]) == set(am.JOINTS), c["tilt_deg"]
        assert c["servo_load_pass"] == all(not sl["joints"][j]["steps_failed"] for j in S.SERVO_LOAD_JOINTS)


def test_registered_run_flexure_presses_pass_the_servo_load_check_at_every_step(results: dict) -> None:
    """C2 with the flexures: no wrist or gripper servo at its cap or over 60% of stall at any step of any press, in any
    press variant (the grip preload added to the gripper)."""
    flex = [c for c in results["press"] if c.get("flexures") and "hold_frac_stall" in c]
    assert flex
    for c in flex:
        assert c["servo_load_pass"], (c["arm"], c["tilt_deg"], c["jaw"], c["kp_scale"], c["contact"], c["servo_load"]["failed"])


def test_registered_run_rigid_presses_at_the_cap_fail_the_servo_load_check(results: dict) -> None:
    """The rigid-finger comparison: every press whose wrist sits at its cap during the hold (`saturated`, the reading that
    showed 0.5999 of stall) fails the per-step check."""
    rigid = [c for c in results["press"] if c.get("flexures") is False and "hold_frac_stall" in c]
    sat = [c for c in rigid if c["saturated"]]
    assert sat
    for c in sat:
        assert not c["servo_load_pass"], c
    assert results["press_summary"]["rigid_kp1"]["servo_load_failed"] >= len(sat)
