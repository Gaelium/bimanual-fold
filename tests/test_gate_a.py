"""Gate A runs (training.studies.gate_a): the commanded path, the recording file and the output parsers."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from tools import rig_model as rmod
from training.studies.gate_a import common as C
from training.studies.gate_a import native_replay as N
from training.studies.gate_a import robot_sim_suites as S


class RunnerRef:
    """A line-for-line port of robot-sim's TrajectoryRunner.step (packages/mujoco-web-loader/src/physics/
    TrajectoryRunner.ts at the pin), stepped per tick as the worker does."""

    def __init__(self, poses: list[N.KeyPose], c0: np.ndarray, speed: float):
        self.poses, self.c, self.speed = poses, np.asarray(c0, float).copy(), speed
        self.i, self.at_pose, self.dwell, self.finished = 0, False, 0.0, False

    def step(self, dt: float) -> np.ndarray:
        remaining = max(dt, 0.0)
        while remaining > 0 and not self.finished:
            pose = self.poses[self.i]
            if not self.at_pose:
                gap = pose.ctrl - self.c
                max_gap = float(np.max(np.abs(gap)))
                step = self.speed * remaining
                if step < max_gap:
                    self.c = self.c + np.sign(gap) * np.minimum(np.abs(gap), step)
                    remaining = 0.0
                    break
                self.c = pose.ctrl.copy()
                remaining -= max_gap / self.speed
                self.at_pose, self.dwell = True, pose.dwell
            if self.dwell > remaining:
                self.dwell -= remaining
                remaining = 0.0
                break
            remaining -= self.dwell
            self.dwell, self.at_pose = 0.0, False
            if self.i + 1 < len(self.poses):
                self.i += 1
            else:
                self.finished = True
        return self.c.copy()


def _random_poses(rng: np.random.Generator, n: int) -> list[N.KeyPose]:
    poses = [N.KeyPose(f"p{i}", rng.uniform(-1.5, 1.5, 7), float(rng.choice([0.0, 0.0, 0.25, 0.4]))) for i in range(n)]
    poses.insert(2, N.KeyPose("repeat", poses[1].ctrl.copy(), 0.3))  # a pose equal to the current command
    return poses


@pytest.mark.parametrize("seed", range(6))
def test_command_vertices_is_the_path_trajectory_runner_commands(seed: int) -> None:
    rng = np.random.default_rng(seed)
    c0, poses, speed = rng.uniform(-1, 1, 7), _random_poses(rng, 6), float(rng.uniform(0.5, 1.2))
    times, cmds = N.command_vertices(c0, poses, speed)
    assert np.all(np.diff(times) >= 0) and times[0] == 0.0
    ref, dt, worst = RunnerRef(poses, c0, speed), 1.0 / 60.0, 0.0
    for k in range(1, int(times[-1] / dt) + 120):
        c = ref.step(dt)
        worst = max(worst, float(np.max(np.abs(c - N.command_at(times, cmds, k * dt)))))
    assert ref.finished
    assert worst < 1e-9
    assert np.array_equal(cmds[-1], poses[-1].ctrl)


def test_merged_waypoints_hold_a_finished_arm_and_keep_every_vertex() -> None:
    a = (np.array([0.0, 1.0, 2.0]), np.array([[0.0], [1.0], [1.0]]))
    b = (np.array([0.0, 0.5, 3.0]), np.array([[0.0], [0.5], [3.0]]))
    t, wps = N.merged_waypoints({"left_": a, "right_": b})
    assert list(t) == [0.0, 0.5, 1.0, 2.0, 3.0]
    assert [float(w["left_"][0]) for w in wps] == [0.0, 0.5, 1.0, 1.0, 1.0]
    assert [float(w["right_"][0]) for w in wps] == [0.0, 0.5, 1.0, 2.0, 3.0]


def test_air_knots_run_from_above_the_pick_to_above_the_place() -> None:
    from training.studies.two_arm_motion import plan as P

    pick, place = np.array([0.0, 0.1, 0.02]), np.array([0.05, 0.3, 0.03])
    up = [np.full(6, 100.0 + i) for i in range(10)]
    a, b = pick + [0, 0, P.LIFT_M], place + [0, 0, P.LIFT_M]
    apex = (a + b) / 2
    apex[2] = max(P.APEX_Z_M, apex[2])
    n_a = math.ceil(np.linalg.norm(apex - a) / P.STEP_M)
    n_b = math.ceil(np.linalg.norm(b - apex) / P.STEP_M)
    n_down = math.ceil(P.LIFT_M / P.STEP_M)
    seq = [np.full(6, 200.0 + i) for i in range(n_a + n_b + n_down)]
    carry = SimpleNamespace(pick=SimpleNamespace(p=pick, up=up, q=np.zeros(6)), place=SimpleNamespace(p=place),
                            knots=[np.zeros(6), *up, *seq])
    air = N.air_knots(carry)
    assert len(air) == 1 + n_a + n_b
    assert air[0][0] == 109.0 and air[1][0] == 200.0 and air[-1][0] == 200.0 + n_a + n_b - 1


def _poses() -> dict[str, list[N.KeyPose]]:
    return {pre: [N.KeyPose("a", np.arange(7) * 0.1, 0.5), N.KeyPose("b", np.zeros(7), 0.0)] for pre in ("left_", "right_")}


def test_recording_places_the_rig_arms_at_rig_json_with_park_homes(tmp_path) -> None:
    manifest = rmod.load_manifest()
    rec = N.recording(manifest, _poses(), 0.8, C.REPO_ROOT)
    assert rec["format"] == "robot-sim-rigid-multi/1" and rec["environment"] == "empty"
    for r, m in zip(rec["robots"], manifest["robots"]):
        assert (r["id"], r["position"], r["quaternion"], r["fixedBase"]) == (m["id"], m["basePosition"], m["baseQuaternion"], True)
        assert r["urdf"] == str(C.REPO_ROOT / m["urdf"]) and r["meshDir"] == str(C.REPO_ROOT / m["meshDir"])
        assert r["profile"] == f"profiles/{m['id']}.profile.json"
        assert r["trajectory"]["maxSpeed"] == 0.8 and all(len(p["ctrl"]) == 7 for p in r["trajectory"]["poses"])
    parks = json.loads((C.REPO_ROOT / "models/rig/park_poses.json").read_text())["arms"]
    for m in manifest["robots"]:
        home = N.park_home(manifest, m["joints"])
        assert home == [*parks[m["id"]]["q_rad"], parks[m["id"]]["gripper_rad"]]
        prof = json.loads((C.REPO_ROOT / m["servoProfile"]).read_text())
        out = N.derived_profile(prof, m["joints"], home)
        assert out["actuatorConfig"]["homeQpos"] == home
        assert prof["actuatorConfig"]["homeQpos"] != home  # the committed profile is not changed
        assert {k: v for k, v in out.items() if k != "actuatorConfig"} == {k: v for k, v in prof.items() if k != "actuatorConfig"}
        with pytest.raises(ValueError):
            N.derived_profile(prof, list(reversed(m["joints"])), home)


REPLAY_OUT = """identity: 1640 ticks, max |dq| = 2.345e-07 rad at tick 812 (tolerance 1e-06) → PASS
  robot left: max |dq| = 1.200e-07 rad
  robot right: max |dq| = 2.345e-07 rad
"""
RECORD_OUT = ("== rigid-multi fixture: 1640 ticks (27.333s sim), nq=28 nu=14, trajDone=true, max hinge travel "
              "left 3.142 rad, right 2.500 rad → /some/dir\n")


def test_parse_replay_and_recorder() -> None:
    r = N.parse_replay(REPLAY_OUT)
    assert r == {"ticks": 1640, "max_abs_dqpos_rad": 2.345e-07, "max_tick": 812, "tolerance_rad": 1e-06, "verdict": "PASS",
                 "per_robot_max_abs_dqpos_rad": {"left": 1.2e-07, "right": 2.345e-07}}
    assert N.parse_replay(REPLAY_OUT.replace("PASS", "MISS"))["verdict"] == "MISS"
    with pytest.raises(ValueError):
        N.parse_replay("gate failure: unknown trace format")
    rec = N.parse_recorder(RECORD_OUT)
    assert rec == {"ticks": 1640, "sim_time_s": 27.333, "nq": 28, "nu": 14, "trajectories_done": True,
                   "max_hinge_travel_rad": {"left": 3.142, "right": 2.5}}


VITEST_OUT = """
 ✓ src/store/projectRobots.mujoco.test.ts > Gate A building block: two robots survive save, reload, export and re-import > opens the two-robot project as one 14-actuator scene and runs the script 2310ms
 × src/storage/ProjectSerializer.multiRobot.test.ts > zip > keeps base poses 12ms
 ↓ src/storage/sceneOptions.storage.test.ts > skipped one

 Test Files  1 failed | 3 passed (4)
      Tests  1 failed | 30 passed | 1 skipped (32)
"""
PYTEST_OUT = """training/tests/test_multi_robot_runner.py::test_a PASSED [ 50%]
training/tests/test_multi_robot_runner.py::test_b PASSED [100%]
============================== 2 passed in 3.21s ===============================
"""


def test_parse_vitest_and_pytest() -> None:
    v = S.parse_vitest(VITEST_OUT)
    assert v["files"] == {"failed": 1, "passed": 3, "total": 4}
    assert v["tests"] == {"failed": 1, "passed": 30, "skipped": 1, "total": 32}
    assert [c["status"] for c in v["cases"]] == ["passed", "failed", "skipped"]
    assert v["cases"][0]["name"].startswith(S.GATE_A_BLOCK) and v["cases"][0]["name"].endswith("runs the script")
    p = S.parse_pytest(PYTEST_OUT)
    assert p["tests"] == {"passed": 2} and [c["status"] for c in p["cases"]] == ["passed", "passed"]


# Shaped like robot-sim e2e/bimanual-plan.spec.ts's output at the pin (numbers from robot-sim PR #53's description).
PLAN_OUT = """GOLDEN RUN — bimanual plan:
  both arms: duration 4.438 s, 452 samples, plan min arm-arm 0.0633 m; first move {"arm-left":0.784,"arm-right":0.784}; lag {"arm-left":0.2061,"arm-right":0.2061}; final {"arm-left":0.0182,"arm-right":0.0182}; 310 states
  left reach: lag 0.2189 rad, final 0.0220 rad
  into contact: robot "arm-right" goal 0: every IK solution (25) collides; first: arm-right:right_Fixed_Jaw – arm-left:left_wrist_yaw at -58.6 mm (margin 10.0 mm)
  through: the path at t = 0.869 s collides: arm-right:right_Moving_Jaw – arm-left:left_Lower_Arm at 7.3 mm (margin 10.0 mm)
  stale near miss: runPlan failed: run-plan: robot "arm-right" moved since planning: code=world-changed; robot=arm-right
  near miss: plan min arm-arm 0.0172 m; lag 0.2191 rad, final 0.0110 rad; clearance at rest 0.0384 m
  ✓  1 [chromium] › e2e/bimanual-plan.spec.ts:327:3 › Two arms in the app › both arms track planned trajectories (18.8s)
REFUSALS — run-plan and plan-trajectory:
  runPlan failed: run-plan: a trajectory is running on robot "arm-left".: code=robot-busy
  ✓  2 [chromium] › e2e/bimanual-plan.spec.ts:501:3 › Two arms in the app › run-plan refuses (2.0s)

  2 passed (21.5s)
"""


def test_parse_playwright_and_the_plan_golden_run() -> None:
    pw = S.parse_playwright(PLAN_OUT)
    assert pw["counts"] == {"passed": 2} and [t["status"] for t in pw["tests"]] == ["passed", "passed"]
    g = S.parse_plan_golden(PLAN_OUT)
    assert g["both_arms"]["duration_s"] == 4.438 and g["both_arms"]["samples"] == 452 and g["both_arms"]["same_first_state"]
    assert g["into_contact"]["distance_mm"] == -58.6 and g["into_contact"]["margin_mm"] == 10.0
    assert g["through_path"] == {"t_s": 0.869, "pair": "arm-right:right_Moving_Jaw – arm-left:left_Lower_Arm",
                                 "distance_mm": 7.3, "margin_mm": 10.0}
    assert g["near_miss"]["clearance_at_rest_m"] == 0.0384 and "world-changed" in g["stale_near_miss_refusal"]
    assert g["refusals"] == ['runPlan failed: run-plan: a trajectory is running on robot "arm-left".: code=robot-busy']
    for _, _, _, caption in S.CURATED["bimanual-plan"]:
        assert caption(g)
    with pytest.raises(ValueError):
        S.parse_plan_golden("nothing")


def test_parse_rig_example() -> None:
    out = "[rig example] worst |q - park| after 3 s: 1.487e-3 rad\n[rig example] worst |q - park| running the example controller: 1.503e-3 rad\n"
    r = S.parse_rig_example(out)
    assert r["worst_q_minus_park_after_3s_rad"] == 1.487e-3 and r["worst_q_minus_park_running_controller_rad"] == 1.503e-3
    assert len(r["lines"]) == 2


def test_records_carry_no_machine_paths(tmp_path) -> None:
    rs, raw = tmp_path / "rs", tmp_path / "raw" / "runs" / "R"
    ran = C.Ran([str(tmp_path / "py"), "-m", "x", "--out", str(raw / "package")], str(rs), 0, 1.0, raw / "l.log", "")
    rec = ran.record("../bimanual-fold-raw/runs/R/l.log", {str(rs): "<robot-sim>", str(raw): C.raw_rel("R"), str(tmp_path / "py"): "<py>"})
    assert str(tmp_path) not in json.dumps(rec)
    assert rec["argv"] == ["<py>", "-m", "x", "--out", "../bimanual-fold-raw/runs/R/package"] and rec["cwd"] == "<robot-sim>"


def test_generated_playwright_config_avoids_the_reserved_ports(tmp_path) -> None:
    cfg = S.playwright_config(tmp_path / "rs", tmp_path / "raw", "R")
    assert f"--port {S.PORT} --strictPort" in cfg and "reuseExistingServer: false" in cfg
    assert S.PORT >= 5300 and not any(p in cfg for p in ("5173", "5174", "5183"))
    assert "VITE_E2E_BYPASS_AUTH: '1'" in cfg


def test_run_id_and_raw_paths() -> None:
    import datetime as dt

    assert C.run_id(dt.datetime(2026, 12, 3, 1, 2, 3), "roundtrip") == "20261203-010203-A-roundtrip"
    assert C.raw_rel("R", "logs", "x.log") == "../bimanual-fold-raw/runs/R/logs/x.log"


def test_tracking_reads_each_robots_hinges_after_its_free_base() -> None:
    robots = {"robots": [
        {"id": "left", "joints": ["left/_simulo_floating_base", "a", "g"], "actuatorJoints": ["a", "g"], "actuators": ["a", "g"],
         "qposRange": [0, 9], "ctrlRange": [0, 2]},
        {"id": "right", "joints": ["right/_simulo_floating_base", "b", "h"], "actuatorJoints": ["b", "h"], "actuators": ["b", "h"],
         "qposRange": [9, 18], "ctrlRange": [2, 4]},
    ]}
    base = [0.0] * 7
    trace = {"qpos": [[*base, 0.1, 0.5, *base, 0.0, 0.0], [*base, 0.2, 0.5, *base, -0.3, 0.1]],
             "ctrl": [[0.0, 0.0, 0.0, 0.0], [0.25, 0.4, 0.0, 0.0]]}
    t = N.tracking(trace, robots)
    assert t["left"] == {"max_abs_error_rad": 0.1, "final_max_abs_error_rad": 0.05, "gripper_max_abs_error_rad": 0.5}
    assert t["right"] == {"max_abs_error_rad": 0.3, "final_max_abs_error_rad": 0.3, "gripper_max_abs_error_rad": 0.1}
    robots["robots"][0]["joints"][0] = "left_shoulder_pan"
    with pytest.raises(ValueError):
        N.tracking(trace, robots)


def test_parse_vitest_reads_the_last_summary_and_expected_failures() -> None:
    text = ("stdout | src/a.test.ts > prints\n Tests the thing (3)\n"
            " Test Files  170 passed (170)\n      Tests  2013 passed | 6 expected fail (2019)\n")
    vt = S.parse_vitest(text)
    assert vt["files"] == {"passed": 170, "total": 170}
    assert vt["tests"] == {"passed": 2013, "expected_fail": 6, "total": 2019}


def test_parse_frozen_prints_reads_the_s4_gates_and_the_am_arm_golden_run() -> None:
    text = (
        "[S4 gate 1] measured max |ort-web − python-ort| = 4.768e-7 ✓ src/physics/policyGates.mujoco.test.ts\n"
        "[S4 gate 2] per-seed |Δ final ee error| = 5.45e-4, 5.52e-4, 6.35e-4, 9.81e-4, 5.31e-4, 1.99e-3, 3.15e-4, "
        "1.08e-2, 6.74e-4, 1.22e-3; worst seed 7; first-hold-tick mismatches 7/10 (informational)\n"
        "GOLDEN RUN — AM-ARM load:\n  body count: 9, joints: 8, actuators: 7\n"
        "  max |joint angle| after settle: 0.0709 rad\n  base drift: 0.000004 m\n"
    )
    got = S.parse_frozen_prints(text)
    assert got == S.FROZEN_PRINTS
    assert S.parse_frozen_prints(text.replace("4.768e-7", "4.769e-7"))["s4_gate_1"] != S.FROZEN_PRINTS["s4_gate_1"]
    assert S.parse_frozen_prints("nothing here") == {k: None for k in S.FROZEN_PRINTS}
    # The tests print with process.stdout.write and no newline, so in Vitest's log the prints run together.
    joined = ("[S4 gate 1] measured max |ort-web − python-ort| = 4.768e-7[S4 gate 2] per-seed |Δ final ee error| = "
              + S.FROZEN_PRINTS["s4_gate_2"] + " (informational)Not implemented: HTMLCanvasElement's getContext()\n")
    got = S.parse_frozen_prints(joined)
    # Playwright's workers can interleave their output between the golden run's lines.
    mixed = text.replace("  max |joint angle|", "GOLDEN RUN — URDF load:\n  body count: 5\n[WebServer] x\n  max |joint angle|")
    assert S.parse_frozen_prints(mixed)["am_arm_golden"] == S.FROZEN_PRINTS["am_arm_golden"]
    assert (got["s4_gate_1"], got["s4_gate_2"]) == (S.FROZEN_PRINTS["s4_gate_1"], S.FROZEN_PRINTS["s4_gate_2"])


def test_classify_changes_flags_edited_tests_fixtures_and_protected_paths() -> None:
    name_status = "\n".join([
        "M\tsrc/components/Inspector/Inspector.tsx",
        "M\tsrc/dev/testHooks.ts",
        "M\ttraining/runner/replay.py",
        "M\tsrc/physics/foo.mujoco.test.ts",
        "D\te2e/physics-am-arm-load.spec.ts",
        "M\ttraining/tests/fixtures/reach-v1/trace.json",
        "R100\tpublic/models/am-arm200/a.stl\tpublic/models/am-arm200/b.stl",
        "M\tsrc/cloth/solver.ts",
        "M\ttraining/tests/test_replay.py",
        "M\ttraining/rl/artifacts/reach-v1/policy.onnx",
    ])
    got = S.classify_changes(name_status)
    assert got["changed"] == 10
    assert got["protected"] == [
        "src/physics/foo.mujoco.test.ts", "e2e/physics-am-arm-load.spec.ts", "training/tests/fixtures/reach-v1/trace.json",
        "public/models/am-arm200/a.stl", "src/cloth/solver.ts", "training/tests/test_replay.py",
        "training/rl/artifacts/reach-v1/policy.onnx",
    ]
    assert S.classify_changes("M\tsrc/dev/testHooks.ts\nM\tsrc/types/test-hooks.ts\n")["protected"] == []


def test_existing_tests_verdict_needs_every_part() -> None:
    good = dict(
        protected=[], frozen_files_changed=[], frozen_lines_missing=[], prints=dict(S.FROZEN_PRINTS),
        vitest={"exit": 0, "files": {"passed": 170, "total": 170}, "tests": {"passed": 2013, "expected_fail": 6, "total": 2019}},
        worker={"exit": 0, "tests": {"passed": 8}}, training={"exit": 0, "tests": {"passed": 120}},
        e2e={"exit": 0, "counts": {"passed": 25}},
    )
    assert S.existing_tests_verdict(**good) == ("PASS", [])
    bad = [
        ("protected", ["e2e/x.spec.ts"]),
        ("frozen_files_changed", ["packages/robot-sim-bridge/bridge/server.py"]),
        ("frozen_lines_missing", ["training/runner/replay.py"]),
        ("prints", {**S.FROZEN_PRINTS, "s4_gate_1": "4.769e-7"}),
        ("vitest", {**good["vitest"], "tests": {"passed": 2012, "failed": 1, "expected_fail": 6, "total": 2019}}),
        ("vitest", {**good["vitest"], "tests": {"passed": 2013, "skipped": 1, "expected_fail": 6, "total": 2020}}),
        ("vitest", {**good["vitest"], "tests": {"passed": 2014, "expected_fail": 5, "total": 2019}}),
        ("vitest", {**good["vitest"], "files": {"passed": 100, "total": 100}}),
        ("worker", {"exit": 1, "tests": {"passed": 8}}),
        ("training", {"exit": 0, "tests": {"passed": 30}}),
        ("e2e", {"exit": 0, "counts": {"passed": 25, "failed": 1}}),
    ]
    for key, value in bad:
        verdict, why = S.existing_tests_verdict(**{**good, key: value})
        assert verdict == "FAIL" and why, key


# ---------------------------------------------------------------------------
# Review round 1 (PR #15): worker caps, the cloth-gpu project, dirty after the run, media labels, notes
# ---------------------------------------------------------------------------

GOLDEN_AM = ("GOLDEN RUN — AM-ARM load:\n  body count: 9, joints: 8, actuators: 7\n"
             "  max |joint angle| after settle: 0.0709 rad\n  base drift: 0.000004 m\n")
CLOTH_OUT = """Running 36 tests using 7 workers

  ✓   1 [cloth-gpu] › e2e/cloth-drape.spec.ts:20:1 › drape settles on the sphere (12.3s)
  -   2 [cloth-gpu] › e2e/cloth-pinch.spec.ts:77:3 › G6-X2 › experiment harness
  ✘   3 [cloth-gpu] › e2e/cloth-perf.spec.ts:84:1 › M2 self-contact perf budget (timestamp queries, per-phase report) (1.2m)
  ✘   4 [cloth-gpu] › e2e/cloth-shirt.spec.ts:197:1 › M5 S3: the shirt MOVE demo — relocate + reposition (45.0s)
  ✓   5 [cloth-gpu] › e2e/cloth-lockstep.spec.ts:30:3 › lockstep › steps with the arm (850ms)

  1) [cloth-gpu] › e2e/cloth-perf.spec.ts:84:1 › M2 self-contact perf budget (timestamp queries, per-phase report)

    Error: expect(received).toBeLessThanOrEqual(expected)

    Expected: <= 15
    Received:    61

      100 |     expect(report.effective).toBeLessThanOrEqual(15)

  2) [cloth-gpu] › e2e/cloth-shirt.spec.ts:197:1 › M5 S3: the shirt MOVE demo — relocate + reposition

    Error: expect(received).toBe(expected) // Object.is equality

    Expected: true
    Received: false

  2 failed
    [cloth-gpu] › e2e/cloth-perf.spec.ts:84:1 › M2 self-contact perf budget (timestamp queries, per-phase report)
    [cloth-gpu] › e2e/cloth-shirt.spec.ts:197:1 › M5 S3: the shirt MOVE demo — relocate + reposition
  1 skipped
  2 passed (2.1m)
"""


def test_parse_playwright_reads_any_project_locations_and_long_durations() -> None:
    pw = S.parse_playwright(CLOTH_OUT)
    assert pw["counts"] == {"failed": 2, "skipped": 1, "passed": 2}
    assert [(t["status"], t["project"], t["file"], t["line"]) for t in pw["tests"]] == [
        ("passed", "cloth-gpu", "e2e/cloth-drape.spec.ts", 20), ("skipped", "cloth-gpu", "e2e/cloth-pinch.spec.ts", 77),
        ("failed", "cloth-gpu", "e2e/cloth-perf.spec.ts", 84), ("failed", "cloth-gpu", "e2e/cloth-shirt.spec.ts", 197),
        ("passed", "cloth-gpu", "e2e/cloth-lockstep.spec.ts", 30)]
    assert pw["tests"][2]["duration"] == "1.2m" and pw["tests"][1]["duration"] is None
    assert pw["tests"][2]["title"].endswith("M2 self-contact perf budget (timestamp queries, per-phase report)")
    fails = S.parse_playwright_failures(CLOTH_OUT)
    assert fails["cloth-perf.spec.ts:84"]["expected"] == "<= 15" and fails["cloth-perf.spec.ts:84"]["received"] == "61"
    assert fails["cloth-shirt.spec.ts:197"]["received"] == "false"
    assert fails["cloth-perf.spec.ts:84"]["error"] == "Error: expect(received).toBeLessThanOrEqual(expected)"


def _cloth_tests(failed: list[str], skipped: int = 6, passed: int = 23, extra: list[tuple[str, str]] = ()) -> dict:
    tests = [{"status": "failed", "file": f"e2e/{k.split(':')[0]}", "line": int(k.split(":")[1])} for k in failed]
    tests += [{"status": "skipped", "file": "e2e/cloth-pinch.spec.ts", "line": 100 + i} for i in range(skipped)]
    tests += [{"status": "passed", "file": "e2e/cloth-drape.spec.ts", "line": 200 + i} for i in range(passed)]
    tests += [{"status": s, "file": f"e2e/{k.split(':')[0]}", "line": int(k.split(":")[1])} for s, k in extra]
    counts = {}
    for t in tests:
        counts[t["status"]] = counts.get(t["status"], 0) + 1
    return {"counts": counts, "tests": tests}


def test_cloth_gpu_verdict_allows_only_the_baselines_failures() -> None:
    base = list(S.BASELINE_CLOTH_GPU_FAILURES)
    assert len(base) == 7 and sum(S.BASELINE_CLOTH_GPU.values()) == 36
    assert S.cloth_gpu_verdict(_cloth_tests(base)) == ("PASS", [])
    # A perf budget that passes under a lighter load is not a regression.
    assert S.cloth_gpu_verdict(_cloth_tests(base[1:], passed=24))[0] == "PASS"
    for pw in (
        _cloth_tests(base[:6], passed=23, extra=[("failed", "cloth-drape.spec.ts:20")]),  # a new failure
        _cloth_tests(base, skipped=7, passed=22),  # a test that ran at the baseline is now skipped
        _cloth_tests(base, passed=22),  # a test went missing
        _cloth_tests(base, passed=22, extra=[("flaky", "cloth-drape.spec.ts:20")]),
    ):
        verdict, why = S.cloth_gpu_verdict(pw)
        assert verdict == "FAIL" and why


def test_media_camera_labels_follow_how_the_spec_saved_each_file() -> None:
    assert S.media_camera("bimanual-plan.webm") == S.PAGE
    assert S.media_camera("bimanual-plan-viewport.webm") == S.SIMULO
    assert S.media_camera("bimanual-plan-2-both-tracked.png") == S.SIMULO  # captureFrame: the viewport canvas
    assert S.media_camera("bimanual-rig-viewport.png") == S.SIMULO  # a screenshot of the canvas element
    assert S.media_camera("bimanual-rig-page.png") == S.PAGE_STILL  # page.screenshot: the whole page
    assert S.media_camera("bimanual-rig-zed-left-rgb.png").startswith("Simulo camera")


def test_e2e_notes_name_only_the_media_the_spec_saved() -> None:
    assert "with video and stills" in S.e2e_notes("bimanual-plan", "PASS", {"passed": 2}, ["a.webm", "b.png"])
    rig = S.e2e_notes("bimanual-rig-example", "PASS", {"passed": 1}, ["bimanual-rig-page.png", "bimanual-rig-zed-left-rgb.png"])
    assert "video" not in rig and "with stills" in rig
    assert "with no media" in S.e2e_notes("bimanual-rig-example", "FAIL", {"failed": 1}, [])


class FakeSuites:
    """Stands in for robot-sim: records every command a run starts and answers with output shaped like the real logs."""

    def __init__(self, monkeypatch, tmp_path, dirty_after: bool = False):
        self.argv: list[list[str]] = []
        self.lines: list[dict] = []
        self.rows: list[list[str]] = []
        self.tmp = tmp_path
        self.records = [{"bimanual_fold_commit": "b" * 40, "robot_sim_commit": "r" * 40, "robot_sim_matches_lock": True,
                         "dirty": False}]
        self.records.append({**self.records[0], "dirty": dirty_after})
        self.calls = 0
        rs = tmp_path / "rs"
        (rs / "logs").mkdir(parents=True)

        def start(slug):
            import datetime as dt

            raw = tmp_path / "raw" / slug
            raw.mkdir(parents=True, exist_ok=True)
            return dt.datetime(2026, 12, 3, 2, 0, 0), f"20261203-020000-A-{slug}", rs, raw, dict(self.records[0]), 0.0

        def record_fields(repo_root=None):
            self.calls += 1
            return dict(self.records[min(self.calls, 1)])

        monkeypatch.setattr(S, "_start", start)
        monkeypatch.setattr(S, "_port_free", lambda port: True)
        monkeypatch.setattr(S, "_git", self.git)
        monkeypatch.setattr(S.robot_sim, "run_record_fields", record_fields)
        monkeypatch.setattr(C, "run_logged", self.run_logged)
        monkeypatch.setattr(C, "robot_sim_python", lambda rs: tmp_path / "py")
        monkeypatch.setattr(C, "tool_versions", lambda rs: {})
        monkeypatch.setattr(C, "append_registry", lambda line: self.lines.append(line))
        monkeypatch.setattr(C, "append_manifest", lambda rows: self.rows.extend(rows))
        monkeypatch.setattr(C, "CLIPS", tmp_path / "clips")

    @staticmethod
    def git(rs, *args):
        if args[0] == "show":
            return "\n".join(S.FROZEN_LINES.values()) + "\n"
        return "head\n" if args[0] == "rev-parse" else ""

    def run_logged(self, argv, cwd, log, env=None, timeout_s=3600):
        self.argv.append(list(argv))
        s = " ".join(argv)
        if "test:run" in s:
            text = ("[S4 gate 1] measured max |ort-web − python-ort| = 4.768e-7[S4 gate 2] per-seed |Δ final ee error| = "
                    + S.FROZEN_PRINTS["s4_gate_2"] + " (informational)\n Test Files  170 passed (170)\n"
                    "      Tests  2013 passed | 6 expected fail (2019)\n")
        elif "test:worker" in s:
            text = " Test Files  2 passed (2)\n      Tests  8 passed (8)\n"
        elif "vitest" in s:
            text = "".join(f" ✓ src/store/projectRobots.mujoco.test.ts > {S.GATE_A_BLOCK} > case {i} 10ms\n" for i in range(5))
            text += " Test Files  4 passed (4)\n      Tests  26 passed (26)\n"
        elif "pytest" in s:
            text = "training/tests/test_x.py::test_a PASSED\n============ 50 passed in 1.0s ============\n"
        elif "--project=cloth-gpu" in s:
            text = "".join(f"  ✘   {i} [cloth-gpu] › e2e/{k.split(':')[0]}:{k.split(':')[1]}:1 › t{i} (1.0s)\n"
                           for i, k in enumerate(S.BASELINE_CLOTH_GPU_FAILURES))
            text += "".join(f"  -   {50 + i} [cloth-gpu] › e2e/cloth-pinch.spec.ts:{300 + i}:3 › skipped {i}\n" for i in range(6))
            text += "".join(f"  ✓   {80 + i} [cloth-gpu] › e2e/cloth-drape.spec.ts:{400 + i}:3 › ok {i} (2.0s)\n" for i in range(23))
            text += "\n  7 failed\n  6 skipped\n  23 passed (9.0m)\n"
        elif S.SPECS["bimanual-plan"] in s:
            text = PLAN_OUT
        elif S.SPECS["bimanual-rig-example"] in s:
            text = ("[rig example] worst |q - park| after 3 s: 1.487e-3 rad\n"
                    "  ✓   1 [chromium] › e2e/bimanual-rig-example.spec.ts:30:3 › opens (8.0s)\n\n  1 passed (9.0s)\n")
        elif "playwright" in s:
            text = GOLDEN_AM + "  ✓   1 [chromium] › e2e/x.spec.ts:1:1 › t (1.0s)\n\n  24 passed (22.4s)\n"
        else:
            raise AssertionError(f"unexpected command {argv}")
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(text)
        return C.Ran(list(argv), str(cwd), 1 if "--project=cloth-gpu" in s else 0, 1.0, log, text)

    def run_all(self) -> list[int]:
        return [S.round_trip(), S.e2e("bimanual-plan"), S.e2e("bimanual-rig-example"), S.existing_tests(), S.cloth_gpu()]


def _flag(argv: list[str], name: str) -> int | None:
    vals = [a.split("=", 1)[1] for a in argv if a.startswith(name + "=")]
    return int(vals[-1]) if vals else None


def test_every_suite_caps_its_worker_processes(monkeypatch, tmp_path) -> None:
    fake = FakeSuites(monkeypatch, tmp_path)
    assert fake.run_all() == [0, 0, 0, 0, 0]
    vitest = [a for a in fake.argv if any(k in a for k in ("test:run", "test:worker", "vitest"))]
    playwright = [a for a in fake.argv if "playwright" in a]
    assert len(vitest) == 3 and len(playwright) == 4
    for a in vitest:
        assert _flag(a, "--maxWorkers") is not None and 1 <= _flag(a, "--maxWorkers") <= 10, a
    for a in playwright:
        assert _flag(a, "--workers") is not None and 1 <= _flag(a, "--workers") <= 10, a
    assert S.VITEST_MAX_WORKERS <= 10 and S.PLAYWRIGHT_WORKERS <= 10
    assert [line["gate"] for line in fake.lines] == ["A-round-trip", "A-e2e", None, "A-existing-tests",
                                                     "A-existing-tests-cloth-gpu"]
    assert all(line["dirty"] is False for line in fake.lines)
    cloth = fake.lines[-1]
    assert cloth["metrics"]["gate_a_existing_tests_cloth_gpu"]["verdict"] == "PASS"
    assert cloth["config"]["command"]["argv"][-1] == f"--workers={S.PLAYWRIGHT_WORKERS}"


def test_a_tree_that_changes_during_a_run_marks_it_dirty(monkeypatch, tmp_path) -> None:
    fake = FakeSuites(monkeypatch, tmp_path, dirty_after=True)
    fake.run_all()
    assert len(fake.lines) == 5
    for line in fake.lines:
        assert line["dirty"] is True and line["gate"] is None, line["run_id"]
