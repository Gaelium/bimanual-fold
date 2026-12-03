"""Gate A runs that execute robot-sim's own tests at the pin and register their output.

round-trip (Gate A bullet 2, first half: identical joint trajectories after save, reload, export and re-import).
    robot-sim's multi-robot round-trip tests, unchanged, in the checkout tools.robot_sim finds:
    - src/store/projectRobots.mujoco.test.ts (PR #48, decision 014): two AM-ARM200s through the real SimClient and
      the worker's scene branches in-process; after the first open, after save and reopen, and after
      .robot-sim.zip export and import into a new project, one scripted 14-DoF control sequence gives
      bit-identical qpos and qvel and the same composed-scene dump; the training package of the reopened scene
      recompiles to the same model;
    - src/storage/ProjectSerializer.multiRobot.test.ts and src/export/training/generateTrainingPackage.multiRobot.test.ts
      (the .robot-sim.zip and training-package formats for N robots, PR #48);
    - src/storage/sceneOptions.storage.test.ts (a rig's scene options survive Dexie, reopen and the zip, PR #54);
    - training/tests/test_multi_robot_runner.py (the exported package re-imported by the native runner, PR #51).
    The tests use two stock AM-ARM200s, not this repo's rig arms (writing the same test on the rig arms is
    robot-sim work, not done here).

existing-tests (Gate A bullet 1: every existing test and frozen number unchanged), against the baseline ledger
    (docs/robot-sim-baseline.md, robot-sim 0044766):
    - static: `git diff --diff-filter=a --name-status BASELINE HEAD` lists no test, spec, fixture, artifact or
      protected file (public/models/am-arm200, src/cloth, oss/ogc-cloth); the bridge's safety files are unchanged;
      IDENTITY_TOLERANCE_RAD = 1e-6 is in training/runner/replay.py at both commits;
    - `pnpm test:run`, `pnpm test:worker` and the training pytest: nothing fails or is skipped, the 6 expected
      failures stay 6, and no count falls below the baseline's;
    - every e2e spec of the chromium project (the cloth-gpu project is its own command, cloth-gpu, below);
    - the S4 gates and the AM-ARM200 golden e2e print the ledger's frozen values.
    Run it alone under heavylock with MEMGUARD_TOTAL_GB=28 (the one raise the memory rules allow, for test:run and e2e).

cloth-gpu (Gate A bullet 1, the rest of the e2e): robot-sim's cloth-gpu Playwright project, every e2e/cloth-*.spec.ts in
    Chromium with WebGPU on Metal. These specs are not only src/cloth's: most open the app and drive it through
    window.__simuloTestHooks and the lockstep hooks (src/dev/testHooks.ts, src/dev/lockstepHooks.ts), the worker and the
    project store, which the bimanual work modified. Against the ledger (0044766: 36 tests, 23 passed, 7 failed, 6
    skipped; the seven failures are pre-existing: four perf budgets, the M4 double fold, M5 S2 and M5 S3): PASS when
    every failure is one of those seven, at most 6 are skipped, none is flaky and no test is missing. The perf budgets
    depend on machine load, so run it alone under heavylock with nothing else heavy.

e2e --spec bimanual-plan (Gate A bullet 3): e2e/bimanual-plan.spec.ts (PR #53) in Chromium on the GPU with
    SIMULO_MEDIA_DIR set, so the spec keeps a 1280x720 video of the page, a recording of the viewport canvas and
    stills. Two stock AM-ARM200s at the kinematics parity fixture's bases: both arms plan and track scripted
    trajectories at once; a grasp into the other arm and a path through it are rejected before anything moves.
e2e --spec bimanual-rig-example: e2e/bimanual-rig-example.spec.ts (PR #54): the "Bimanual T-shirt fold" example
    (this repo's rig, vendored at 34e52c2) opened from the dashboard; screenshots and both ZED Mini cameras.

Every command caps its worker processes (the memory rules allow at most 10): Vitest gets
--maxWorkers=VITEST_MAX_WORKERS (its run mode otherwise starts availableParallelism() - 1 forks, 14 on this Mac) and
Playwright --workers=PLAYWRIGHT_WORKERS (otherwise half the CPUs: 7 here, the count the baseline ran with).

robot-sim's playwright.config.ts binds port 5173, which is off limits on this machine, so the e2e uses a
generated config that spreads it and changes only testDir, outputDir, reporter, baseURL and the web server
(port PORT). It is written to the checkout's logs/ folder, which robot-sim's .gitignore ignores, so the
checkout stays clean, and copied to the raw folder.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import shutil
import socket
import subprocess
import time
from pathlib import Path

from tools import robot_sim
from training.studies.gate_a import common as C

VITEST_FILES = (
    "src/store/projectRobots.mujoco.test.ts",
    "src/storage/ProjectSerializer.multiRobot.test.ts",
    "src/export/training/generateTrainingPackage.multiRobot.test.ts",
    "src/storage/sceneOptions.storage.test.ts",
)
PYTEST_FILES = ("training/tests/test_multi_robot_runner.py",)
GATE_A_BLOCK = "Gate A building block: two robots survive save, reload, export and re-import"
SPECS = {"bimanual-plan": "e2e/bimanual-plan.spec.ts", "bimanual-rig-example": "e2e/bimanual-rig-example.spec.ts"}
PORT = 5331
SIMULO = "Simulo viewport (headless Chromium, GPU WebGL via ANGLE Metal)"
PAGE = "Simulo page (Playwright video, headless Chromium)"
PAGE_STILL = "Simulo page (Playwright page screenshot, headless Chromium)"
ZED = "Simulo camera (prior pinhole model, 320x180)"
# The memory rules (RULES.md, the 2 Dec restart): at most 10 worker processes per job.
VITEST_MAX_WORKERS = 8
PLAYWRIGHT_WORKERS = 7  # Playwright's own default on this 15-CPU Mac, which the baseline's e2e ran with
PLAN_SCENE = ("Simulo e2e bimanual-plan: two stock AM-ARM200s (the right one renamed in memory) at the kinematics "
              "parity fixture's bases, 0.58 m apart, upright park homes")
RIG_SCENE = "Simulo example 'Bimanual T-shirt fold': this repo's rig (models/rig/rig.json at 34e52c2) vendored in robot-sim"


# existing-tests: the baseline ledger (docs/robot-sim-baseline.md) and what must not change since it.
BASELINE = "00447662c1b2d98ee7542d2d81cb7e0516638b07"
BASELINE_COUNTS = {"vitest_files": 109, "vitest_passed": 1631, "expected_fail": 6, "worker_passed": 8,
                   "training_passed": 31, "chromium_passed": 19}
PROTECTED = tuple(re.compile(rx) for rx in (
    r"\.(test|spec)\.[cm]?[jt]sx?$", r"\.snap$", r"(^|/)e2e/", r"(^|/)(tests?|__tests__|__snapshots__|fixtures)/",
    r"(^|/)test_[^/]*\.py$", r"_test\.py$", r"^training/rl/artifacts/", r"^public/models/am-arm200/", r"^src/cloth/",
    r"^oss/ogc-cloth/",
))
JS_TEST_FILE = re.compile(r"\.(test|spec)\.[cm]?[jt]sx?$")  # Vitest and Playwright
PY_TEST_FILE = re.compile(r"(^|/)test_[^/]*\.py$|_test\.py$")  # pytest
# The cloth-gpu project at the baseline (docs/robot-sim-baseline.md): counts and its seven pre-existing failures,
# keyed by spec file and the line of the test() call, as Playwright reports them.
BASELINE_CLOTH_GPU = {"passed": 23, "failed": 7, "skipped": 6}
BASELINE_CLOTH_GPU_FAILURES = {
    "cloth-perf.spec.ts:84": "M2 self-contact perf budget (effective <= 15; baseline 61.0)",
    "cloth-perf.spec.ts:129": "M3 animated-body perf budget (wallMsPerSubstep <= 14; baseline 52.0)",
    "cloth-perf.spec.ts:160": "M4 napkin fold-scene perf budget (gpuMsPerStepBase <= 20; baseline 36.5)",
    "cloth-perf.spec.ts:226": "M5 shirt-scene perf budget (gpuMsPerStepCeiling <= 80; baseline 113.8)",
    "cloth-fold.spec.ts:45": "M4 scripted double fold (sim/wall time ratio >= 0.5; baseline 0.347)",
    "cloth-shirt.spec.ts:68": "M5 S2 weld-aided lift-hold (maxGrasped > 0; baseline 0)",
    "cloth-shirt.spec.ts:197": "M5 S3 shirt MOVE demo (task.success true; baseline false)",
}
FROZEN_FILES = (  # the bridge's safety defaults (torque cap 0.6, dead-man 700 ms, mirror slew limits)
    "packages/robot-sim-bridge/bridge/drivers/base.py",
    "packages/robot-sim-bridge/bridge/drivers/feetech.py",
    "packages/robot-sim-bridge/bridge/server.py",
    "packages/robot-sim-bridge/bridge/__main__.py",
    "packages/robot-sim-bridge/src/realrobot/profileDefaults.ts",
)
FROZEN_LINES = {"training/runner/replay.py": "IDENTITY_TOLERANCE_RAD = 1e-6"}
FROZEN_PRINTS = {
    "s4_gate_1": "4.768e-7",
    "s4_gate_2": ("5.45e-4, 5.52e-4, 6.35e-4, 9.81e-4, 5.31e-4, 1.99e-3, 3.15e-4, 1.08e-2, 6.74e-4, 1.22e-3; "
                  "worst seed 7; first-hold-tick mismatches 7/10"),
    "am_arm_golden": ("body count: 9, joints: 8, actuators: 7; max |joint angle| after settle: 0.0709 rad; "
                      "base drift: 0.000004 m"),
}


def vitest_argv(*args: str) -> list[str]:
    """A pnpm Vitest command (`test:run`, `test:worker` or `vitest run ...`) with the worker cap."""
    return ["pnpm", *args, f"--maxWorkers={VITEST_MAX_WORKERS}"]


def playwright_argv(config: str, project: str, *specs: str) -> list[str]:
    """A Playwright run of one project with the worker cap (last, so the records show it plainly)."""
    return ["pnpm", "exec", "playwright", "test", "-c", config, f"--project={project}", *specs,
            f"--workers={PLAYWRIGHT_WORKERS}"]


# ---------------------------------------------------------------------------
# Output parsers
# ---------------------------------------------------------------------------

_COUNT = re.compile(r"(\d+) (passed|failed|skipped|todo|expected fail|errors?|xfailed|xpassed)\b")


def _counts(s: str) -> dict:
    return {k.replace(" ", "_").replace("errors", "error"): int(n) for n, k in _COUNT.findall(s)}


def parse_vitest(text: str) -> dict:
    """Vitest's verbose reporter: per-test lines (✓ / × / ↓) and the Test Files / Tests summary lines."""
    # The summary is the last match: a test's own output can contain a line that starts with "Tests".
    files = ([None] + list(re.finditer(r"Test Files\s+(.*?)\((\d+)\)", text)))[-1]
    tests = ([None] + list(re.finditer(r"\n\s*Tests\s+(.*?)\((\d+)\)", text)))[-1]
    if files is None or tests is None:
        raise ValueError("no Vitest summary in the output")
    cases = [{"status": {"✓": "passed", "×": "failed", "↓": "skipped"}[m[1]], "file": m[2], "name": m[3].strip()}
             for m in re.finditer(r"^\s*([✓×↓]) (\S+\.test\.tsx?) > (.*?)(?:\s+\d+ms)?\s*$", text, re.M)]
    return {"files": {**_counts(files[1]), "total": int(files[2])}, "tests": {**_counts(tests[1]), "total": int(tests[2])},
            "cases": cases}


def parse_pytest(text: str) -> dict:
    """pytest -v: per-test lines and the final summary."""
    cases = [{"status": m[2].lower(), "name": m[1]} for m in re.finditer(r"^(\S+::\S+) (PASSED|FAILED|SKIPPED|ERROR|XFAIL|XPASS)", text, re.M)]
    summary = re.findall(r"=+ (.*?) in [0-9.]+s", text)
    if not summary:
        raise ValueError("no pytest summary in the output")
    return {"tests": _counts(summary[-1]), "cases": cases}


_PW_TEST = re.compile(r"^\s+([✓✘-])\s+\d+ \[([^\]]+)\] › ((\S+?):(\d+):\d+ › .*?)(?: \(([0-9.]+(?:ms|s|m|h))\))?\s*$", re.M)
_PW_FAILURE = re.compile(r"^\s+\d+\) \[[^\]]+\] › (\S+?):(\d+):\d+ › (.*?)\s*$", re.M)


def parse_playwright(text: str) -> dict:
    """The list reporter: one line per test (✓ / ✘ / -; a skipped test has no duration, a long one is in minutes) with
    its project, spec file and line, and the closing counts."""
    tests = [{"status": {"✓": "passed", "✘": "failed", "-": "skipped"}[m[1]], "project": m[2], "file": m[4],
              "line": int(m[5]), "title": m[3].strip(), "duration": m[6]} for m in _PW_TEST.finditer(text)]
    counts = {k: int(n) for n, k in re.findall(r"^\s+(\d+) (passed|failed|skipped|flaky|did not run)", text, re.M)}
    if not counts:
        raise ValueError("no Playwright summary in the output")
    return {"counts": counts, "tests": tests}


def parse_playwright_failures(text: str) -> dict:
    """The list reporter's closing report, one block per failed test, keyed '<spec file name>:<line>': the test's title,
    the block's first line (the error) and the assertion's Expected and Received values when it prints them."""
    heads = list(_PW_FAILURE.finditer(text))
    out = {}
    for i, m in enumerate(heads):
        block = text[m.end():heads[i + 1].start() if i + 1 < len(heads) else len(text)]
        end = re.search(r"^\s+\d+ (passed|failed|skipped|flaky|did not run)\b", block, re.M)
        block = block[:end.start()] if end else block
        first = next((ln.strip() for ln in block.splitlines() if ln.strip()), None)
        exp = re.search(r"^\s*Expected:\s*(.*?)\s*$", block, re.M)
        got = re.search(r"^\s*Received:\s*(.*?)\s*$", block, re.M)
        out[f"{Path(m[1]).name}:{m[2]}"] = {"title": m[3].rstrip(" ─"), "error": first,
                                            "expected": exp[1] if exp else None, "received": got[1] if got else None}
    return out


def parse_frozen_prints(text: str) -> dict:
    """The frozen values robot-sim's tests print: the S4 gates (Vitest) and the AM-ARM200 golden e2e (Playwright)."""
    # The tests print without a newline, so the value ends where the number does.
    g1 = re.search(r"\[S4 gate 1\] measured max \|ort-web − python-ort\| = ([0-9.]+(?:e[+-]?\d+)?)", text)
    g2 = re.search(r"\[S4 gate 2\] per-seed \|Δ final ee error\| = (.*?first-hold-tick mismatches \d+/\d+)", text)
    # The AM-ARM200 golden run's three lines, each matched on its own: Playwright's workers can interleave other output.
    am = [re.search(rx, text) for rx in (r"body count: \d+, joints: \d+, actuators: \d+",
                                         r"max \|joint angle\| after settle: \S+ rad", r"base drift: \S+ m")]
    have_am = "GOLDEN RUN — AM-ARM load:" in text and all(am)
    return {"s4_gate_1": g1[1] if g1 else None, "s4_gate_2": g2[1] if g2 else None,
            "am_arm_golden": "; ".join(m[0] for m in am) if have_am else None}


def classify_changes(name_status: str) -> dict:
    """`git diff --diff-filter=a --name-status` (every change but additions): which paths are tests, fixtures,
    artifacts or protected files. A rename counts by its old path."""
    rows = [line.split("\t") for line in name_status.splitlines() if line.strip()]
    hits = [paths[0] for _, *paths in rows if any(rx.search(q) for q in paths for rx in PROTECTED)]
    return {"changed": len(rows), "protected": hits, "rows": ["\t".join(r) for r in rows]}


def existing_tests_verdict(*, protected, frozen_files_changed, frozen_lines_missing, prints, vitest, worker, training,
                           e2e) -> tuple[str, list[str]]:
    b, why = BASELINE_COUNTS, []
    if protected:
        why.append(f"tests, fixtures or protected files changed since the baseline: {protected}")
    if frozen_files_changed:
        why.append(f"frozen bridge files changed: {frozen_files_changed}")
    if frozen_lines_missing:
        why.append(f"frozen lines missing: {frozen_lines_missing}")
    for k, v in FROZEN_PRINTS.items():
        if prints.get(k) != v:
            why.append(f"{k} printed {prints.get(k)!r}, frozen {v!r}")
    vt, vf = vitest["tests"], vitest["files"]
    if (vitest["exit"] != 0 or vt.get("failed", 0) or vt.get("skipped", 0) or vt.get("todo", 0)
            or vt.get("expected_fail", 0) != b["expected_fail"] or vf.get("passed", 0) != vf["total"]
            or vf["total"] < b["vitest_files"] or vt.get("passed", 0) < b["vitest_passed"]):
        why.append(f"pnpm test:run: exit {vitest['exit']}, files {vf}, tests {vt}")
    for name, r, floor in (("pnpm test:worker", worker, b["worker_passed"]), ("training pytest", training, b["training_passed"])):
        t = r["tests"]
        if r["exit"] != 0 or t.get("failed", 0) or t.get("error", 0) or t.get("skipped", 0) or t.get("passed", 0) < floor:
            why.append(f"{name}: exit {r['exit']}, {t}")
    c = e2e["counts"]
    if (e2e["exit"] != 0 or c.get("failed", 0) or c.get("skipped", 0) or c.get("flaky", 0) or c.get("did not run", 0)
            or c.get("passed", 0) < b["chromium_passed"]):
        why.append(f"chromium e2e: exit {e2e['exit']}, {c}")
    return ("PASS" if not why else "FAIL"), why


def cloth_gpu_verdict(pw: dict) -> tuple[str, list[str]]:
    """The cloth-gpu project against the baseline: every failure one of its seven, no more skipped, none flaky or not
    run, and the same number of tests. A baseline failure that now passes (a perf budget under a lighter load) is not
    a regression."""
    b, c, why = BASELINE_CLOTH_GPU, pw["counts"], []
    failed = [f"{Path(t['file']).name}:{t['line']}" for t in pw["tests"] if t["status"] == "failed"]
    new = [k for k in failed if k not in BASELINE_CLOTH_GPU_FAILURES]
    if new:
        why.append(f"failures that are not the baseline's: {new}")
    if len(failed) != c.get("failed", 0):
        why.append(f"{len(failed)} failed test lines but a count of {c.get('failed', 0)}")
    if c.get("flaky", 0) or c.get("did not run", 0):
        why.append(f"flaky or not run: {c}")
    if c.get("skipped", 0) > b["skipped"]:
        why.append(f"{c['skipped']} skipped, baseline {b['skipped']}")
    if sum(c.values()) != sum(b.values()) or len(pw["tests"]) != sum(c.values()):
        why.append(f"{sum(c.values())} tests counted and {len(pw['tests'])} listed, baseline {sum(b.values())}")
    return ("PASS" if not why else "FAIL"), why


def _f(rx: str, text: str, n: int = 1):
    m = re.search(rx, text)
    return None if m is None else (m[1] if n == 1 else m.groups())


def parse_plan_golden(text: str) -> dict:
    """The numbers e2e/bimanual-plan.spec.ts prints after 'GOLDEN RUN — bimanual plan:'."""
    both = re.search(r"both arms: duration (\S+) s, (\d+) samples, plan min arm-arm (\S+) m; first move (\{.*?\}); "
                     r"lag (\{.*?\}); final (\{.*?\}); (\d+) states", text)
    if both is None:
        raise ValueError("no golden-run line in the e2e output")
    into = re.search(r"into contact: (.*?) at (-?[0-9.]+) mm \(margin ([0-9.]+) mm\)", text)
    through = re.search(r"through: the path at t = (\S+) s collides: (.*?) at (-?[0-9.]+) mm \(margin ([0-9.]+) mm\)", text)
    near = re.search(r"near miss: plan min arm-arm (\S+) m; lag (\S+) rad, final (\S+) rad; clearance at rest (\S+) m", text)
    reach = re.search(r"left reach: lag (\S+) rad, final (\S+) rad", text)
    stale = _f(r"stale near miss: (.*)", text)
    lag, final = json.loads(both[5]), json.loads(both[6])
    return {
        "both_arms": {"duration_s": float(both[1]), "samples": int(both[2]), "plan_min_arm_arm_m": float(both[3]),
                      "first_move": json.loads(both[4]), "max_lag_rad": lag, "final_error_rad": final, "states": int(both[7]),
                      "same_first_state": len(set(json.loads(both[4]).values())) == 1},
        "left_reach": None if reach is None else {"max_lag_rad": float(reach[1]), "final_error_rad": float(reach[2])},
        "into_contact": None if into is None else {"message": into[1].strip(), "distance_mm": float(into[2]), "margin_mm": float(into[3])},
        "through_path": None if through is None else {"t_s": float(through[1]), "pair": through[2].strip(),
                                                       "distance_mm": float(through[3]), "margin_mm": float(through[4])},
        "near_miss": None if near is None else {"plan_min_arm_arm_m": float(near[1]), "max_lag_rad": float(near[2]),
                                                "final_error_rad": float(near[3]), "clearance_at_rest_m": float(near[4])},
        "stale_near_miss_refusal": stale,
        "refusals": re.findall(r"^\s+((?:runPlan|planTrajectory) failed: .*)$", text, re.M),
    }


def parse_rig_example(text: str) -> dict:
    lines = [m.strip() for m in re.findall(r"\[rig example\] (.*)", text)]
    park = _f(r"worst \|q - park\| after 3 s: (\S+) rad", text)
    running = _f(r"worst \|q - park\| running the example controller: (\S+) rad", text)
    return {"lines": lines, "worst_q_minus_park_after_3s_rad": None if park is None else float(park),
            "worst_q_minus_park_running_controller_rad": None if running is None else float(running)}


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------


def _start(slug: str) -> tuple[dt.datetime, str, Path, Path, dict, float]:
    now = dt.datetime.now()
    run = C.run_id(now, slug)
    rs = robot_sim.find_robot_sim(C.REPO_ROOT)
    rec = robot_sim.run_record_fields(C.REPO_ROOT)
    raw = C.raw_root() / "runs" / run
    raw.mkdir(parents=True, exist_ok=True)
    return now, run, rs, raw, rec, time.perf_counter()


def round_trip() -> int:
    now, run, rs, raw, rec, t0 = _start("roundtrip")
    py = C.robot_sim_python(rs)
    subs = {str(rs): "<robot-sim>", str(raw): C.raw_rel(run), str(py): "<robot-sim python>"}
    ran = {
        "vitest": C.run_logged(vitest_argv("vitest", "run", *VITEST_FILES, "--reporter=verbose"), rs, raw / "logs" / "vitest.log"),
        "pytest": C.run_logged([str(py), "-m", "pytest", *PYTEST_FILES, "-v"], rs, raw / "logs" / "pytest.log",
                               env={"PYTHONPATH": str(rs)}),
    }
    rec = C.recheck_clean(rec)
    vt, pt = parse_vitest(ran["vitest"].text), parse_pytest(ran["pytest"].text)
    block = [c for c in vt["cases"] if GATE_A_BLOCK in c["name"]]
    ok = (ran["vitest"].returncode == 0 and ran["pytest"].returncode == 0 and vt["tests"].get("failed", 0) == 0
          and pt["tests"].get("failed", 0) == 0 and vt["tests"].get("skipped", 0) == 0 and len(block) == 5
          and all(c["status"] == "passed" for c in block))
    verdict = "PASS" if ok else "FAIL"
    metrics = {
        "gate_a_round_trip": {
            "wording": "a scripted two-arm motion gives identical joint trajectories after save, reload, export and re-import (spec 5, Gate A bullet 2)",
            "reading": ("robot-sim's projectRobots.mujoco.test.ts block (two stock AM-ARM200s, 300 ticks x 8 steps of a "
                        "scripted 14-DoF control sequence; bit-identical qpos and qvel and the same scene dump after "
                        "save -> reopen and after .robot-sim.zip export -> import), plus the format tests listed in config"),
            "verdict": verdict, "gate_block_cases": block,
        },
        "vitest": {k: vt[k] for k in ("files", "tests")}, "vitest_cases": vt["cases"],
        "pytest": pt["tests"], "pytest_cases": pt["cases"],
    }
    conf = {"vitest_files": list(VITEST_FILES), "pytest_files": list(PYTEST_FILES), "tools": C.tool_versions(rs),
            "commands": {k: v.record(C.raw_rel(run, "logs", v.log.name), subs) for k, v in ran.items()}}
    gate_ok = not rec["dirty"] and rec["robot_sim_matches_lock"]
    line = C.registry_line(
        run=run, now=now, gate="A-round-trip" if gate_ok else None, rec=rec, conf=conf, wall_s=time.perf_counter() - t0,
        metrics=metrics, logs=[C.raw_rel(run, "logs", v.log.name) for v in ran.values()], media=[],
        notes=(f"Gate A bullet 2 (save, reload, export, re-import): robot-sim's multi-robot round-trip tests at the pin, "
               f"{verdict}: vitest {vt['tests'].get('passed', 0)}/{vt['tests']['total']} in {vt['files']['total']} files, "
               f"pytest {pt['tests'].get('passed', 0)} passed; two stock AM-ARM200s, not the rig arms."),
    )
    C.append_registry(line)
    print(f"{verdict}: registry line {run}")
    return 0 if ok else 1


def playwright_config(rs: Path, raw: Path, run: str) -> str:
    return f"""// Generated by bimanual-fold training/studies/gate_a for run {run}: robot-sim's own config on port {PORT}
// (the repo config's port is off limits on this machine). Lives in the gitignored logs/ folder; not part of robot-sim.
import {{ defineConfig }} from '@playwright/test'
import base from '../playwright.config'

export default defineConfig({{
  ...base,
  testDir: {json.dumps(str(rs / 'e2e'))},
  outputDir: {json.dumps(str(raw / 'playwright'))},
  reporter: [['list']],
  use: {{ ...base.use, baseURL: 'http://localhost:{PORT}' }},
  webServer: {{
    command: 'pnpm exec vite --port {PORT} --strictPort',
    cwd: {json.dumps(str(rs))},
    port: {PORT},
    reuseExistingServer: false,
    timeout: 90_000,
    env: {{ VITE_E2E_BYPASS_AUTH: '1' }},
  }},
}})
"""


def _port_free(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


def media_camera(name: str) -> str:
    """The manifest's camera column for a file an e2e spec saved (robot-sim's specs at the pin): the viewport canvas
    (its MediaRecorder recording, captureFrame stills, a screenshot of the canvas element), Playwright's page video or
    page screenshot, or a Simulo camera's own render."""
    if name.endswith(".webm"):
        return SIMULO if "viewport" in name else PAGE
    if "zed" in name:
        return ZED
    return PAGE_STILL if name.endswith("-page.png") else SIMULO


def e2e_notes(spec: str, verdict: str, counts: dict, files: list[str]) -> str:
    """The registry line's notes, naming only the kinds of media the spec saved."""
    kinds = [k for k, ext in (("video", ".webm"), ("stills", ".png")) if any(f.endswith(ext) for f in files)]
    media = "with " + " and ".join(kinds) if kinds else "with no media"
    return (f"{SPECS[spec]} at the robot-sim pin {media} (SIMULO_MEDIA_DIR): {verdict}, "
            f"{counts.get('passed', 0)} passed / {counts.get('failed', 0)} failed.")


# (raw file, curated name, camera, caption builder)
CURATED = {
    "bimanual-plan": [
        ("bimanual-plan-viewport.webm", "simulo-two-arm-plan-viewport.webm", SIMULO,
         lambda g: ("First two-arm motion in Simulo (Gate A e2e): both arms plan and track scripted trajectories at once "
                    f"({g['both_arms']['duration_s']:.2f} s, plan min arm-arm {g['both_arms']['plan_min_arm_arm_m'] * 1000:.1f} mm, "
                    f"max lag {max(g['both_arms']['max_lag_rad'].values()):.3f} rad), then the left reach and the near miss; "
                    "the grasp into the other arm and the path through it are rejected in between, so nothing moves "
                    "(viewport canvas, MediaRecorder VP9, variable frame timing)")),
        ("bimanual-plan.webm", "simulo-two-arm-plan-page.webm", PAGE,
         lambda g: ("The whole Simulo page during the Gate A e2e: both arms tracking, two rejected plans "
                    f"(into contact {g['into_contact']['distance_mm']:.1f} mm, through the path {g['through_path']['distance_mm']:.1f} mm "
                    "against the 10 mm margin), the near miss (1280x720, 25 fps)")),
        ("bimanual-plan-2-both-tracked.png", "simulo-two-arm-plan-both-tracked.png", SIMULO,
         lambda g: "Both arms at the end of the planned two-arm trajectory in Simulo (Gate A e2e still)"),
        ("bimanual-plan-3-rejected-state.png", "simulo-two-arm-plan-rejected.png", SIMULO,
         lambda g: ("The state after two rejected plans (a grasp into the left arm at "
                    f"{g['into_contact']['distance_mm']:.1f} mm, a path through it at {g['through_path']['distance_mm']:.1f} mm): "
                    "nothing moved (Gate A e2e still)")),
    ],
    "bimanual-rig-example": [
        ("bimanual-rig-viewport.png", "simulo-rig-example-viewport.png", SIMULO,
         lambda g: ("The 'Bimanual T-shirt fold' example in Simulo: both rig arms at their placement base poses and park, "
                    "the camera platform placeholder and the work surface (rig example e2e still)")),
        ("bimanual-rig-zed-left-rgb.png", "simulo-rig-example-zed-left-rgb.png", "Simulo camera zed_left (prior pinhole model, 320x180)",
         lambda g: "The rig's ZED Mini left camera rendered by Simulo's camera system with its prior intrinsics (320x180)"),
    ],
}


def e2e(spec: str) -> int:
    if spec not in SPECS:
        raise SystemExit(f"--spec must be one of {sorted(SPECS)}")
    if not _port_free(PORT):
        raise SystemExit(f"port {PORT} is in use; refusing to start the e2e web server")
    now, run, rs, raw, rec, t0 = _start(f"e2e-{spec}")
    media = raw / "media"
    media.mkdir(exist_ok=True)
    cfg = rs / "logs" / f"gate-a-{run}.playwright.config.ts"
    cfg.parent.mkdir(exist_ok=True)
    cfg.write_text(playwright_config(rs, raw, run))
    shutil.copy(cfg, raw / "playwright.config.ts")
    subs = {str(rs): "<robot-sim>", str(raw): C.raw_rel(run)}
    try:
        ran = C.run_logged(playwright_argv(str(cfg.relative_to(rs)), "chromium", SPECS[spec]),
                           rs, raw / "logs" / "e2e.log", env={"VITE_E2E_BYPASS_AUTH": "1", "SIMULO_MEDIA_DIR": str(media)})
    finally:
        cfg.unlink(missing_ok=True)
    rec = C.recheck_clean(rec)  # before this run copies clips or writes records into the repo
    pw = parse_playwright(ran.text)
    golden = parse_plan_golden(ran.text) if spec == "bimanual-plan" else parse_rig_example(ran.text)
    ok = ran.returncode == 0 and pw["counts"].get("failed", 0) == 0 and pw["counts"].get("passed", 0) == len(pw["tests"]) > 0
    verdict = "PASS" if ok else "FAIL"
    if not _port_free(PORT):
        print(f"WARNING: port {PORT} still in use after the run")
    files = sorted(p.name for p in media.iterdir())
    rows, media_paths = [], []
    scene = PLAN_SCENE if spec == "bimanual-plan" else RIG_SCENE
    for name in files:
        rel = C.raw_rel(run, "media", name)
        rows.append([rel, now.date().isoformat(), run, rec["bimanual_fold_commit"], rec["robot_sim_commit"], scene, media_camera(name),
                     f"raw output of {SPECS[spec]} with SIMULO_MEDIA_DIR ({name})"])
        media_paths.append(rel)
    if ok:
        C.CLIPS.mkdir(parents=True, exist_ok=True)
        for src, dst, cam, caption in CURATED[spec]:
            if src in files:
                shutil.copy(media / src, C.CLIPS / dst)
                rows.append([f"media/clips/{dst}", now.date().isoformat(), run, rec["bimanual_fold_commit"],
                             rec["robot_sim_commit"], scene, cam, caption(golden)])
                media_paths.append(f"media/clips/{dst}")
    metrics = {"verdict": verdict, "playwright": pw, "spec_output": golden, "media_files": files}
    if spec == "bimanual-plan":
        metrics["gate_a_e2e"] = {
            "wording": ("an e2e test shows both arms tracking scripted trajectories in Simulo, and the collision check "
                        "rejects a planned arm-arm collision (spec 5, Gate A bullet 3)"),
            "verdict": verdict,
        }
    conf = {"spec": SPECS[spec], "project": "chromium", "workers": PLAYWRIGHT_WORKERS, "port": PORT, "media_env": "SIMULO_MEDIA_DIR",
            "playwright_config": C.raw_rel(run, "playwright.config.ts"), "tools": C.tool_versions(rs),
            "command": ran.record(C.raw_rel(run, "logs", "e2e.log"), subs)}
    gate_ok = not rec["dirty"] and rec["robot_sim_matches_lock"] and spec == "bimanual-plan"
    line = C.registry_line(
        run=run, now=now, gate="A-e2e" if gate_ok else None, rec=rec, conf=conf, wall_s=time.perf_counter() - t0,
        metrics=metrics, logs=[C.raw_rel(run, "logs", "e2e.log"), C.raw_rel(run, "playwright/")], media=media_paths,
        notes=e2e_notes(spec, verdict, pw["counts"], files),
    )
    C.append_registry(line)
    C.append_manifest(rows)
    print(f"{verdict}: registry line {run}, {len(rows)} manifest rows")
    return 0 if ok else 1


def _git(rs: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(rs), *args], capture_output=True, text=True, check=True).stdout


def existing_tests() -> int:
    if not _port_free(PORT):
        raise SystemExit(f"port {PORT} is in use; refusing to start the e2e web server")
    now, run, rs, raw, rec, t0 = _start("existing-tests")
    py = C.robot_sim_python(rs)
    subs = {str(rs): "<robot-sim>", str(raw): C.raw_rel(run), str(py): "<robot-sim python>"}
    logs = raw / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    head = _git(rs, "rev-parse", "HEAD").strip()
    diff = _git(rs, "diff", "--diff-filter=a", "--name-status", BASELINE, head)
    (logs / "changes-since-baseline.txt").write_text(diff)
    changes = classify_changes(diff)
    added = _git(rs, "diff", "--diff-filter=A", "--name-only", BASELINE, head).splitlines()
    added_tests = [q for q in added if JS_TEST_FILE.search(q) or q.endswith(".snap")]
    added_pytests = [q for q in added if PY_TEST_FILE.search(q)]
    frozen_files_changed = [f for f in FROZEN_FILES if _git(rs, "diff", "--name-only", BASELINE, head, "--", f).strip()]
    frozen_lines_missing = [f for f, text in FROZEN_LINES.items()
                            if any(text not in _git(rs, "show", f"{c}:{f}").splitlines() for c in (BASELINE, head))]
    bridge_python_unchanged = not _git(rs, "diff", "--name-only", BASELINE, head, "--", "packages/robot-sim-bridge/bridge").strip()

    ran = {
        "vitest": C.run_logged(vitest_argv("test:run"), rs, logs / "test-run.log"),
        "worker": C.run_logged(vitest_argv("test:worker"), rs, logs / "test-worker.log"),
        "training": C.run_logged([str(py), "-m", "pytest", "training/tests", "-v"], rs, logs / "training-pytest.log",
                                 env={"PYTHONPATH": str(rs)}),
    }
    cfg = rs / "logs" / f"gate-a-{run}.playwright.config.ts"
    cfg.parent.mkdir(exist_ok=True)
    cfg.write_text(playwright_config(rs, raw, run))
    shutil.copy(cfg, raw / "playwright.config.ts")
    try:
        ran["e2e"] = C.run_logged(playwright_argv(str(cfg.relative_to(rs)), "chromium"),
                                  rs, logs / "e2e-chromium.log", env={"VITE_E2E_BYPASS_AUTH": "1"})
    finally:
        cfg.unlink(missing_ok=True)
    rec = C.recheck_clean(rec)
    if not _port_free(PORT):
        print(f"WARNING: port {PORT} still in use after the run")

    vt, wk = parse_vitest(ran["vitest"].text), parse_vitest(ran["worker"].text)
    tp, pw = parse_pytest(ran["training"].text), parse_playwright(ran["e2e"].text)
    prints = parse_frozen_prints(ran["vitest"].text + "\n" + ran["e2e"].text)
    verdict, why = existing_tests_verdict(
        protected=changes["protected"], frozen_files_changed=frozen_files_changed, frozen_lines_missing=frozen_lines_missing,
        prints=prints,
        vitest={"exit": ran["vitest"].returncode, "files": vt["files"], "tests": vt["tests"]},
        worker={"exit": ran["worker"].returncode, "tests": wk["tests"]},
        training={"exit": ran["training"].returncode, "tests": tp["tests"]},
        e2e={"exit": ran["e2e"].returncode, "counts": pw["counts"]},
    )
    metrics = {
        "gate_a_existing_tests": {
            "wording": "every existing robot-sim test and frozen number unchanged (spec 5, Gate A bullet 1)",
            "reading": (f"against the baseline ledger at robot-sim {BASELINE[:7]}: no test, fixture, artifact or protected "
                        "file changed; the bridge's safety files and the T1 tolerance unchanged; pnpm test:run, "
                        "test:worker, the training pytest and the chromium e2e project pass with nothing failed or "
                        "skipped and no count below the baseline; the S4 gates and the AM-ARM200 golden e2e print "
                        "the frozen values"),
            "verdict": verdict, "reasons": why,
        },
        "baseline": {"commit": BASELINE, "counts": BASELINE_COUNTS},
        "changes_since_baseline": {"changed_not_added": changes["changed"], "protected": changes["protected"],
                                   "added_test_files": len(added_tests), "added_pytest_files": len(added_pytests),
                                   "rows": changes["rows"]},
        "frozen_files_changed": frozen_files_changed, "frozen_lines_missing": frozen_lines_missing,
        "bridge_python_unchanged": bridge_python_unchanged,
        "frozen_prints": {"measured": prints, "frozen": FROZEN_PRINTS},
        "vitest": {"files": vt["files"], "tests": vt["tests"]},
        "worker": {"files": wk["files"], "tests": wk["tests"]},
        "training_pytest": tp["tests"],
        "e2e_chromium": pw,
    }
    conf = {"baseline": BASELINE, "project": "chromium", "vitest_max_workers": VITEST_MAX_WORKERS,
            "playwright_workers": PLAYWRIGHT_WORKERS, "port": PORT, "playwright_config": C.raw_rel(run, "playwright.config.ts"),
            "tools": C.tool_versions(rs), "commands": {k: v.record(C.raw_rel(run, "logs", v.log.name), subs) for k, v in ran.items()}}
    gate_ok = not rec["dirty"] and rec["robot_sim_matches_lock"]
    line = C.registry_line(
        run=run, now=now, gate="A-existing-tests" if gate_ok else None, rec=rec, conf=conf, wall_s=time.perf_counter() - t0,
        metrics=metrics, logs=[C.raw_rel(run, "logs", v.log.name) for v in ran.values()]
        + [C.raw_rel(run, "logs", "changes-since-baseline.txt"), C.raw_rel(run, "playwright/")], media=[],
        notes=(f"Gate A bullet 1 at the robot-sim pin against the baseline {BASELINE[:7]}: {verdict}. test:run "
               f"{vt['files']['total']} files, {vt['tests'].get('passed', 0)} passed, {vt['tests'].get('expected_fail', 0)} "
               f"expected-fail, {vt['tests'].get('skipped', 0)} skipped; worker {wk['tests'].get('passed', 0)}; training "
               f"{tp['tests'].get('passed', 0)}; chromium e2e {pw['counts'].get('passed', 0)} passed; "
               f"{changes['changed']} files changed (not added), {len(changes['protected'])} of them tests or protected; "
               "the cloth-gpu project is the cloth-gpu command."),
    )
    C.append_registry(line)
    print(f"{verdict}: registry line {run}" + (f"; {why}" if why else ""))
    return 0 if verdict == "PASS" else 1


def cloth_gpu() -> int:
    if not _port_free(PORT):
        raise SystemExit(f"port {PORT} is in use; refusing to start the e2e web server")
    now, run, rs, raw, rec, t0 = _start("existing-tests-cloth-gpu")
    subs = {str(rs): "<robot-sim>", str(raw): C.raw_rel(run)}
    logs = raw / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    head = _git(rs, "rev-parse", "HEAD").strip()
    e2e_changed = [q for q in _git(rs, "diff", "--diff-filter=a", "--name-only", BASELINE, head, "--", "e2e").splitlines()
                   if q.strip()]
    cfg = rs / "logs" / f"gate-a-{run}.playwright.config.ts"
    cfg.parent.mkdir(exist_ok=True)
    cfg.write_text(playwright_config(rs, raw, run))
    shutil.copy(cfg, raw / "playwright.config.ts")
    try:
        ran = C.run_logged(playwright_argv(str(cfg.relative_to(rs)), "cloth-gpu"), rs, logs / "e2e-cloth-gpu.log",
                           env={"VITE_E2E_BYPASS_AUTH": "1"})
    finally:
        cfg.unlink(missing_ok=True)
    rec = C.recheck_clean(rec)
    if not _port_free(PORT):
        print(f"WARNING: port {PORT} still in use after the run")
    pw = parse_playwright(ran.text)
    failures = {k: {f: v if v is None else C.scrub(v, subs) for f, v in d.items()}
                for k, d in parse_playwright_failures(ran.text).items()}
    verdict, why = cloth_gpu_verdict(pw)
    if e2e_changed:
        verdict, why = "FAIL", [*why, f"e2e files changed since the baseline: {e2e_changed}"]
    failed = [f"{Path(t['file']).name}:{t['line']}" for t in pw["tests"] if t["status"] == "failed"]
    c = pw["counts"]
    metrics = {
        "gate_a_existing_tests_cloth_gpu": {
            "wording": "every existing robot-sim test and frozen number unchanged (spec 5, Gate A bullet 1): the cloth-gpu e2e project",
            "reading": (f"robot-sim's cloth-gpu Playwright project at the pin against the baseline ledger at {BASELINE[:7]} "
                        "(36 tests: 23 passed, 7 failed, 6 skipped): every failure is one of the baseline's seven "
                        "pre-existing failures, no more than 6 skipped, none flaky or not run, no test missing, and no "
                        "e2e file changed since the baseline"),
            "verdict": verdict, "reasons": why,
        },
        "baseline": {"commit": BASELINE, "counts": BASELINE_CLOTH_GPU, "failures": BASELINE_CLOTH_GPU_FAILURES},
        "e2e_files_changed_since_baseline": e2e_changed,
        "counts": c,
        "failed": failed,
        "baseline_failures_now_passing": [k for k in BASELINE_CLOTH_GPU_FAILURES if k not in failed],
        "failure_reports": failures,
        "tests": pw["tests"],
        "exit": ran.returncode,
    }
    conf = {"baseline": BASELINE, "project": "cloth-gpu", "workers": PLAYWRIGHT_WORKERS, "port": PORT,
            "playwright_config": C.raw_rel(run, "playwright.config.ts"), "tools": C.tool_versions(rs),
            "command": ran.record(C.raw_rel(run, "logs", "e2e-cloth-gpu.log"), subs)}
    gate_ok = not rec["dirty"] and rec["robot_sim_matches_lock"]
    line = C.registry_line(
        run=run, now=now, gate="A-existing-tests-cloth-gpu" if gate_ok else None, rec=rec, conf=conf,
        wall_s=time.perf_counter() - t0, metrics=metrics,
        logs=[C.raw_rel(run, "logs", "e2e-cloth-gpu.log"), C.raw_rel(run, "playwright/")], media=[],
        notes=(f"Gate A bullet 1, the cloth-gpu e2e project at the robot-sim pin against the baseline {BASELINE[:7]}: "
               f"{verdict}. {c.get('passed', 0)} passed, {c.get('failed', 0)} failed "
               f"({sum(k in BASELINE_CLOTH_GPU_FAILURES for k in failed)} of them the baseline's pre-existing failures), "
               f"{c.get('skipped', 0)} skipped (baseline 23 / 7 / 6); {PLAYWRIGHT_WORKERS} workers."),
    )
    C.append_registry(line)
    print(f"{verdict}: registry line {run}" + (f"; {why}" if why else ""))
    return 0 if verdict == "PASS" else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=("round-trip", "e2e", "existing-tests", "cloth-gpu"))
    ap.add_argument("--spec", default="bimanual-plan", choices=sorted(SPECS))
    args = ap.parse_args(argv)
    if args.command == "existing-tests":
        return existing_tests()
    if args.command == "cloth-gpu":
        return cloth_gpu()
    return round_trip() if args.command == "round-trip" else e2e(args.spec)


if __name__ == "__main__":
    raise SystemExit(main())
