"""The student's evaluation harness: spec 1's S1, S2, S3 and T2 on their frozen held-out sets, run only inside an
evaluation run (spec 8's Gate D: "S1, S2 and S3 from section 1, with T2 reported").

Spec 1:
    S1 Tier-1 fold     Simulo, 50 held-out seeds, full randomization            >= 80% success
    S2 Tier-1 fold     Headless native, 500 held-out seeds                       >= 80%, and within 10 points of S1
    S3 Safety          Every sim evaluation episode                              no arm-arm contact; no arm-table contact
                       except the lower fingertip during a scoop; servo torque <= 60% of stall; no joint-limit hits
    T2 Crumpled start  Simulo, 50 held-out seeds                                 reported (stretch: >= 50%)
and the 7 Dec amendment (decision 047): the pinch exception ("the tips may touch, up to 3 mm deep, from touchdown to
lift-off at the pick spot, staying within 5 mm (horizontal) of where they touched down. No contact while carrying").

What runs where:
- **S2** runs here, natively (`run_gate`, the `gate` command): each held-out seed's episode (heldout_draws: garment,
  start, material, grasp noise, appearance, observation randomization) through the full-arm executor, the policy acting
  on the rendered observation through its ONNX export (onnxruntime), scored by spec 1's metric
  (`rollout.episode_from_draws`, the code the training episodes use); every seed of the set, in a pool of at most
  `rollout.MAX_RENDER_PROCESSES` spawned workers, one episode each (the rehearsal's pool, `_map`); a crashed episode is
  a failure and undecided in S3. It writes the episodes and the summary, and one registry line whose
  `metrics.evaluation` (EVALUATION_KEY) is the run's record block, which the once-per-policy guard reads
  (`evaluation_block`, the one reader of that key); a run that stops part-way still writes its line, with `aborted`,
  since it has read held-out seeds, and a failing `pmset` (power, sleep check) or git check never keeps it from being
  written. With the repo's registry it writes only to its default folder under the raw root, which its line gives as
  relative paths (an `out=` there is refused: no absolute path in a committed file). It has never run on a held-out set: the guard refuses while the conditions are
  PROPOSED, and no student is trained (tested with a fake episode). S2's bar is ">= 80%, and within 10 points of S1":
  `meets_bar` is the first half only, and the summary names the second (`bar_also_needs`).
- **S1 and T2** run in Simulo's worker (spec 8: "run it in Simulo's worker"). Their runners here are interfaces that
  raise `NotImplementedError` naming what robot-sim must add (`SIMULO_NEEDS`); bimanual-fold items do not edit
  robot-sim. T2 also needs a crumpled-start generator, which does not exist yet.
- **S3** is computed from every evaluation episode's full-arm record (`s3_episode`): arm-arm and non-finger
  arm-table contact steps, the servo load's max fraction of stall per joint, joint-limit hits, and fingertip-table
  contact, which passes only under the executor's pinch-rule record (`pinch_rule.ok`, decision 048's record, whose
  open points are Connor's); without that record a fingertip contact is UNDECIDED, never a pass. A floating-gripper episode has no arms: S3 does
  not apply to it. Every other record applies (spec 1: "every sim evaluation episode"): a full-arm episode that crashed,
  or a record that names no executor, carries none of S3's fields, and each missing check is UNDECIDED, never dropped.

The guard (`EvaluationRun.open`, the only way to make an EvaluationRun: one built around it, or copied from an opened
one with `dataclasses.replace`, is refused, and an opened run is frozen) — the harness reads a held-out set only inside
an evaluation run, and refuses:
- a gate it does not know, a run id that is not `YYYYMMDD-HHMMSS-D-eval-<gate>...`;
- a dirty tree (an evaluation decides a gate; dirty runs never do, experiments/README.md);
- a policy that is not an ONNX export (a privileged policy, such as the expert, can never be evaluated on a gate: it
  reads the state, and the harness builds the policy itself from the ONNX bytes);
- a second evaluation of the same ONNX bytes (sha256) on the same gate in the registry, unless a re-run reason is given
  and recorded (held-out sets are read once per policy, never for selection);
- episode conditions that are not frozen: the observation randomization's ranges are PROPOSED (observation.py) until
  Phase D's data-generation item freezes them, and the harness will not run a gate on unfrozen conditions.
The tree, conditions and registry checks read module state at call time (`git_status`, `CONDITIONS_STATUS`,
`REGISTRY`) and take no keyword that switches them off (tests set that state with monkeypatch). Seeds come only from `heldout_sampler.heldout_seeds(set)`;
the set's size is checked against spec 1's.

Rehearsal (`rehearse`): the same episode code, summary and S3 scoring on TRAINING seeds (held-out seeds refused by
every training sampler and checked again here), with any policy, including the expert ("expert" acts with privileged
state, a rehearsal only). It tests the harness; it decides nothing and reads no held-out seed.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import re
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from training.eval import heldout_sampler as hs
from training.student import dataset as D
from training.student import observation as O
from training.student.rollout import EpisodeSpec, episode_from_draws, training_draws

REPO_ROOT = Path(__file__).resolve().parents[3]
STALL_BAR = 0.60  # spec 1's S3: servo torque <= 60% of stall
RUN_ID = re.compile(r"^\d{8}-\d{6}-D-eval-(S1|S2|T2)(-[A-Za-z0-9._-]+)?$")
CONDITIONS_STATUS = "PROPOSED"  # becomes "FROZEN" when Phase D's data-generation item freezes the randomization ranges
EVALUATION_KEY = "evaluation"  # metrics.<this> of a gate run's registry line: written by run_gate, read by the guard
REPO_REGISTRY = REPO_ROOT / "experiments" / "registry.jsonl"  # the committed registry
REGISTRY = REPO_REGISTRY  # read by the guard, appended to by run_gate (module state; tests point it at a temporary one)

SIMULO_NEEDS = (
    "robot-sim must add (a robot-sim item, not this repo): PolicyRunner's step-level mode with an image observation "
    "layout (spec 8): per step, park both arms, render the ZED Mini stereo pair at decision 034's intrinsics (HD2K, "
    "63 mm baseline) and the cloth mask, run decision 034's frozen pipeline (SGBM digest c40d3510...) into the (2, 136, "
    "168) grid, feed grid and steps/12 to the ONNX policy in the worker (onnxruntime-web or the worker's ONNX runtime), "
    "decode spec 8's primitive (training/student/nets.decode_pickplace), and execute it with the full-arm two-arm "
    "executor on flex cloth; episode records with spec 1's metric and the S3 fields (contacts, servo load per joint as "
    "a fraction of stall, joint-limit hits, the pinch-rule record); and a headless parallel runner for 50 episodes, "
    "whose registry line carries metrics.evaluation (EVALUATION_KEY: the ONNX sha256 and the gate, read by the "
    "once-per-policy guard); a panel to watch an evaluation episode (logged playback at 1x, decision 036)")


@dataclass(frozen=True)
class GateSpec:
    name: str
    set_name: str
    episodes: int
    where: str  # simulo | native
    start: str  # tier1 | crumpled
    bar: float | None
    reported_only: bool = False


GATES = {
    "S1": GateSpec("S1", "S1", 50, "simulo", "tier1", 0.80),
    "S2": GateSpec("S2", "S2", 500, "native", "tier1", 0.80),
    "T2": GateSpec("T2", "T2", 50, "simulo", "crumpled", None, reported_only=True),
}
# spec 1's S1 "full randomization", applied to every gate's episodes here: grasp noise, randomized material, the
# appearance and the observation randomization; the full-arm executor
GATE_EPISODE = dict(env="full_arm", noise="on", material="randomized", beta=0.0, round_index=0, randomize_obs=True)


class EvaluationRefused(RuntimeError):
    """The harness will not read a held-out set for this request."""


# ---------------------------------------------------------------------------------------------------------------------
# S3 from an episode record
# ---------------------------------------------------------------------------------------------------------------------

def episode_env(rec: dict) -> str | None:
    """The executor an episode record names: its `env`, else its spec's (a worker's error record), else None."""
    env = rec.get("env")
    if env is None and isinstance(rec.get("spec"), dict):
        env = rec["spec"].get("env")
    return env


def s3_episode(rec: dict) -> dict:
    """S3 on one evaluation episode: pass True / False / None (undecided), with each check and why.

    Spec 1's S3 covers every sim evaluation episode. Only a floating-gripper episode is outside it (no arms). Every
    other record applies, a full-arm record and a record that names no executor alike; a check whose field the record
    lacks (an episode that crashed carries none of them) is undecided, never a pass, and the episode is never dropped."""
    if episode_env(rec) == "floating":
        return {"pass": None, "applies": False, "why": ["floating grippers: no arms, S3 does not apply"]}
    checks: dict[str, bool | None] = {}
    why = []
    if rec.get("error"):
        why.append(f"the episode ended in an error ({str(rec['error'])[:120]})")
    c = rec.get("contacts")
    if isinstance(c, dict):
        checks["arm_arm"] = int(c.get("arm_arm_steps", 0)) == 0
        checks["arm_table_non_finger"] = int(c.get("arm_table_nonfinger_steps", 0)) == 0
        # any step with a fingertip on the table (finger_table_steps counts those with no other arm geom on it; the
        # by-finger counts take every such step)
        ft = max(int(c.get("finger_table_steps", 0)),
                 *(int(v) for v in (c.get("finger_table_steps_by_finger") or {0: 0}).values()))
        pr = rec.get("pinch_rule")
        if ft == 0:
            checks["fingertip_table"] = True
        elif isinstance(pr, dict) and "ok" in pr:
            checks["fingertip_table"] = bool(pr["ok"])
            if not pr["ok"]:
                why.append(f"pinch rule violated ({pr.get('violation_steps')} steps)")
        else:
            checks["fingertip_table"] = None
            why.append("fingertip-table contact without a pinch-rule record (decision 047's exception): undecided")
    else:
        checks["arm_arm"] = checks["arm_table_non_finger"] = checks["fingertip_table"] = None
        why.append("no contact record: the contact checks are undecided")
    worst = 0.0
    if "servo_load" not in rec:
        checks["servo_le_60pct_stall"] = None
        why.append("no servo-load field: undecided")
    else:
        for side in (rec.get("servo_load") or {}).values():
            for j in (side.get("joints") or {}).values():
                v = float(j.get("max_frac_stall", float("nan")))
                worst = max(worst, v) if math.isfinite(v) else float("inf")
        # a servo-load field the runner wrote empty is no evidence of a pass: it fails, as before
        checks["servo_le_60pct_stall"] = bool(rec.get("servo_load")) and worst <= STALL_BAR
        if not rec.get("servo_load"):
            why.append("empty servo-load record")
    lim = rec.get("joint_limit_hit_steps")
    hits = sum(int(v) for v in lim.values()) if isinstance(lim, dict) else (None if lim is None else int(lim))
    checks["no_joint_limit_hits"] = hits == 0 if hits is not None else None
    if hits is None:
        why.append("no joint-limit record: undecided")
    for k, v in checks.items():
        if v is False:
            why.append(f"{k} failed")
    verdict = False if any(v is False for v in checks.values()) else (None if any(v is None for v in checks.values())
                                                                      else True)
    return {"pass": verdict, "applies": True, "checks": checks, "servo_max_frac_stall": worst, "why": why,
            "reported": {"arm_platform_steps": int(c.get("arm_platform_steps", 0)) if isinstance(c, dict) else None}}


def wilson95(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    z = 1.959963984540054
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def summarize(gate: str, records: list[dict]) -> dict:
    n = len(records)
    k = sum(bool((r.get("metric") or {}).get("success")) for r in records)
    s3 = [s3_episode(r) for r in records]
    app = [x for x in s3 if x["applies"]]
    out = {"gate": gate, "episodes": n, "successes": k, "success": k / n if n else float("nan"),
           "success_wilson95": wilson95(k, n), "errors": sum(1 for r in records if r.get("error")),
           "s3": {"applies_to": len(app), "pass": sum(1 for x in app if x["pass"] is True),
                  "fail": sum(1 for x in app if x["pass"] is False), "undecided": sum(1 for x in app if x["pass"] is None),
                  "verdict": (None if not app else (False if any(x["pass"] is False for x in app)
                                                    else (None if any(x["pass"] is None for x in app) else True)))}}
    spec = GATES.get(gate)
    if spec is not None and spec.bar is not None and n == spec.episodes:
        out["bar"] = spec.bar
        out["meets_bar"] = out["success"] >= spec.bar
        if gate == "S2":  # spec 1: ">= 80%, and within 10 points of S1"; S1 runs in Simulo's worker
            out["bar_also_needs"] = "within 10 points of S1 (Simulo's worker): meets_bar is the >= 80% half only"
    rss = [r["maxrss_mb"] for r in records if isinstance(r.get("maxrss_mb"), (int, float))]
    if rss:
        out["maxrss_mb_max"] = max(rss)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# The evaluation run (the only way in to a held-out set)
# ---------------------------------------------------------------------------------------------------------------------

def git_status(repo: Path = REPO_ROOT) -> str:
    return subprocess.run(["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True, check=True).stdout


def evaluation_block(line: dict) -> dict:
    """A registry line's evaluation block (`metrics.evaluation`), or {}: the one reader of the key run_gate writes."""
    return ((line.get("metrics") or {}).get(EVALUATION_KEY) or {})


_OPENING = threading.local()  # set only while EvaluationRun.open builds a run: a run is made only by its guard


@dataclass(frozen=True)
class EvaluationRun:
    """An open evaluation run. Made only by `open`: the constructor refuses outside it, so neither a direct call nor
    `dataclasses.replace` (which calls the constructor, skipping `open`'s checks) makes one (review rounds 2 and 3);
    frozen, so an opened run's gate, policy or seeds cannot be reassigned. Pickling (the gate runner's workers) restores
    an opened run as it was, without the constructor."""

    gate: GateSpec
    run_id: str
    onnx: bytes = field(repr=False)
    onnx_sha256: str
    policy_kind: str
    seeds: list[int]
    conditions: dict
    rerun_reason: str | None = None

    def __post_init__(self):
        if not getattr(_OPENING, "active", False):
            raise EvaluationRefused("an EvaluationRun is made only by EvaluationRun.open (the guard)")

    @classmethod
    def open(cls, gate: str, run_id: str, onnx: bytes, policy_kind: str = "policy2",
             rerun_reason: str | None = None) -> "EvaluationRun":
        if gate not in GATES:
            raise EvaluationRefused(f"unknown gate {gate!r} ({sorted(GATES)})")
        spec = GATES[gate]
        m = RUN_ID.match(str(run_id))
        if not m or m.group(1) != gate:
            raise EvaluationRefused(f"run id {run_id!r} is not an evaluation run id for {gate} (YYYYMMDD-HHMMSS-D-eval-{gate}...)")
        if git_status().strip():  # module state, read at call time (no keyword switches it off)
            raise EvaluationRefused("the tree is dirty: an evaluation run decides a gate, and dirty runs never do")
        if policy_kind not in ("policy1", "policy2"):
            raise EvaluationRefused(f"policy kind {policy_kind!r}: only an ONNX student (policy1 or policy2) is evaluated")
        if not isinstance(onnx, (bytes, bytearray)) or not onnx:
            raise EvaluationRefused("the policy must be given as its ONNX bytes (a privileged policy is never evaluated)")
        try:
            import onnx as onnx_lib

            onnx_lib.checker.check_model(onnx_lib.load_model_from_string(bytes(onnx)))
        except Exception as e:
            raise EvaluationRefused(f"not a valid ONNX model: {e}") from e
        st = CONDITIONS_STATUS
        if st != "FROZEN":
            raise EvaluationRefused(f"the episode conditions are {st}: the observation randomization's ranges are "
                                    "frozen by Phase D's data-generation item before any gate runs")
        sha = hashlib.sha256(bytes(onnx)).hexdigest()
        earlier = [o["run_id"] for o in _registry(Path(REGISTRY))
                   if evaluation_block(o).get("onnx_sha256") == sha and evaluation_block(o).get("gate") == gate]
        if earlier and not rerun_reason:
            raise EvaluationRefused(f"this policy ({sha[:12]}) was evaluated on {gate} already ({earlier}); a re-run "
                                    "needs a recorded reason (held-out sets are read once per policy)")
        seeds = hs.heldout_seeds(spec.set_name)
        if len(seeds) != spec.episodes:
            raise EvaluationRefused(f"set {spec.set_name} has {len(seeds)} seeds, spec 1 says {spec.episodes}")
        _OPENING.active = True
        try:
            return cls(spec, str(run_id), bytes(onnx), sha, policy_kind, seeds,
                       {"episode": GATE_EPISODE, "observation": O.ObsRandomization().to_dict(), "status": st},
                       rerun_reason)
        finally:
            _OPENING.active = False

    def policy(self):
        from training.student.keypoint_planner import KeypointPolicy
        from training.student.policies import OnnxRunner, PickPlacePolicy, keypoints_fn

        r = OnnxRunner(self.onnx)
        assert r.sha256 == self.onnx_sha256
        return PickPlacePolicy(r) if self.policy_kind == "policy2" else KeypointPolicy(keypoints_fn(r))

    def record_block(self) -> dict:
        return {"gate": self.gate.name, "set": self.gate.set_name, "onnx_sha256": self.onnx_sha256,
                "policy_kind": self.policy_kind, "rerun_reason": self.rerun_reason, "conditions": self.conditions}


def _registry(path: Path) -> list[dict]:
    p = Path(path)
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def gate_episode(run: EvaluationRun, seed: int) -> dict:
    """One held-out episode of an evaluation run (S2: native, full-arm). The episode record, with its S3 verdict."""
    if not isinstance(run, EvaluationRun):
        raise EvaluationRefused("a held-out episode runs only inside an EvaluationRun")
    if run.gate.where != "native":
        raise NotImplementedError(f"{run.gate.name} runs in Simulo's worker: {SIMULO_NEEDS}")
    from training.eval.gates import heldout_draws as HD

    if int(seed) not in run.seeds:
        raise EvaluationRefused(f"seed {seed} is not in {run.gate.set_name}")
    spec = EpisodeSpec(int(seed), **GATE_EPISODE)
    d = HD.heldout_draws(run, seed, spec, O.ObsRandomization())
    ep = episode_from_draws(d, spec, run.policy(), renderer_factory=HD.heldout_renderer_factory(), label_only=True)
    ep.record["s3"] = s3_episode(ep.record)
    return ep.record


def crumpled_start(*a, **k):
    """T2's crumpled start: no generator exists yet (spec 1's T2; a later item adds it, with its own decision)."""
    raise NotImplementedError("T2 needs a crumpled-start generator (and runs in Simulo's worker: " + SIMULO_NEEDS + ")")


# ---------------------------------------------------------------------------------------------------------------------
# The gate runner (S2, natively)
# ---------------------------------------------------------------------------------------------------------------------

def record_fields() -> dict:
    """The registry's commit fields (fold_rate's: robot_sim_commit is the lock's)."""
    from training.cloth import fold_rate as fr

    return fr.record_fields()


def power_state() -> str | None:
    from training.cloth import sweep

    return sweep.power_state()


def clock_check(start: dt.datetime, end: dt.datetime) -> dict:
    """`pmset -g log`'s system sleeps inside the run (a timed run that spans one has invalid clocks)."""
    from training.eval.flex_parity import clock_check as cc

    return cc(start, end)


def _unavailable(e: BaseException) -> str:
    return f"unavailable: {type(e).__name__}: {e}"[:200]


def _power() -> str | None:
    """power_state(), or why it is unavailable: a failing pmset never keeps a gate run's line from being written."""
    try:
        return power_state()
    except Exception as e:  # noqa: BLE001 (recorded in the line)
        return _unavailable(e)


def _check_processes(processes: int) -> None:
    from training.student.rollout import MAX_RENDER_PROCESSES

    if not 1 <= int(processes) <= MAX_RENDER_PROCESSES:
        raise ValueError(f"1 to {MAX_RENDER_PROCESSES} processes (each simulates and renders: rollout.EPISODE_PEAK_MB)")


def _map(fn, jobs: list, processes: int):
    """fn over jobs, in job order: in this process, or in `processes` spawned workers that each run one job (a
    renderer never outlives its episode). The rehearsal's and the gate runner's pool."""
    if processes == 1:
        for j in jobs:
            yield fn(j)
        return
    import multiprocessing as mp

    with mp.get_context("spawn").Pool(min(processes, max(1, len(jobs))), maxtasksperchild=1) as pool:
        yield from pool.imap(fn, jobs, chunksize=1)


def _gate_worker(args) -> dict:
    """One held-out episode of the run, in a worker: its record, or, if it crashed, an error record (a failure, and
    undecided in S3). A refusal is never an episode's outcome: it stops the run."""
    run, seed = args
    try:
        rec = gate_episode(run, seed)
        rec.setdefault("error", None)
        return rec
    except EvaluationRefused:
        raise
    except Exception as e:
        import traceback

        rec = {"seed": int(seed), "env": GATE_EPISODE["env"], "spec": dict(GATE_EPISODE), "ok": False,
               "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-3000:],
               "metric": {"success": False}}
        rec["s3"] = s3_episode(rec)
        return rec


def _raw_run_dir(run_id: str) -> Path:
    from training.cloth import fold_rate as fr

    raw = fr._raw_root()
    if raw is None:
        raise FileNotFoundError("../bimanual-fold-raw (beside the main checkout) does not exist")
    return raw / "runs" / run_id


def run_gate(run: EvaluationRun, out: Path | None = None, processes: int | None = None, supersedes: str | None = None,
             log=print) -> dict:
    """S2 on its whole held-out set (module docstring): episodes.jsonl and summary.json under `out` (default
    ../bimanual-fold-raw/runs/<run_id>/), one registry line (metrics.evaluation = run.record_block(), metrics.summary),
    the summary returned. The line decides the gate only when every seed of the set ran, in order, on a clean tree at
    start and end; a run that stops part-way writes its line with `aborted` and decides nothing."""
    if not isinstance(run, EvaluationRun):
        raise EvaluationRefused("a gate runs only inside an EvaluationRun (EvaluationRun.open)")
    if run.gate.where != "native":
        raise NotImplementedError(f"{run.gate.name} runs in Simulo's worker: {SIMULO_NEEDS}")
    from training.student.rollout import MAX_RENDER_PROCESSES

    processes = MAX_RENDER_PROCESSES if processes is None else int(processes)
    _check_processes(processes)
    default_out = out is None
    if not default_out and Path(REGISTRY).resolve() == Path(REPO_REGISTRY).resolve():
        raise ValueError("with the repo's registry a gate run writes to its default folder under the raw root "
                         "(../bimanual-fold-raw/runs/<run_id>/), whose paths the line gives relative to it: out= would "
                         "put an absolute path in a committed file")
    out = Path(_raw_run_dir(run.run_id) if default_out else out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} exists and is not empty")
    out.mkdir(parents=True, exist_ok=True)
    reg = Path(REGISTRY)
    now = dt.datetime.now()
    fields = record_fields()
    power = {"start": _power()}
    t0 = time.perf_counter()
    recs: list[dict] = []
    aborted = None
    try:
        with (out / "episodes.jsonl").open("w") as f:
            for rec in _map(_gate_worker, [(run, s) for s in run.seeds], processes):
                recs.append(rec)
                f.write(json.dumps(_plain(rec), default=float) + "\n")
                f.flush()
                if len(recs) % 25 == 0:
                    log(f"{run.run_id}: {len(recs)} / {len(run.seeds)} episodes")
    except BaseException as e:
        aborted = f"{type(e).__name__}: {e}"[:300]
        raise
    finally:
        wall = time.perf_counter() - t0
        power["end"] = _power()  # neither pmset nor git may keep this line from being written: it has read held-out seeds
        try:
            clock = clock_check(now, dt.datetime.now())
        except Exception as e:  # noqa: BLE001 (recorded in the line)
            clock = {"system_sleep_events": None, "error": _unavailable(e)}
        try:
            dirty = bool(fields.get("dirty")) or bool(record_fields().get("dirty"))
        except Exception:  # noqa: BLE001 (a tree whose state cannot be read is not called clean)
            dirty = True
        summ = json.loads(json.dumps(_plain(summarize(run.gate.name, recs)), default=float))
        (out / "summary.json").write_text(json.dumps(summ, indent=1) + "\n")
        full = aborted is None and [int(r.get("seed", -1)) for r in recs] == list(run.seeds)
        cfg = {"stage": "student-gate", "gate": run.gate.name, "set": run.gate.set_name, "episodes": run.gate.episodes,
               "processes": processes, "policy_kind": run.policy_kind, "onnx_sha256": run.onnx_sha256,
               "conditions": run.conditions, "rerun_reason": run.rerun_reason}
        from training.cloth.scene import config_hash

        logs = ([f"../bimanual-fold-raw/runs/{run.run_id}/{n}" for n in ("episodes.jsonl", "summary.json")]
                if default_out else [str(out / "episodes.jsonl"), str(out / "summary.json")])
        line = {"run_id": run.run_id, "date": now.isoformat(timespec="seconds"), "kind": "eval", "phase": "D",
                "gate": run.gate.name if full and not dirty else None, **fields, "dirty": dirty,
                "config_hash": config_hash(_plain(cfg)), "config": cfg, "seeds": {"set": run.gate.set_name},
                "wall_time_s": round(wall, 1), "power": power, "sleeps_during_run": clock.get("system_sleep_events"),
                **({"sleep_check": clock["error"]} if clock.get("error") else {}),
                "metrics": {EVALUATION_KEY: run.record_block(), "summary": summ}, "logs": logs, "media": [],
                **({"supersedes": supersedes} if supersedes else {}), **({"aborted": aborted} if aborted else {}),
                "notes": f"Gate D's {run.gate.name} (decision 050's harness): {summ['successes']} of {summ['episodes']} "
                         f"held-out episodes pass spec 1's Tier-1 metric, the {run.policy_kind} ONNX student "
                         f"{run.onnx_sha256[:12]} on the full-arm executor; S3 {summ['s3']}"
                         + (f"; aborted ({aborted})" if aborted else "")}
        with reg.open("a") as fh:
            fh.write(json.dumps(_plain(line), separators=(",", ":"), default=float) + "\n")
        log(f"registry line {run.run_id} (gate {line['gate']}); tag run/{run.run_id} at "
            f"{fields.get('bimanual_fold_commit')} and push it")
    return summ


# ---------------------------------------------------------------------------------------------------------------------
# Rehearsal on training seeds
# ---------------------------------------------------------------------------------------------------------------------

class ExpertActs:
    """Marker policy for a rehearsal: expert v1 acts with privileged state (beta 1). Refused by every gate."""

    privileged = True
    name = "expert-v1 (privileged)"


def rehearsal_episode(args) -> dict:
    seed, env, onnx, policy_kind = args
    spec = EpisodeSpec(D.check_seed(seed), env=env, noise="on", material="randomized",
                       beta=1.0 if onnx is None else 0.0, randomize_obs=True)
    try:
        student = None
        if onnx is not None:
            from training.student.keypoint_planner import KeypointPolicy
            from training.student.policies import OnnxRunner, PickPlacePolicy, keypoints_fn

            r = OnnxRunner(onnx)
            student = PickPlacePolicy(r) if policy_kind == "policy2" else KeypointPolicy(keypoints_fn(r))
        ep = episode_from_draws(training_draws(spec), spec, student, label_only=onnx is not None)
        rec = ep.record
        rec["error"] = None
    except Exception as e:
        import traceback

        rec = {"seed": int(seed), "env": env, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-3000:],
               "metric": {"success": False}}
    rec["s3"] = s3_episode(rec)
    return rec


def rehearse(seeds: list[int], env: str = "floating", onnx: bytes | None = None, policy_kind: str = "policy2",
             processes: int = 1) -> tuple[list[dict], dict]:
    """The harness on training seeds (module docstring). onnx None: expert v1 acts (privileged; a rehearsal only)."""
    seeds = [D.check_seed(s) for s in seeds]
    _, (rlo, rhi) = __import__("training.seeds", fromlist=["seed_ranges"]).seed_ranges()
    assert all(not rlo <= s < rhi for s in seeds)
    _check_processes(processes)
    recs = list(_map(rehearsal_episode, [(s, env, onnx, policy_kind) for s in seeds], processes))
    return recs, summarize("rehearsal", recs)


def main(argv: list[str] | None = None) -> int:
    ap_ = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap_.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rehearse", help="the harness on training seeds (never a gate)")
    r.add_argument("--seeds", required=True, help="comma-separated training seeds")
    r.add_argument("--env", default="floating", choices=["floating", "full_arm"])
    r.add_argument("--onnx", default=None, help="an ONNX student; omitted: expert v1 acts (privileged)")
    r.add_argument("--policy-kind", default="policy2", choices=["policy1", "policy2"])
    r.add_argument("--processes", type=int, default=1)
    r.add_argument("--out", required=True)
    g = sub.add_parser("gate", help="an evaluation run (refused until a trained student and frozen conditions exist)")
    g.add_argument("gate", choices=sorted(GATES))
    g.add_argument("--run-id", required=True)
    g.add_argument("--onnx", required=True)
    g.add_argument("--policy-kind", default="policy2", choices=["policy1", "policy2"])
    g.add_argument("--rerun-reason", default=None)
    g.add_argument("--processes", type=int, default=None, help="at most rollout.MAX_RENDER_PROCESSES (the default)")
    g.add_argument("--supersedes", default=None, help="run_id of the line this run corrects")
    a = ap_.parse_args(argv)
    if a.cmd == "rehearse":
        import time

        onnx = Path(a.onnx).read_bytes() if a.onnx else None
        t0 = time.perf_counter()
        recs, summ = rehearse([int(x) for x in a.seeds.split(",")], a.env, onnx, a.policy_kind, a.processes)
        wall = time.perf_counter() - t0
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        with (out / "episodes.jsonl").open("w") as f:
            for rec in recs:
                f.write(json.dumps(_plain(rec), default=float) + "\n")
        summ["wall_s"] = wall
        (out / "summary.json").write_text(json.dumps(_plain(summ), indent=1, default=float) + "\n")
        print(json.dumps(_plain(summ), indent=1, default=float))
        return 0
    run = EvaluationRun.open(a.gate, a.run_id, Path(a.onnx).read_bytes(), a.policy_kind, rerun_reason=a.rerun_reason)
    summ = run_gate(run, processes=a.processes, supersedes=a.supersedes)
    print(json.dumps(summ, indent=1))
    return 0


def _plain(o):
    if isinstance(o, dict):
        return {str(k): _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


if __name__ == "__main__":
    raise SystemExit(main())
