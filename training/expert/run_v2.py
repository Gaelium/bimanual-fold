"""Expert v2 with full arms on the training cloth: development runs and the pre-registered gate (decision 051).

    python -m training.expert.run_v2 dev --seeds 1000:1010 --randomization on --slug expert2-dev --logical-run L
    python -m training.expert.run_v2 gate --condition on --chunk 0      # one chunk of the frozen protocol
    python -m training.expert.run_v2 score --condition on RUN [RUN ...] # the protocol's reading over its chunks

Every episode: the seed's garment, size and proportions, tuck, wrinkles and Tier-1 start (decision 027, decision 020's
zone), expert v2 (training/expert/planner_v2.py) through the full-arm executor (decision 045, Connor's pinch rule with
decision 051's lift-off reading, the upper post's margin at decision 006's 5 mm) on the training cloth
`sweep.TRAINING_CLOTH`. `--randomization on` adds spec 8's randomization that applies to a privileged expert (decision
051's reading): material and cloth-on-table friction (`gate_b.sample_material`, decision 026's ranges), grasp miss and
slip (`sf.sample_noise`, grasp.py's PRIOR ranges, as the floating runs draw them), and servo tracking error
(training/executor/servo.py, decision 035's PRIOR ranges). Size, proportions, start pose and wrinkles are the seed's in
both conditions. Off: nominal material and servos, no miss or slip.

Every run and chunk counts decision 043's stretch rule (`training.student.stretch_rule`: the flag, the unstable
episodes, the 1% stop on the run so far and cumulatively, read from the registry) and refuses to start while a stop is
recorded. A stop ends the run with exit code 3 and the registry line says so.

Seeds: `dev` takes only 1000-1049 (decision 051's development seeds); `gate` takes only the protocol's seeds
(experiments/expert_v2_gate_protocol.json), from a clean tree whose code is the protocol's frozen commit (only
registry, records and media may differ). Both refuse Gate B's 20000-21999 and v1's confirmation seeds 7000-7199
(training.executor.run.check_seeds). At most 10 worker processes; every array is sized by the mesh or the step limit.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import multiprocessing as mp
import os
import subprocess
import time
import traceback
from pathlib import Path

from training.cloth import fold_rate as fr
from training.cloth import scripted_fold as sf
from training.cloth import sweep
from training.cloth.grasp import MISS_RATE_RANGE, SLIP_RATE_RANGE, GraspNoise
from training.cloth.scene import with_overrides
from training.eval import fold_metric
from training.executor import motion as MO
from training.executor import run as XR
from training.executor import servo as SV
from training.executor.episode import run_full_arm_episode
from training.expert import run as xr
from training.expert import visibility as VIS
from training.expert.planner import PlannerConfig
from training.expert.planner_v2 import V2Config, make_factory, v2_planner_config
from training.expert.primitive import MAX_STEPS

REPO_ROOT = Path(__file__).resolve().parents[2]
CLOTH = sweep.TRAINING_CLOTH
DEV_SEEDS = (1000, 1050)  # decision 051: development on these only
PROTOCOL = REPO_ROOT / "experiments" / "expert_v2_gate_protocol.json"
GATE_BAR = 0.90  # spec 8: "It must reach >= 90% Tier-1 success in full-arm sim before any student training"
# what a gate chunk's tree may add to the frozen code: records, media, and the protocol file (committed after its commit)
FROZEN_MAY_DIFFER = ("experiments/registry.jsonl", "experiments/expert_v2_gate_protocol.json", "docs/", "media/")
RULE_KIND = "expert"


def check_seeds(seeds: list[int], dev: bool) -> list[int]:
    seeds = XR.check_seeds(seeds)
    if dev:
        bad = [s for s in seeds if not DEV_SEEDS[0] <= s < DEV_SEEDS[1]]
        if bad:
            raise ValueError(f"development runs take seeds {DEV_SEEDS[0]}-{DEV_SEEDS[1] - 1} only (decision 051): {bad[:5]}")
    return seeds


def episode(seed: int, randomization: str, pdict: dict | None = None, vdict: dict | None = None,
            recorder: sf.EpisodeRecorder | None = None, kin: MO.Kinematics | None = None, cad_visuals: bool = False
            ) -> dict:
    """One expert v2 episode (module docstring)."""
    from training.cloth import gate_b

    XR.check_seeds([seed])
    if randomization not in ("on", "off"):
        raise ValueError(f"randomization must be on or off, got {randomization!r}")
    cfg, script = sweep.candidate(CLOTH)
    mat, servo, gn = None, None, GraspNoise()
    rng = sf.episode_rng(seed)
    if randomization == "on":
        mat = gate_b.sample_material(seed)
        cfg = with_overrides(cfg, **{gate_b.MATERIAL_KEYS[k]: v for k, v in mat.items()})
        gn = sf.sample_noise(rng, MISS_RATE_RANGE, SLIP_RATE_RANGE)
        servo = SV.draw(seed)
    mesh = sf.seeded_garment(seed, mesh_config=sweep.candidate_mesh(CLOTH))
    pcfg = PlannerConfig(**pdict) if pdict else v2_planner_config()
    vcfg = V2Config(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in vdict.items()}) if vdict else V2Config()
    r = run_full_arm_episode(mesh, cfg, pcfg, script, gn, rng, recorder=recorder, kin=kin, cad_visuals=cad_visuals,
                             planner_factory=make_factory(pcfg, vcfg), servo=servo)
    r.update({"seed": int(seed), "tuck": mesh.meta.get("tuck"), "tier1": mesh.meta["tier1"],
              "size_scale": mesh.meta.get("size_scale"), "n_vertices": mesh.n_vertices, "material": mat,
              "randomization": randomization})
    return r


_KIN: dict = {}


def _kin(post_margin_m: float | None) -> MO.Kinematics:
    """The worker's kinematics for an upper-post margin (None: the executor's own, decision 006's 5 mm), built once."""
    key = MO.POST_MARGIN_M if post_margin_m is None else float(post_margin_m)
    if key not in _KIN:
        _KIN[key] = MO.Kinematics(post_margin_m=key)
    return _KIN[key]


def _task(args: tuple) -> dict:
    seed, randomization, pdict, vdict, post_margin_m = args
    t0 = time.perf_counter()
    try:
        r = episode(seed, randomization, pdict, vdict, kin=_kin(post_margin_m))
        r.pop("grasp_log", None)
        r["error"] = None
    except Exception as e:  # a crash is a result too (kept, counted, and unstable under decision 043)
        r = {"seed": seed, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-2000:], "ok": False,
             "finite": False, "metric": {"success": False}, "steps": [], "failure": "sim_error",
             "randomization": randomization}
    r["task_wall_s"] = time.perf_counter() - t0
    r["pid"] = os.getpid()
    return r


def run(seeds: list[int], randomization: str, processes: int, out: Path, pdict: dict, vdict: dict,
        post_margin_m: float | None = None) -> tuple[list[dict], float]:
    if not 1 <= int(processes) <= sweep.MAX_PROCESSES:
        raise ValueError(f"processes must be 1 to {sweep.MAX_PROCESSES}, got {processes}")
    out.mkdir(parents=True, exist_ok=True)
    tasks = [(s, randomization, pdict, vdict, post_margin_m) for s in seeds]
    t0 = time.perf_counter()
    rs: list[dict] = []
    with mp.get_context("spawn").Pool(processes=processes, maxtasksperchild=4) as pool, \
            (out / "episodes.jsonl").open("w") as f:
        for r in pool.imap_unordered(_task, tasks, chunksize=1):
            rs.append(r)
            f.write(json.dumps(r, default=float, separators=(",", ":")) + "\n")
            f.flush()
            m = r.get("metric", {})
            print(f"[{len(rs)}/{len(tasks)}] seed {r['seed']} success={m.get('success')} iou={m.get('iou', 0):.3f} "
                  f"failure={r.get('failure')} steps={r.get('steps_taken')} err={r.get('error')} "
                  f"wall={r['task_wall_s']:.0f}s rss={r.get('maxrss_mb', 0):.0f}MB", flush=True)
    return sorted(rs, key=lambda r: r["seed"]), time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Per-episode reports
# ---------------------------------------------------------------------------

def s3_counts(r: dict) -> dict:
    """S3's counts of one episode (spec 9's safety reading as decision 045 and 048 record them): arm-arm contact steps,
    arm-table (a non-finger geom on the table) steps, pinch-rule violation steps, self-contact steps per arm, torque
    over 60% of stall, joint-limit steps and arm-platform steps."""
    c = r.get("contacts") or {}
    pr = r.get("pinch_rule") or {}
    sc = (r.get("self_contacts") or {}).get("contact_steps") or {}
    sl = r.get("servo_load") or {}
    over = sum(1 for s in sl.values() for v in (s.get("joints") or {}).values() if v.get("max_frac_stall", 0) >= 0.60)
    failed = sum(int(v.get("steps_failed", 0)) for s in sl.values() for v in (s.get("joints") or {}).values())
    return {"arm_arm_steps": int(c.get("arm_arm_steps", 0)), "arm_table_nonfinger_steps": int(c.get("arm_table_nonfinger_steps", 0)),
            "pinch_rule_violation_steps": int(pr.get("violation_steps", 0)),
            "pinch_rule_kinds": {k: int(v) for k, v in (pr.get("kinds") or {}).items() if v},
            "self_contact_steps": {k: int(v) for k, v in sc.items()},
            "arm_platform_steps": int(c.get("arm_platform_steps", 0)),
            "joints_over_60pct_stall": over, "servo_steps_failed": failed,
            "joint_limit_hit_steps": {k: int(v) for k, v in (r.get("joint_limit_hit_steps") or {}).items()}}


MAIN_FOLDS = ("sides", "left_side", "right_side", "hem_up")  # the band sequence's folds, in order ("sides": paired)
GAVE_UP = ("no grasp the executor can plan", "every grasp refused: the fold is left as it is")


def failure_mode(r: dict) -> str | None:
    """Decision 051's failure mode of an episode (decision 045's `failure` kept beside it): a crash; the executor's
    refusal after the re-plans; the step limit; the first of the band's folds the planner gave up for want of a grasp
    the executor could plan ("unreached" if none of its steps ran, else "unfinished"); else the metric's failed parts."""
    m = r.get("metric") or {}
    if m.get("success"):
        return None
    if r.get("error") or not r.get("ok", True):
        return "sim_error"
    if r.get("infeasible"):
        return f"infeasible:{r['infeasible'].get('reason')}"
    if int(r.get("steps_taken") or 0) >= MAX_STEPS or r.get("done") == "step limit":
        return "step_limit"
    gave_up = {e.get("fold") for e in r.get("planner_log") or [] if e.get("v2") in GAVE_UP}
    ran = {str(s.get("step", "")) for s in r.get("steps") or []}
    for fold in MAIN_FOLDS:
        if fold in gave_up:
            return f"{'unfinished' if fold in ran else 'unreached'}:{fold}"
    parts = [k[:-3] for k in ("iou_ok", "area_ok", "on_table_ok") if m.get(k) is False]
    return "metric:" + ",".join(parts) if parts else "metric"


def episode_row(r: dict, verdict: dict | None = None) -> dict:
    m = r.get("metric") or {}
    steps = r.get("steps") or []
    return {"seed": r.get("seed"), "success": bool(m.get("success")), "failure_mode": failure_mode(r), "iou": m.get("iou"),
            "area_ratio": m.get("area_ratio"), "off_table": m.get("vertices_off_table"), "failure": r.get("failure"),
            "steps": r.get("steps_taken"), "labels": [s.get("step") for s in steps],
            "arms": [s.get("acting") for s in steps], "done": r.get("done"),
            "hem_both": [((s.get("action") or {}).get("note") or {}).get("hem_both") for s in steps
                         if str(s.get("step", "")).startswith("hem_up")],
            "pair_both": [((s.get("action") or {}).get("note") or {}).get("pair_both") for s in steps
                          if str(s.get("step", "")).startswith("sides")],
            "hidden_pick": r.get("hidden_pick"),
            "hidden_by_step": [(s.get("hidden_pick") or {}).get("hidden") for s in steps],
            "s3": s3_counts(r), "rest_stretch_worst": r.get("rest_stretch_worst"),
            "stretch_rule": verdict, "wall_s": r.get("task_wall_s"), "error": r.get("error"),
            "missed": sum(len(s.get("missed", [])) for s in steps), "slipped": sum(len(s.get("slipped", [])) for s in steps),
            "infeasible": (r.get("infeasible") or {}).get("reason")}


def summarize(rs: list[dict], wall: float, processes: int, verdicts: dict[int, dict]) -> dict:
    out = XR.summarize(rs, wall, processes)
    rows = [episode_row(r, verdicts.get(int(r["seed"]))) for r in rs]
    hp = [r.get("hidden_pick") or {} for r in rs]
    picks = sum(int(h.get("picks", 0)) for h in hp)
    hid = sum(int(h.get("hidden", 0)) for h in hp)
    s3 = [x["s3"] for x in rows]
    out.update({
        "episodes_table": rows,
        "hidden_pick": {"picks": picks, "hidden": hid, "rate": hid / picks if picks else None,
                        "episodes_with_hidden": sum(1 for h in hp if h.get("hidden", 0) > 0),
                        "steps": sum(int(h.get("steps", 0)) for h in hp),
                        "steps_with_hidden": sum(int(h.get("steps_with_hidden", 0)) for h in hp),
                        "cover_min_m": VIS.COVER_MIN_M, "camera": "decision 008's left optical centre",
                        "gated": False},
        "s3_episodes_with": {k: sum(1 for x in s3 if (x[k] if not isinstance(x[k], dict) else sum(x[k].values())) > 0)
                             for k in ("arm_arm_steps", "arm_table_nonfinger_steps", "pinch_rule_violation_steps",
                                       "self_contact_steps", "arm_platform_steps", "joints_over_60pct_stall",
                                       "servo_steps_failed", "joint_limit_hit_steps")},
        "hem_both": {"steps": sum(len(x["hem_both"]) for x in rows),
                     "both_arms": sum(1 for x in rows for h in x["hem_both"] if h is True)},
        "arms_per_step": {k: sum(1 for x in rows for a in x["arms"] if len(a or []) == k) for k in (1, 2)},
        "failure_modes": {k: sum(1 for x in rows if x["failure_mode"] == k)
                          for k in sorted({x["failure_mode"] for x in rows if x["failure_mode"]})},
    })
    return out


# ---------------------------------------------------------------------------
# Decision 043's rule over a run or chunk
# ---------------------------------------------------------------------------

def rule_check(rs: list[dict], logical_run: str, run_id: str) -> tuple[dict, dict[int, dict]]:
    from training.student import stretch_rule as R

    ledger = R.Ledger.read(REPO_ROOT / "experiments" / "registry.jsonl")
    rule = R.RuleRun(RULE_KIND, logical_run)
    verdicts = {int(r["seed"]): rule.add(r).to_dict() for r in rs}
    return rule.end_chunk(ledger, run_id), verdicts


def may_start(answered_by: str | None) -> None:
    from training.student import stretch_rule as R

    R.Ledger.read(REPO_ROOT / "experiments" / "registry.jsonl").may_start(answered_by)


def sleeps_during(start: dt.datetime, end: dt.datetime) -> list[str]:
    """`pmset -g log` Sleep / Wake lines between start and end (a timed run that spans a sleep is re-run)."""
    try:
        log = subprocess.run(["pmset", "-g", "log"], capture_output=True, text=True, timeout=120).stdout
    except (OSError, subprocess.SubprocessError):
        return ["pmset unavailable"]
    out = []
    for ln in log.splitlines():
        f = ln.split()  # date, time, zone, event type: a real Sleep, Wake or DarkWake (not an assertion or a request)
        if len(f) < 5 or f[3] not in ("Sleep", "Wake", "DarkWake") or (f[3] == "Wake" and f[4] == "Requests"):
            continue
        try:
            t = dt.datetime.strptime(ln[:19], "%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue
        if start <= t <= end:
            out.append(ln[:120])
    return out


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def _config(stage: str, seeds: list[int], randomization: str, processes: int, pdict: dict, vdict: dict) -> dict:
    import mujoco

    from training.cloth import gate_b, priors
    from training.executor import jaw as J
    from training.executor import pinch as PR

    return {"stage": stage, "cloth": CLOTH, "cloth_record": sweep.candidate_record(CLOTH), "planner": "expert v2",
            "planner_config": pdict, "v2_config": vdict, "seeds": xr.spans(seeds), "tuck": True,
            "randomization": randomization,
            "randomized": {"material": "gate_b.sample_material (decision 026's ranges, cloth-on-table friction included)",
                           "material_ranges": {k: {"range": list(priors.PRIORS[k][1]), "law": priors.PRIORS[k][2]}
                                               for k in gate_b.MATERIAL_KEYS},
                           "grasp_noise": {"miss": list(MISS_RATE_RANGE), "slip": list(SLIP_RATE_RANGE)},
                           "servo": SV.config()} if randomization == "on" else None,
            "tier1_zone": {"pos_range_m": sf.TIER1_POS_RANGE_M, "yaw_range_rad": sf.TIER1_YAW_RANGE_RAD, "decision": "020"},
            "rig": "models/rig-cloth/rig.json (decision 031's cloth gripper)", "jaw_volume": J.cloth_jaw().to_dict(),
            "motion": MO.config(), "pinch_rule": PR.config(), "grasp_check": "stub (spec 7 TODO, not claimed)",
            "max_steps": MAX_STEPS, "metric": fold_metric.MetricParams().to_dict(), "processes": processes,
            "mujoco": mujoco.__version__, "scene": XR.scene_record(sweep.candidate(CLOTH)[0].timestep),
            "hidden_pick": {"cover_min_m": VIS.COVER_MIN_M, "eye_m": list(VIS.left_optical_centre())}}


def configs(planner_json: str | None, v2_json: str | None) -> tuple[dict, dict]:
    """The whole PlannerConfig and V2Config a run uses (v2's defaults with the JSON's overrides), as dicts."""
    p = v2_planner_config(**(json.loads(planner_json) if planner_json else {}))
    p.validate()
    v = V2Config(**{k: (tuple(x) if isinstance(x, list) else x)
                    for k, x in (json.loads(v2_json) if v2_json else {}).items()})
    return p.to_dict(), v.to_dict()


def _do_run(args, stage: str, seeds: list[int], logical_run: str, gate_note: str | None = None) -> int:
    may_start(args.answered_by)
    rec0 = fr.record_fields()
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + f"-D-{args.slug}"
    out = REPO_ROOT / "runs" / run_id
    pdict, vdict = configs(args.planner, args.v2)
    cfg = _config(stage, seeds, args.randomization, args.processes, pdict, vdict)
    cfg["logical_run"] = logical_run
    power = {"start": sweep.power_state()}
    margin = getattr(args, "post_margin_m", None)
    cfg["post_margin_m"] = MO.POST_MARGIN_M if margin is None else margin
    rs, wall = run(seeds, args.randomization, args.processes, out, pdict, vdict, margin)
    end = dt.datetime.now()
    power["end"] = sweep.power_state()
    power["sleeps"] = sleeps_during(now, end)
    blk, verdicts = rule_check(rs, logical_run, run_id)
    summary = summarize(rs, wall, args.processes, verdicts)
    summary["stretch_rule"] = blk
    (out / "summary.json").write_text(json.dumps({"run_id": run_id, "config": cfg, "summary": summary, "wall_s": wall,
                                                  "power": power}, indent=1, default=float) + "\n")
    print(json.dumps({k: summary.get(k) for k in ("success", "success_wilson95", "failure_reasons", "hidden_pick",
                                                  "s3_episodes_with", "wall_per_episode_s_mean")}, indent=1, default=float))
    print(json.dumps({k: blk[k] for k in ("chunk", "run_so_far", "cumulative", "stop", "on")}, default=float))
    if args.no_record:
        return 3 if blk["stop"] else 0
    notes = args.notes or (f"Decision 051: expert v2 with full arms, {stage}, training cloth {CLOTH}, {len(seeds)} seeds, "
                           f"randomization {args.randomization}, {args.processes} processes, logical run {logical_run}. "
                           f"{gate_note or 'Decides no gate.'} Decision 043's rule: stop={blk['stop']}.")
    metrics = {k: v for k, v in summary.items() if k != "episodes_table"}
    metrics["episodes_table_in"] = f"runs/{run_id}/summary.json"
    metrics["stretch_rule"] = blk
    line = XR._line(rec0, run_id, now, cfg, seeds, wall, power, metrics,
                    [f"runs/{run_id}/episodes.jsonl", f"runs/{run_id}/summary.json",
                     f"../bimanual-fold-raw/runs/{run_id}/"], notes, args.supersedes)
    if blk["stop"]:
        line["aborted"] = f"decision 043's 1% stop ({', '.join(blk['on'])}): no new run or chunk starts"
    fr._append_registry(line)
    fr._copy_raw(out, run_id)
    print(f"wrote runs/{run_id}/, registry line {run_id}")
    if blk["stop"]:
        print("STOP: decision 043's 1% stop fired; ask Connor (no new run or chunk starts)")
        return 3
    return 0


def cmd_dev(args) -> int:
    seeds = check_seeds(_parse(args.seeds), dev=True)
    return _do_run(args, "expert-v2-dev", seeds, args.logical_run or f"expert-v2-dev-{args.slug}")


def _parse(text: str) -> list[int]:
    seeds: list[int] = []
    for part in text.split(","):
        a, b = (int(v) for v in part.split(":"))
        seeds.extend(range(a, b))
    return seeds


def load_protocol() -> dict:
    return json.loads(PROTOCOL.read_text())


def _git(*a: str) -> str:
    return subprocess.run(["git", *a], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout


def check_frozen(proto: dict) -> None:
    """A gate chunk runs from a clean tree whose code is the protocol's frozen commit (FROZEN_MAY_DIFFER may differ)."""
    if _git("status", "--porcelain").strip():
        raise RuntimeError("a gate chunk runs from a clean tree")
    frozen = proto["frozen_commit"]
    changed = [p for p in _git("diff", "--name-only", frozen, "HEAD").splitlines() if p.strip()]
    bad = [p for p in changed if not p.startswith(FROZEN_MAY_DIFFER)]
    if bad:
        raise RuntimeError(f"code differs from the frozen commit {frozen}: {bad[:5]}")


def cmd_gate(args) -> int:
    proto = load_protocol()
    cond = proto["conditions"][args.condition]
    seeds = list(range(*proto["seeds"]))
    size = int(proto["chunk_size"])
    chunk = seeds[args.chunk * size:(args.chunk + 1) * size]
    if not chunk:
        raise ValueError(f"chunk {args.chunk} is past the protocol's {len(seeds)} seeds")
    XR.check_seeds(chunk)
    check_frozen(proto)
    args.randomization = cond["randomization"]
    args.processes = min(int(proto["processes"]), len(chunk))
    args.slug = f"expert2-gate-{args.condition}"
    args.planner, args.v2 = json.dumps(proto["planner_config"]), json.dumps(proto["v2_config"])
    return _do_run(args, f"expert-v2-gate-{args.condition}", chunk, cond["logical_run"],
                   f"Gate protocol chunk {args.chunk} (experiments/expert_v2_gate_protocol.json); a chunk decides nothing.")


def max_failures(n: int) -> int:
    """The most failures of n episodes that still meet spec 8's bar (5 of 50)."""
    return n - math.ceil(GATE_BAR * n - 1e-9)


def reading(success: dict[int, bool], proto: dict, condition: str) -> dict:
    """The protocol's reading (study section 2.4) of one condition from each seed's Tier-1 success. The gated condition
    over all its seeds: PASS at >= GATE_BAR, else FAIL. Stopped early (`curtailed`) only on whole first chunks, and for
    the gated condition only where FAIL was settled at the last chunk run and not before (more than `max_failures`
    failures). The other condition decides nothing, on all its seeds or the same first chunks."""
    want = list(range(*proto["seeds"]))
    size = int(proto["chunk_size"])
    seeds = sorted(int(s) for s in success)
    n, succ = len(seeds), sum(1 for s in seeds if success[s])
    problems = []
    full = seeds == want
    curtailed = (not full and n > 0 and n % size == 0 and seeds == want[:n])
    if not full and not curtailed:
        problems.append(f"episodes cover {n} seeds, not the protocol's {len(want)} (or its first whole chunks) exactly once")
    gated = condition == proto["gated_condition"]
    limit = max_failures(len(want))
    if gated and curtailed:
        fails = [sum(1 for s in want[:k] if not success[s]) for k in range(size, n + 1, size)]
        if fails[-1] <= limit:
            problems.append(f"stopped at {n} seeds with {fails[-1]} failures: {len(want) - limit} of {len(want)} was "
                            "still possible")
        elif any(f > limit for f in fails[:-1]):
            problems.append("chunks ran after FAIL was settled")
    verdict = None
    if gated and not problems:
        verdict = "FAIL" if curtailed else ("PASS" if succ / n >= GATE_BAR else "FAIL")
    lo, hi = sweep.wilson(succ, n) if n else (None, None)
    return {"condition": condition, "episodes": n, "success": succ, "success_rate": succ / n if n else None,
            "success_wilson95": [lo, hi], "bar": GATE_BAR, "max_failures": limit, "curtailed": curtailed,
            "verdict": verdict, "problems": problems}


def cmd_score(args) -> int:
    """The protocol's reading of one condition over its chunk runs: every protocol seed exactly once, every chunk
    clean on the frozen code; the bar for the "on" condition (spec 8's >= 90%); the "off" condition is reported."""
    proto = load_protocol()
    cond = proto["conditions"][args.condition]
    reg = [json.loads(ln) for ln in (REPO_ROOT / "experiments" / "registry.jsonl").read_text().splitlines() if ln.strip()]
    by_id = {r["run_id"]: r for r in reg}
    rs, problems = [], []
    for rid in args.runs:
        line = by_id.get(rid)
        if line is None:
            problems.append(f"{rid}: no registry line")
            continue
        if line.get("dirty"):
            problems.append(f"{rid}: dirty")
        if (line.get("config") or {}).get("logical_run") != cond["logical_run"]:
            problems.append(f"{rid}: not this condition's logical run")
        changed = [p for p in _git("diff", "--name-only", proto["frozen_commit"], line["bimanual_fold_commit"]).splitlines()
                   if p.strip() and not p.startswith(FROZEN_MAY_DIFFER)]
        if changed:
            problems.append(f"{rid}: code differs from the frozen commit: {changed[:3]}")
        rs += XR._load_episodes(rid)
    want = list(range(*proto["seeds"]))
    by_seed: dict[int, bool] = {}
    for r in rs:
        s = int(r["seed"])
        if s in by_seed or s not in want:
            problems.append(f"seed {s} twice or not the protocol's")
        by_seed[s] = bool((r.get("metric") or {}).get("success"))
    out = reading(by_seed, proto, args.condition)
    out["problems"] = problems + out["problems"]
    decides = args.condition == proto["gated_condition"] and not out["problems"]
    if not decides:
        out["verdict"] = None
    out["chunks"] = list(args.runs)
    verdict = out["verdict"]
    print(json.dumps(out, indent=1))
    if args.no_record:
        return 0
    rec0 = fr.record_fields()
    now = dt.datetime.now()
    # Not "-D-expert...": tests/test_expert.py reads every such line as expert v1's (training cloth, no gate).
    run_id = now.strftime("%Y%m%d-%H%M%S") + f"-D-gate-expert-v2-{args.condition}"
    summary = summarize(rs, 0.0, 1, {})
    summary.pop("processes", None)
    metrics = {**{k: v for k, v in summary.items() if k != "episodes_table"}, **out}
    line = xr._registry_line(run_id, now, {"stage": "expert-v2-score", "cloth": CLOTH, "condition": args.condition,
                                           "protocol": json.loads(PROTOCOL.read_text())}, sorted(by_seed), 0.0,
                             {"start": sweep.power_state(), "end": sweep.power_state()}, metrics,
                             [f"../bimanual-fold-raw/runs/{r}/" for r in args.runs],
                             f"Decision 051: the pre-registered protocol's reading, condition {args.condition}; "
                             f"{'decides the protocol (spec 8 >= 90%): ' + str(verdict) if decides else 'decides nothing'}."
                             " Not decision 001's validation-set check.", args.supersedes, rec0)
    line["kind"] = "eval"
    line["gate"] = "D-expert-v2-protocol" if decides else None
    fr._append_registry(line)
    print(f"registry line {run_id}")
    return 0


def cmd_render(args) -> int:
    """Re-run one episode of a recorded run (its seed, condition and planner configs) with a frame recorder and render
    it as training/executor/run.py's `render` does (two views, the arms' CAD meshes): raw frames and MP4s to
    ../bimanual-fold-raw/runs/<run_id>/, curated MP4s and final stills to media/clips/ with manifest rows, one registry
    line. The episode must reproduce the source run's record for the seed (success, failure, steps, labels)."""
    import csv

    os.environ.setdefault("MUJOCO_GL", "cgl")
    from training.cloth import render as rd
    from training.executor.scene import build_arm_scene

    src_line = next(json.loads(ln) for ln in (REPO_ROOT / "experiments" / "registry.jsonl").read_text().splitlines()
                    if ln.strip() and json.loads(ln)["run_id"] == args.source_run)
    scfg = src_line["config"]
    seed = int(args.seed)
    src = next((e for e in XR._load_episodes(args.source_run) if int(e["seed"]) == seed), None)
    if src is None:
        raise SystemExit(f"seed {seed} is not in run {args.source_run}")
    XR.check_seeds([seed])
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + f"-D-{args.slug}"
    rec0 = fr.record_fields()
    raw_root = fr._raw_root()
    raw = (raw_root / "runs" / run_id) if raw_root is not None else REPO_ROOT / "runs" / run_id
    recorder = sf.EpisodeRecorder(every=args.every)
    power = {"start": sweep.power_state()}
    t0 = time.perf_counter()
    r = episode(seed, scfg["randomization"], scfg["planner_config"], scfg["v2_config"], recorder=recorder,
                kin=_kin(scfg.get("post_margin_m")))
    same = (bool(src["metric"].get("success")) == bool(r["metric"].get("success")) and src.get("failure") == r.get("failure")
            and src.get("steps_taken") == r.get("steps_taken")
            and [s.get("step") for s in src["steps"]] == [s.get("step") for s in r["steps"]])
    source = {"run": args.source_run, "success": bool(src["metric"].get("success")), "failure": src.get("failure"),
              "steps_taken": src.get("steps_taken"), "reproduced": same}
    print(json.dumps({"source": source}))
    cfg, _ = sweep.candidate(CLOTH)
    mesh = sf.seeded_garment(seed, mesh_config=sweep.candidate_mesh(CLOTH))
    scene = build_arm_scene(mesh, cfg, cad_visuals=True)
    fps = 1.0 / (args.every * cfg.timestep)
    m = r["metric"]
    verdict = (f"seed {seed}: {'success' if m.get('success') else 'fail'} (IoU {m.get('iou', 0):.3f}, "
               f"{r.get('failure') or 'Tier-1'}), {r.get('steps_taken')} steps, randomization {scfg['randomization']}")
    title = "Expert v2, full arms, training cloth"
    clips = REPO_ROOT / "media" / "clips"
    media = []
    for view, cam in XR.ARM_VIEWS.items():
        rd.VIEWS.setdefault(view, cam)
        rd.CAPTION.setdefault(view, XR.ARM_VIEW_CAPTIONS[view])
    for view in XR.ARM_VIEWS:
        n = rd.write_view(scene.cloth, recorder.frames, view, title, fps, raw, clips, name=args.clip_name)
        media += [(f"../bimanual-fold-raw/runs/{run_id}/{args.clip_name}-{view}.mp4", view,
                   f"{rd.CAPTION[view]}: {args.what}, {verdict} (raw 1280x960, {fps:.1f} fps, real time)"),
                  (f"../bimanual-fold-raw/runs/{run_id}/frames/{view}/", view,
                   f"{rd.CAPTION[view]}: raw PNG frames of the {args.what} ({n} frames)"),
                  (f"media/clips/{args.clip_name}-{view}.mp4", view,
                   f"{rd.CAPTION[view]}: {args.what}, {verdict} (640x480, {fps:.1f} fps, real time)"),
                  (f"media/clips/{args.clip_name}-{view}-final.png", view,
                   f"{rd.CAPTION[view]}: final state of the {args.what}, {verdict} (640x480 still)")]
    wall = time.perf_counter() - t0
    power["end"] = sweep.power_state()
    r.pop("grasp_log", None)
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "episode.json").write_text(json.dumps({"seed": seed, "result": r}, indent=1, default=float) + "\n")
    with (REPO_ROOT / "media" / "manifest.csv").open("a", newline="") as f:
        w = csv.writer(f)
        for path, view, caption in media:
            cam = f"native {XR.ARM_VIEW_CAPTIONS[view]} (lookat, distance, azimuth, elevation = {XR.ARM_VIEWS[view]})"
            w.writerow([path, now.date().isoformat(), run_id, rec0["bimanual_fold_commit"], rec0["robot_sim_commit"],
                        f"expert v2 (decision 051), full arms, rig-cloth arms, training cloth {CLOTH}", cam, caption])
    conf = {"stage": "expert-v2-render", "cloth": CLOTH, "seed": seed, "source_run": args.source_run,
            "randomization": scfg["randomization"], "planner_config": scfg["planner_config"],
            "v2_config": scfg["v2_config"], "every": args.every, "fps": fps, "clip_name": args.clip_name,
            "what": args.what, "source": source}
    metrics = {"metric": m, "failure": r.get("failure"), "steps_taken": r.get("steps_taken"),
               "labels": [s.get("step") for s in r["steps"]], "frames": len(recorder.frames), "reproduced": same,
               "hidden_pick": r.get("hidden_pick")}
    line = XR._line(rec0, run_id, now, conf, [seed], wall, power, metrics,
                    [f"../bimanual-fold-raw/runs/{run_id}/episode.json"],
                    f"Decision 051: native renders of the {args.what} (seed {seed} of {args.source_run}). A render "
                    "decides nothing; its episode is the source run's, re-run (decision 043 counts it there).",
                    args.supersedes)
    line["media"] = [p for p, *_ in media]
    fr._append_registry(line)
    print(f"wrote {raw}, media/clips/{args.clip_name}-*, registry line {run_id}: {verdict}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--no-record", action="store_true")
        p.add_argument("--notes", default=None)
        p.add_argument("--supersedes", default=None)
        p.add_argument("--answered-by", default=None, help="the record of Connor's answer to a recorded 043 stop")

    d = sub.add_parser("dev")
    d.add_argument("--seeds", required=True)
    d.add_argument("--randomization", choices=("on", "off"), default="on")
    d.add_argument("--processes", type=int, default=10)
    d.add_argument("--slug", default="expert2-dev")
    d.add_argument("--logical-run", default=None)
    d.add_argument("--planner", default=None, help="PlannerConfig as JSON (default: v2_planner_config())")
    d.add_argument("--v2", default=None, help="V2Config as JSON (default: V2Config())")
    d.add_argument("--post-margin-m", type=float, default=None,
                   help="a diagnostic only: the executor's upper-post margin (default decision 006's 5 mm); never a gate")
    common(d)
    g = sub.add_parser("gate")
    g.add_argument("--condition", choices=("on", "off"), required=True)
    g.add_argument("--chunk", type=int, required=True)
    common(g)
    s = sub.add_parser("score")
    s.add_argument("--condition", choices=("on", "off"), required=True)
    s.add_argument("runs", nargs="+")
    common(s)
    r = sub.add_parser("render")
    r.add_argument("--source-run", required=True)
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--slug", default="expert2-render")
    r.add_argument("--clip-name", required=True)
    r.add_argument("--what", required=True)
    r.add_argument("--every", type=int, default=6)
    r.add_argument("--supersedes", default=None)
    args = ap.parse_args(argv)
    return {"dev": cmd_dev, "gate": cmd_gate, "score": cmd_score, "render": cmd_render}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
