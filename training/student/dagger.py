"""Behaviour cloning and DAgger for both student policies (spec 8: policy 2 "trained by imitation plus DAgger"; "train
both"), with decision 043's rule on every round, held-out seeds refused, and the student run in collection through its
ONNX export.

Which network (`DaggerConfig.policy`): "policy2", PickPlaceNet on the expert's step labels (`nets.pickplace_targets`,
over `dataset.pickplace_rows`: an expert label the executor refused with no answer is no demonstration); or "policy1",
KeypointNet on the steps' keypoint labels (`nets.keypoint_targets`: FOLD_KEYPOINTS' vertex positions and their
visibility from the rendered camera), whose student rounds run `keypoint_planner.KeypointPolicy` on the exported
network. Policy 1's planner reads keypoints from the first observation only, and the first observation is the start,
which no policy changes: so for policy 1 the student rounds add states the keypoint network is trained on but not the
ones it is used on; behaviour cloning on the expert's episodes is the part that matters (recorded in decision 050).

DAgger (Ross, Gordon and Bagnell, "A Reduction of Imitation Learning and Structured Prediction to No-Regret Online
Learning", AISTATS 2011, https://arxiv.org/pdf/1011.0686, fetched 2026-12-07, Algorithm 3.1): at iteration i run
pi_i = beta_i pi* + (1 - beta_i) pi_hat_i, collect the visited states with the expert's actions, aggregate, train
pi_hat_{i+1} on the aggregate, and "Return best pi_hat_i on validation". The paper: "The simple, parameter-free version of
the algorithm described above is the special case beta_i = I(i = 1) for I the indicator function, which often performs
best in practice". That is the default schedule here (`beta = "indicator"`): round 0 is the expert's demonstrations
(behaviour cloning's data), every later round is the student alone with the expert labelling.

Each round also writes every episode's whole runner record, kept or excluded, with decision 043's verdict, to
round_NN/records.jsonl (decision 043 item 4 keeps a flagged episode "in its run's raw output"; the expert's refused
proposals, `expert_answers`, `not_run` and the draws are in it).

Rounds (`run`):
  round 0: expert episodes (beta 1) -> dataset -> train the student on it (behaviour cloning)
  round i >= 1: student episodes (beta_i) labelled by the expert -> dataset -> aggregate every round's -> retrain
  stop when the student's success over a round's episodes has not risen by more than `min_gain` over the best round
  for `patience` rounds ("until success stops improving"), or after `max_rounds`; return the best round's student.

Which student is best: Ross et al. return "best pi_hat_i on validation". Here round i's own episodes are that
validation: they are collected by pi_hat_i on fresh seeds before pi_hat_i is trained on them, so it has never seen
them. The choice reads only the episodes decision 043 keeps (`Round.success_kept`): a flagged or unstable episode is
left out of every split used to choose a model (decision 043, item 4). `Round.success` (every episode) is reported.
The data budget's separate validation episodes (budget.PLANS) are a further held-apart set the data-generation item may
use instead; this loop does not need them.

Each round's success is the share of its episodes that pass spec 1 (the expert's scoring of the final state). Each round
is decision 043's own logical run ("a new DAgger round is a new run"): its rule block (`stretch_rule.RuleRun`, kind
"dagger"; round 0's kind is "expert") is computed when its episodes are in, against the ledger the caller gives plus
this run's earlier rounds; a stop raises `StopAndAsk` after the round's dataset, block and registry line are written,
before any training on it. Flagged, unstable and non-finite episodes never enter a round's dataset
(dataset.DatasetWriter).

The registry (decision 043 items 5 and 6: "Each check's two counts go in the registry line"; a stop means no new run
starts). `run` itself appends one registry line per round, before it raises `StopAndAsk` and before any training on the
round: run id `<run_id>-rNN`, `kind` train, phase D, `seeds` the round's, and `metrics.stretch_rule` the round's block
(its own `logical_run`), the shape `stretch_rule.Ledger.read` reads. So a stop lasts beyond the call (the next run,
given `Ledger.read` of that registry, is refused before it collects) and every DAgger round is in the cumulative count.
A line is written even when the round's dataset fails part-way (with `aborted`), since its episodes ran. Where the lines
go is an explicit argument with no default (`registry=`): a registry path, or None only in a declared smoke or test
mode (`mode="smoke"` or `"test"`), so a caller cannot leave it out silently. With a registry, the ledger given must be
that registry's own reading (`Ledger.read`), and in a real run (`mode="run"`) the run id has the registry's form. The
repo's registry (experiments/registry.jsonl) takes only an output folder under the raw root, whose paths its lines
give relative to it (../bimanual-fold-raw/...): no absolute path reaches a committed file. Each line records `answered_by`
when an answer of Connor's let the run start past a recorded stop (decision 043 item 6). The registry's tags
(`run/<run id>`) are the driver's to push. A round with no kept episode to train on yet (every episode left out, below
the stop) ends the run with that reason.

`collect(specs, onnx_bytes) -> [rollout.Episode]` runs the episodes: `pool_collect(processes, policy)` (worker
processes, each running `rollout.seed_episode` with the student built from `onnx_bytes`: policy 2's
`policies.PickPlacePolicy`, or policy 1's `KeypointPolicy` on `policies.keypoints_fn`), or a fake in tests. A collector
names its policy (`collect.policy_kind`, policy 2 when absent), and the loop refuses one that is not the config's.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from training.student import dataset as D
from training.student import nets as N
from training.student import stretch_rule as SR
from training.student import train as T
from training.student.rollout import EpisodeSpec

POLICIES = ("policy2", "policy1")
MODES = ("run", "smoke", "test")  # "smoke" and "test" may write no registry line (registry=None); "run" must
RUN_ID = re.compile(r"^\d{8}-\d{6}-D-[A-Za-z0-9._-]+$")  # experiments/README.md: YYYYMMDD-HHMMSS-<phase>-<slug>
REPO_ROOT = Path(__file__).resolve().parents[2]
REPO_REGISTRY = REPO_ROOT / "experiments" / "registry.jsonl"  # the committed registry (module state; tests replace it)


@dataclass(frozen=True)
class DaggerConfig:
    beta: str = "indicator"  # beta_0 = 1, beta_i = 0 after (Ross et al. 2011); or "decay:<p>" for beta_i = p ** i
    max_rounds: int = 6
    min_gain: float = 0.0
    patience: int = 1
    env: str = "floating"
    noise: str = "off"
    material: str = "nominal"
    width: int = 32
    train: T.TrainConfig = T.TrainConfig()
    retrain: str = "continue"  # continue from the last round's weights, or "scratch"
    policy: str = "policy2"  # policy2 (PickPlaceNet) or policy1 (KeypointNet)

    def beta_at(self, i: int) -> float:
        if self.beta == "indicator":
            return 1.0 if i == 0 else 0.0
        if self.beta.startswith("decay:"):
            return float(self.beta.split(":", 1)[1]) ** i
        raise ValueError(f"unknown beta schedule {self.beta!r}")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["train"] = self.train.to_dict()
        return d


@dataclass
class Round:
    index: int
    beta: float
    seeds: list[int]
    episodes: int
    kept: int
    success: float  # every episode of the round (reported)
    success_kept: float | None  # decision 043's kept episodes only (what chooses the best round); None if none kept
    student_success: float | None
    rule: dict
    train: dict | None = None
    onnx_sha256: str | None = None

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items()}


@dataclass
class Result:
    rounds: list[Round] = field(default_factory=list)
    best_round: int | None = None
    stopped: str = ""
    onnx_by_round: dict[int, bytes] = field(default_factory=dict)

    def best_onnx(self) -> bytes | None:
        return self.onnx_by_round.get(self.best_round) if self.best_round is not None else None

    def to_dict(self) -> dict:
        return {"rounds": [r.to_dict() for r in self.rounds], "best_round": self.best_round, "stopped": self.stopped}


def _ledger_after(ledger: SR.Ledger, blk: dict) -> SR.Ledger:
    """The ledger with a block just computed added (this run's earlier rounds count toward the cumulative stop)."""
    c = SR.Counts.from_dict(blk["chunk"])
    by_run = dict(ledger.by_run)
    by_run[blk["logical_run"]] = by_run.get(blk["logical_run"], SR.Counts()) + c
    return SR.Ledger(ledger.cumulative + c, by_run, ledger.stopped_by + ([blk["chunk_run_id"]] if blk["stop"] else []))


# ---------------------------------------------------------------------------------------------------------------------
# A round's registry line (module state the tests replace: no git, pmset or raw folder there)
# ---------------------------------------------------------------------------------------------------------------------

def record_fields() -> dict:
    """The registry's commit fields (fold_rate's: robot_sim_commit is the lock's)."""
    from training.cloth import fold_rate as fr

    return fr.record_fields()


def power_state() -> str | None:
    from training.cloth import sweep

    return sweep.power_state()


def clock_check(start: dt.datetime, end: dt.datetime) -> dict:
    """`pmset -g log`'s system sleeps inside the round (wall times across one are invalid)."""
    from training.eval.flex_parity import clock_check as cc

    return cc(start, end)


def raw_root() -> Path | None:
    """../bimanual-fold-raw beside the main checkout, or None."""
    from training.cloth import fold_rate as fr

    return fr._raw_root()


def _unavailable(e: BaseException) -> str:
    return f"unavailable: {type(e).__name__}: {e}"[:200]


def _power() -> str | None:
    """power_state(), or why it is unavailable: a failing pmset never keeps a round's line from being written."""
    try:
        return power_state()
    except Exception as e:  # noqa: BLE001 (recorded in the line)
        return _unavailable(e)


def _committed(registry: Path) -> bool:
    """The repo's registry (this checkout's, or any checkout's experiments/registry.jsonl)."""
    p = Path(registry)
    return p.resolve() == Path(REPO_REGISTRY).resolve() or (p.name == "registry.jsonl" and p.parent.name == "experiments")


def _raw_relative(out: Path) -> Path | None:
    raw = raw_root()
    if raw is None:
        return None
    try:
        return Path(out).resolve().relative_to(Path(raw).resolve())
    except ValueError:
        return None


def _round_logs(out: Path, i: int) -> list[str]:
    rel = _raw_relative(out)
    base = f"../bimanual-fold-raw/{rel.as_posix()}" if rel is not None else str(out)
    return [f"{base}/round_{i:02d}/{n}" for n in ("records.jsonl", "rule.json", "meta/episodes.jsonl",
                                                    "meta/excluded.jsonl")]


def _append_round_line(registry: Path, *, run_id: str, i: int, beta: float, seeds: list[int], blk: dict,
                       cfg: DaggerConfig, mode: str, fields: dict, start: dt.datetime, wall_s: float, power: dict,
                       out: Path, round_metrics: dict, answered_by: str | None, aborted: str | None) -> str:
    """One registry line for a round (experiments/README.md's schema), carrying its decision 043 block where
    `stretch_rule.Ledger.read` reads it (`metrics.stretch_rule`)."""
    from training.cloth.scene import config_hash

    try:
        end_fields = record_fields()
        dirty = bool(fields.get("dirty")) or bool(end_fields.get("dirty"))
    except Exception:  # noqa: BLE001 (a tree whose state cannot be read is not called clean)
        dirty = True
    try:
        clock = clock_check(start, dt.datetime.now())
        sleeps, clock_note = clock.get("system_sleep_events"), None
    except Exception as e:  # noqa: BLE001 (recorded in the line)
        sleeps, clock_note = None, _unavailable(e)
    conf = json.loads(json.dumps({"stage": "student-dagger", "dagger_run": run_id, "round": i, "beta": beta,
                                  "mode": mode, "dagger": cfg.to_dict()}, default=str))
    rid = blk["chunk_run_id"]
    line = {"run_id": rid, "date": start.isoformat(timespec="seconds"), "kind": "train", "phase": "D", "gate": None,
            **fields, "dirty": dirty, "config_hash": config_hash(conf), "config": conf, "seeds": [int(s) for s in seeds],
            "wall_time_s": round(wall_s, 1), "power": power, "sleeps_during_run": sleeps,
            **({"sleep_check": clock_note} if clock_note else {}),
            "metrics": {SR.METRICS_KEY: blk, "round": round_metrics}, "logs": _round_logs(out, i), "media": [],
            **({"answered_by": answered_by} if answered_by else {}), **({"aborted": aborted} if aborted else {}),
            "notes": (f"{cfg.policy} DAgger run {run_id}, round {i} (beta {beta}, {blk['kind']}, {mode}): "
                      f"{round_metrics['episodes']} episodes, {round_metrics['kept']} kept; decision 043: "
                      f"{blk['chunk']['flagged']} flagged, {blk['chunk']['unstable']} unstable, run so far "
                      f"{blk['run_so_far']['excluded']} of {blk['run_so_far']['episodes']}, cumulative "
                      f"{blk['cumulative']['excluded']} of {blk['cumulative']['episodes']}"
                      + (f"; STOP on {blk['on']}" if blk["stop"] else "") + (f"; aborted ({aborted})" if aborted else ""))}
    with Path(registry).open("a") as fh:
        fh.write(json.dumps(D._plain(line), separators=(",", ":"), default=float) + "\n")
    return rid


def _check_sink(registry: Path | None, mode: str, ledger: SR.Ledger, run_id: str, out: Path,
                n_rounds: int) -> Path | None:
    """Where the rounds' decision 043 lines go (module docstring), checked before anything runs."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if registry is None:
        if mode == "run":
            raise ValueError("a run writes each round's decision 043 block to a registry: pass registry=<path> "
                             "(None only in a declared smoke or test mode, mode='smoke' or 'test')")
        return None
    registry = Path(registry)
    if mode == "run" and not RUN_ID.match(str(run_id)):
        raise ValueError(f"run id {run_id!r} is not the registry's YYYYMMDD-HHMMSS-D-<slug>")
    taken = {str(json.loads(x).get("run_id")) for x in (registry.read_text().splitlines() if registry.exists() else [])
             if x.strip()}
    clash = sorted(taken & {f"{run_id}-r{i:02d}" for i in range(n_rounds)})
    if clash:  # Ledger.read refuses a run id that appears twice with a block
        raise ValueError(f"the registry has lines {clash} already: a new run takes a new run id")
    if SR.Ledger.read(registry) != ledger:
        raise ValueError(f"the ledger given is not {registry}'s own reading (stretch_rule.Ledger.read): the rounds' "
                         "checks would not count what the registry holds")
    if _committed(registry) and _raw_relative(out) is None:
        raise ValueError("with the repo's registry, the output folder must be under the raw root "
                         "(../bimanual-fold-raw/), so the lines' logs are relative paths (no absolute path in a "
                         "committed file)")
    return registry


def new_model(cfg: DaggerConfig):
    if cfg.policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}, got {cfg.policy!r}")
    return N.PickPlaceNet(cfg.width) if cfg.policy == "policy2" else N.KeypointNet(cfg.width)


def training_targets(arr: dict[str, np.ndarray], policy: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """(grid, aux, targets) of an aggregate for one policy (module docstring)."""
    if policy == "policy2":
        a = D.select(arr, D.pickplace_rows(arr))
        return a["grid"], a["aux"], N.pickplace_targets(a)
    if "kp_xy" not in arr:
        raise ValueError("policy 1 learns from keypoint labels, and a round's dataset has steps without them")
    return arr["grid"], arr["aux"], N.keypoint_targets(arr["kp_xy"], arr["kp_visible"])


def run(seeds_by_round: list[list[int]], collect, cfg: DaggerConfig, out: Path, ledger: SR.Ledger, run_id: str,
        answered_by: str | None = None, model=None, log=print, *, registry: Path | None, mode: str = "run") -> Result:
    """The loop in the module docstring; writes round_NN/ datasets, round_NN.onnx and dagger.json under `out`, and one
    registry line per round to `registry` (required; None only with mode "smoke" or "test")."""
    if cfg.policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}, got {cfg.policy!r}")
    kind = getattr(collect, "policy_kind", "policy2")
    if kind != cfg.policy:
        raise ValueError(f"the collector runs {kind}'s student, the config trains {cfg.policy}")
    out = Path(out)
    if not seeds_by_round:
        raise ValueError("no rounds")
    registry = _check_sink(registry, mode, ledger, run_id, out, min(len(seeds_by_round), cfg.max_rounds))
    for seeds in seeds_by_round:  # every seed is checked before anything runs
        for s in seeds:
            D.check_seed(s)
    flat = [s for r in seeds_by_round for s in r]
    if len(set(flat)) != len(flat):
        raise ValueError("a seed appears in two rounds (each round draws new starts)")
    ledger.may_start(answered_by)
    fields = record_fields() if registry is not None else {}
    out.mkdir(parents=True, exist_ok=True)
    model = model or new_model(cfg)
    res = Result()
    datasets: list[D.Dataset] = []
    best = -math.inf
    stale = 0
    onnx: bytes | None = None
    for i, seeds in enumerate(seeds_by_round[: cfg.max_rounds]):
        beta = cfg.beta_at(i)
        if beta < 1.0 and onnx is None:
            raise RuntimeError("a student round before any student was trained")
        start, t0 = dt.datetime.now(), time.perf_counter()
        power = {"start": _power()} if registry is not None else None
        specs = [EpisodeSpec(int(s), cfg.env, cfg.noise, cfg.material, beta, i) for s in seeds]
        eps = collect(specs, onnx if beta < 1.0 else None)
        kind = "expert" if beta >= 1.0 else "dagger"
        rid = f"{run_id}-r{i:02d}"
        rule = SR.RuleRun(kind, rid)
        verdicts = [rule.add(ep.record) for ep in eps]  # the rule on every episode that ran, before anything is written
        blk = rule.end_chunk(ledger, rid)
        ledger = _ledger_after(ledger, blk)
        succ = [bool((ep.record.get("metric") or {}).get("success")) for ep in eps]
        kept_succ = [ok for ok, v in zip(succ, verdicts) if v.clean]
        rate = float(np.mean(succ)) if succ else 0.0
        kept_rate = float(np.mean(kept_succ)) if kept_succ else None
        rdir = out / f"round_{i:02d}"
        aborted = None
        try:
            w = D.DatasetWriter(rdir, f"{run_id} round {i} (beta {beta})",
                                {"run_id": run_id, "round": i, "beta": beta, "config": cfg.to_dict()})
            with (rdir / "records.jsonl").open("w") as rf:  # every episode's whole record, kept or not
                for ep in eps:
                    v = w.add_episode(ep.record, ep.samples, {"actors": ep.record.get("actors")})
                    rf.write(json.dumps(D._plain({**ep.record, "verdict": v.to_dict()}), default=float) + "\n")
            info = w.close()
        except BaseException as e:
            aborted = f"{type(e).__name__}: {e}"[:300]
            raise
        finally:  # the round's block reaches rule.json and the registry whatever happened to its dataset
            rdir.mkdir(parents=True, exist_ok=True)
            (rdir / "rule.json").write_text(json.dumps(blk, indent=1) + "\n")
            if registry is not None:
                power["end"] = _power()
                _append_round_line(registry, run_id=run_id, i=i, beta=beta, seeds=seeds, blk=blk, cfg=cfg, mode=mode,
                                   fields=fields, start=start, wall_s=time.perf_counter() - t0, power=power, out=out,
                                   round_metrics={"episodes": len(eps), "kept": sum(v.clean for v in verdicts),
                                                  "success": rate, "success_kept": kept_rate},
                                   answered_by=answered_by, aborted=aborted)
        rnd = Round(i, beta, [int(s) for s in seeds], len(eps), info["episodes"], rate, kept_rate,
                    kept_rate if beta == 0.0 else None, blk)
        res.rounds.append(rnd)
        if blk["stop"]:
            res.stopped = f"decision 043's stop on {blk['on']} at round {i}"
            _save(out, res, cfg)
            where = f"registry line {rid}" if registry is not None else f"{rdir / 'rule.json'} ({mode}: no registry)"
            raise SR.StopAndAsk(f"{res.stopped}: {blk['run_so_far']} / {blk['cumulative']}; recorded in {where}; "
                                "ask Connor before going on")
        log(f"round {i}: beta {beta}, {len(eps)} episodes, {info['episodes']} kept, success {rate:.3f} "
            f"(kept: {'none' if kept_rate is None else f'{kept_rate:.3f}'})")
        if beta < 1.0:  # a round the student acted in measures the student trained before it, on its kept episodes
            if kept_rate is not None and kept_rate > best + cfg.min_gain:
                best, res.best_round, stale = kept_rate, i, 0
            else:
                stale += 1
        datasets.append(D.Dataset(out / f"round_{i:02d}"))
        if stale >= cfg.patience:
            res.stopped = f"success did not improve for {stale} round(s) (best {best:.3f} at round {res.best_round})"
            break
        if i == min(len(seeds_by_round), cfg.max_rounds) - 1:
            res.stopped = "rounds exhausted"
            break
        live = [d for d in datasets if len(d)]
        if not live:  # every episode so far left out by decision 043, below its stop: nothing to train a student on
            res.stopped = (f"nothing to train on after round {i}: decision 043 left out every episode so far "
                           f"({rnd.episodes - rnd.kept} of {rnd.episodes} in round {i}), below its stop")
            log(res.stopped)
            break
        arr = D.aggregate(live)
        if cfg.retrain == "scratch":
            model = new_model(cfg)
        grid, aux, targets = training_targets(arr, cfg.policy)
        h = T.fit(model, grid, aux, targets, cfg.train)
        rnd.train = {k: h[k] for k in ("device", "wall_s", "samples")} | {"loss_first": h["loss"][0],
                                                                         "loss_last": h["loss"][-1]}
        onnx = N.export_onnx(model, out / f"round_{i + 1:02d}.onnx")  # the student round i + 1 runs
        res.onnx_by_round[i + 1] = onnx
        rnd.onnx_sha256 = hashlib.sha256(onnx).hexdigest()
    _save(out, res, cfg)
    return res


def _save(out: Path, res: Result, cfg: DaggerConfig) -> None:
    (out / "dagger.json").write_text(json.dumps({"config": cfg.to_dict(), **res.to_dict()}, indent=1, default=str) + "\n")


# ---------------------------------------------------------------------------------------------------------------------
# Collection in worker processes (the real path)
# ---------------------------------------------------------------------------------------------------------------------

def student_policy(onnx: bytes, policy_kind: str):
    """The student a worker runs: policy 2's PickPlacePolicy, or policy 1's KeypointPolicy, on the ONNX bytes."""
    from training.student.policies import OnnxRunner, PickPlacePolicy, keypoints_fn

    if policy_kind == "policy2":
        return PickPlacePolicy(OnnxRunner(onnx))
    if policy_kind == "policy1":
        from training.student.keypoint_planner import KeypointPolicy

        return KeypointPolicy(keypoints_fn(OnnxRunner(onnx)))
    raise ValueError(f"policy must be one of {POLICIES}, got {policy_kind!r}")


def _worker(args) -> tuple[dict, list]:
    spec, onnx, policy_kind = args
    from training.student.rollout import seed_episode

    student = student_policy(onnx, policy_kind) if onnx is not None else None
    try:
        ep = seed_episode(spec, student)
        ep.record["error"] = None
        return ep.record, ep.samples
    except Exception as e:  # a crash is a result (kept, counted as unstable by decision 043)
        import traceback

        return {"seed": spec.seed, "spec": spec.__dict__, "ok": False, "error": f"{type(e).__name__}: {e}",
                "traceback": traceback.format_exc()[-4000:], "metric": {"success": False}}, []


def pool_collect(processes: int, policy_kind: str = "policy2"):
    """`collect` over worker processes (spawned; one task per worker process, so a renderer never outlives its episode),
    running `policy_kind`'s student in the student rounds."""
    from training.student.rollout import MAX_RENDER_PROCESSES

    if not 1 <= processes <= MAX_RENDER_PROCESSES:
        raise ValueError(f"1 to {MAX_RENDER_PROCESSES} processes (each simulates and renders: rollout.EPISODE_PEAK_MB)")
    if policy_kind not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}, got {policy_kind!r}")

    def collect(specs, onnx):
        import multiprocessing as mp

        from training.student.rollout import Episode

        ctx = mp.get_context("spawn")
        with ctx.Pool(min(processes, max(1, len(specs))), maxtasksperchild=1) as pool:
            got = pool.map(_worker, [(s, onnx, policy_kind) for s in specs], chunksize=1)
        return [Episode(r, s) for r, s in got]

    collect.policy_kind = policy_kind
    return collect
