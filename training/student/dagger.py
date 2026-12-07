"""Behaviour cloning and DAgger for policy 2 (spec 8: "trained by imitation plus DAgger"), with decision 043's rule on every
round, held-out seeds refused, and the student run in collection through its ONNX export.

DAgger (Ross, Gordon and Bagnell, "A Reduction of Imitation Learning and Structured Prediction to No-Regret Online
Learning", AISTATS 2011, https://arxiv.org/pdf/1011.0686, fetched 2026-12-07, Algorithm 3.1): at iteration i run
pi_i = beta_i pi* + (1 - beta_i) pi_hat_i, collect the visited states with the expert's actions, aggregate, train
pi_hat_{i+1} on the aggregate, and "Return best pi_hat_i on validation". The paper: "The simple, parameter-free version of
the algorithm described above is the special case beta_i = I(i = 1) for I the indicator function, which often performs
best in practice". That is the default schedule here (`beta = "indicator"`): round 0 is the expert's demonstrations
(behaviour cloning's data), every later round is the student alone with the expert labelling.

Rounds (`run`):
  round 0: expert episodes (beta 1) -> dataset -> train the student on it (behaviour cloning)
  round i >= 1: student episodes (beta_i) labelled by the expert -> dataset -> aggregate every round's -> retrain
  stop when the student's success over a round's episodes has not risen by more than `min_gain` over the best round
  for `patience` rounds ("until success stops improving"), or after `max_rounds`; return the best round's student.

Each round's success is the share of its episodes that pass spec 1 (the expert's scoring of the final state). Each round
is decision 043's own logical run ("a new DAgger round is a new run"): its rule block (`stretch_rule.RuleRun`, kind
"dagger"; round 0's kind is "expert") is computed when its episodes are in, against the ledger the caller gives plus
this run's earlier rounds; a stop raises `StopAndAsk` after the round's dataset and block are written, before any
training on it. Flagged, unstable and non-finite episodes never enter a round's dataset (dataset.DatasetWriter).

`collect(specs, onnx_bytes) -> [rollout.Episode]` runs the episodes: `pool_collect` (worker processes, each running
`rollout.seed_episode` with the student as `policies.PickPlacePolicy(OnnxRunner(onnx_bytes))`), or a fake in tests.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from training.student import dataset as D
from training.student import nets as N
from training.student import stretch_rule as SR
from training.student import train as T
from training.student.rollout import EpisodeSpec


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
    success: float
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


def run(seeds_by_round: list[list[int]], collect, cfg: DaggerConfig, out: Path, ledger: SR.Ledger, run_id: str,
        answered_by: str | None = None, model=None, log=print) -> Result:
    """The loop in the module docstring; writes round_NN/ datasets, round_NN.onnx and dagger.json under `out`."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if not seeds_by_round:
        raise ValueError("no rounds")
    for seeds in seeds_by_round:  # every seed is checked before anything runs
        for s in seeds:
            D.check_seed(s)
    flat = [s for r in seeds_by_round for s in r]
    if len(set(flat)) != len(flat):
        raise ValueError("a seed appears in two rounds (each round draws new starts)")
    ledger.may_start(answered_by)
    model = model or N.PickPlaceNet(cfg.width)
    res = Result()
    datasets: list[D.Dataset] = []
    best = -math.inf
    stale = 0
    onnx: bytes | None = None
    for i, seeds in enumerate(seeds_by_round[: cfg.max_rounds]):
        beta = cfg.beta_at(i)
        if beta < 1.0 and onnx is None:
            raise RuntimeError("a student round before any student was trained")
        specs = [EpisodeSpec(int(s), cfg.env, cfg.noise, cfg.material, beta, i) for s in seeds]
        eps = collect(specs, onnx if beta < 1.0 else None)
        kind = "expert" if beta >= 1.0 else "dagger"
        rule = SR.RuleRun(kind, f"{run_id}-r{i:02d}")
        w = D.DatasetWriter(out / f"round_{i:02d}", f"{run_id} round {i} (beta {beta})",
                            {"run_id": run_id, "round": i, "beta": beta, "config": cfg.to_dict()})
        for ep in eps:
            w.add_episode(ep.record, ep.samples, {"actors": ep.record.get("actors")})
            rule.add(ep.record)
        info = w.close()
        blk = rule.end_chunk(ledger, f"{run_id}-r{i:02d}")
        ledger = _ledger_after(ledger, blk)
        succ = [bool((ep.record.get("metric") or {}).get("success")) for ep in eps]
        rate = float(np.mean(succ)) if succ else 0.0
        rnd = Round(i, beta, [int(s) for s in seeds], len(eps), info["episodes"], rate, rate if beta == 0.0 else None, blk)
        res.rounds.append(rnd)
        (out / f"round_{i:02d}" / "rule.json").write_text(json.dumps(blk, indent=1) + "\n")
        if blk["stop"]:
            res.stopped = f"decision 043's stop on {blk['on']} at round {i}"
            _save(out, res, cfg)
            raise SR.StopAndAsk(f"{res.stopped}: {blk['run_so_far']} / {blk['cumulative']}; ask Connor before going on")
        log(f"round {i}: beta {beta}, {len(eps)} episodes, {info['episodes']} kept, success {rate:.3f}")
        if beta < 1.0:  # a round the student acted in measures the student trained before it
            if rate > best + cfg.min_gain:
                best, res.best_round, stale = rate, i, 0
            else:
                stale += 1
        datasets.append(D.Dataset(out / f"round_{i:02d}"))
        if stale >= cfg.patience:
            res.stopped = f"success did not improve for {stale} round(s) (best {best:.3f} at round {res.best_round})"
            break
        if i == min(len(seeds_by_round), cfg.max_rounds) - 1:
            res.stopped = "rounds exhausted"
            break
        arr = D.aggregate([d for d in datasets if len(d)])
        if cfg.retrain == "scratch":
            model = N.PickPlaceNet(cfg.width)
        h = T.fit(model, arr["grid"], arr["aux"], N.pickplace_targets(arr), cfg.train)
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

def _worker(args) -> tuple[dict, list]:
    spec, onnx = args
    from training.student.policies import OnnxRunner, PickPlacePolicy
    from training.student.rollout import seed_episode

    student = PickPlacePolicy(OnnxRunner(onnx)) if onnx is not None else None
    try:
        ep = seed_episode(spec, student)
        ep.record["error"] = None
        return ep.record, ep.samples
    except Exception as e:  # a crash is a result (kept, counted as unstable by decision 043)
        import traceback

        return {"seed": spec.seed, "spec": spec.__dict__, "ok": False, "error": f"{type(e).__name__}: {e}",
                "traceback": traceback.format_exc()[-4000:], "metric": {"success": False}}, []


def pool_collect(processes: int):
    """`collect` over worker processes (spawned; one task per worker process, so a renderer never outlives its episode)."""
    from training.student.rollout import MAX_RENDER_PROCESSES

    if not 1 <= processes <= MAX_RENDER_PROCESSES:
        raise ValueError(f"1 to {MAX_RENDER_PROCESSES} processes (each simulates and renders: rollout.EPISODE_PEAK_MB)")

    def collect(specs, onnx):
        import multiprocessing as mp

        from training.student.rollout import Episode

        ctx = mp.get_context("spawn")
        with ctx.Pool(min(processes, max(1, len(specs))), maxtasksperchild=1) as pool:
            got = pool.map(_worker, [(s, onnx) for s in specs], chunksize=1)
        return [Episode(r, s) for r, s in got]

    return collect
