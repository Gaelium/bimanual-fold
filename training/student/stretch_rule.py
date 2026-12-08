"""Decision 043's Phase D stretch flag, the exclusion from training and the 1% stop (Connor, 7 Dec 2026), built here.

Connor's rule: "Flag every Phase D episode (expert and DAgger) with any edge over 1.3x at rest, leave flagged ones out of
training, and stop if more than 1% get flagged." Decision 043 defines how it is read (each item below names its item
there); this module is the one implementation, called by every Phase D collection run (expert demonstrations, the
expert's development and gate runs, DAgger rounds) and by the dataset writers (training/student/dataset.py).

1. **The reading** is `gate_b.rest_worst(record)` (training/cloth/gate_b.py), on the runner's own record, at Gate B's
   three rest points: after the start settle (`rest_stretch`), after each step's settle (`steps[i]["rest_stretch"]`)
   and after the final settle (`final_rest_stretch`). Never `peak_stretch` (stretch during motion). Called, not copied.
2. **Flagged** when `gate_b.rest_worst(record) >= gate_b.GATE_B_STRETCH_AT_REST` (1.3; "over 1.3x" read at Gate B's own
   boundary). `first_point` names the first rest reading at or over the bar, by its field path.
3. **Which episodes:** runs of kind "expert" or "dagger" on the training cloth (`RuleRun`). The student's own
   evaluation episodes (S1, S2, T2, the ablations) are outside the rule: `RuleRun` refuses kind "evaluation".
4. **Excluded from every training set** when flagged, or **unstable**: `ok` False, `finite` False, `exploded` True, an
   `error`, any MuJoCo warning with a nonzero count, a missing or non-finite rest reading at a point that ran (the start
   settle; the settle of every step whose `ok` is True; the final settle when the episode's `ok` is True), or a record
   without these fields (a runner error). A step that never ran has no reading and is not a missing one; an episode
   that ends on an infeasible plan keeps `ok` True (decision 045) and is read as any other. Unstable episodes are kept
   apart from flagged ones (an episode can be both) and count toward the stop beside them.
5. **The stop:** on either denominator, the run so far (a chunked run: every chunk of the logical run that has ended,
   this one included) or cumulatively (every counted episode on this cloth since the rule was built, read from the
   registry's `stretch_rule` blocks), more than 1% of the episodes flagged or unstable, and at least 2 of them:
   `excluded >= 2 and 100 * excluded > episodes`. A chunk's own counts are reported and stop nothing. Checked at the end
   of every run and every chunk (`RuleRun.end_chunk`), before the next starts.
6. **"Stop" means** no new run, chunk or DAgger round of these kinds starts on this cloth: `Ledger.may_start` refuses
   while any registry block records a stop, unless an answer of Connor's is named (`answered_by`, recorded by the
   caller in the new run's line).

Also reported (decision 043, What would reverse it; not stops): a flagged episode with more than one edge at or over
1.3x at the flagged reading (`edges_at_or_over`, where the runner can count them), and every unstable episode
(`ask_again`). The student's episode loop (rollout.run_episode) records the executor's count at each rest point
(`rest_edges_at_or_over`, `steps[i].rest_edges_at_or_over`, `final_rest_edges_at_or_over`); `classify` reads it when
no count is passed in: the most at any rest reading at or over the bar (`recorded_edges`; the first point's included).

Runs made before this module existed (decisions 042 and 045) carry no `stretch_rule` block and are not counted.
"""

from __future__ import annotations

import json
import math
import numbers
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from training.cloth import gate_b, sweep

CLOTH = sweep.TRAINING_CLOTH  # decision 037; the waiver and the rule are for this cloth only (decision 043, Scope)
STRETCH_BAR = gate_b.GATE_B_STRETCH_AT_REST  # 1.3
STOP_MIN = 2  # decision 043 item 5's reading: a single flagged episode never stops by itself
COUNTED_KINDS = ("expert", "dagger")  # item 3
METRICS_KEY = "stretch_rule"  # the registry line's metrics block
REQUIRED = ("ok", "finite", "exploded", "warnings", "rest_stretch", "steps", "final_rest_stretch")


class StopAndAsk(RuntimeError):
    """Decision 043 item 6: a stop is recorded; no new run, chunk or DAgger round starts until Connor answers."""


def _finite(v) -> bool:
    """A reading gate_b's own reading takes (`gate_b._finite_max`: an int or a float, finite; numpy's float64 is a
    float). Anything else (a numpy float32, a bool, a string) is a missing reading, so it can never pass as clean while
    gate_b skips it."""
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _readable(record: dict) -> dict:
    """The record as gate_b.rest_worst can read it: malformed steps (not a list, or entries that are not mappings) are
    left out of the reading; `unstable_reasons` reports them as runner errors, so the episode is excluded either way."""
    steps = record.get("steps")
    if steps is None and "steps" not in record:
        return record
    ok = [s for s in steps if isinstance(s, dict)] if isinstance(steps, list) else []
    return {**record, "steps": ok}


@dataclass(frozen=True)
class Verdict:
    """One episode under the rule."""

    seed: int | None
    rest_worst: float
    flagged: bool
    first_point: str | None
    unstable: tuple[str, ...]
    edges_at_or_over: int | None = None

    @property
    def excluded(self) -> bool:
        return self.flagged or bool(self.unstable)

    @property
    def clean(self) -> bool:
        return not self.excluded

    @property
    def ask_again(self) -> list[str]:
        out = []
        if self.flagged and self.edges_at_or_over is not None and self.edges_at_or_over > 1:
            out.append(f"flagged with {self.edges_at_or_over} edges at or over {STRETCH_BAR}x")
        out += [f"unstable: {u}" for u in self.unstable]
        return out

    def to_dict(self) -> dict:
        return {"seed": self.seed, "rest_worst": None if math.isnan(self.rest_worst) else self.rest_worst,
                "flagged": self.flagged, "first_point": self.first_point, "unstable": list(self.unstable),
                "edges_at_or_over": self.edges_at_or_over, "excluded": self.excluded}


def _readings(record: dict) -> list[tuple[str, object]]:
    out: list[tuple[str, object]] = [("rest_stretch", record.get("rest_stretch"))]
    steps = record.get("steps")
    for i, s in enumerate(steps if isinstance(steps, list) else []):
        out.append((f"steps[{i}].rest_stretch", s.get("rest_stretch") if isinstance(s, dict) else None))
    out.append(("final_rest_stretch", record.get("final_rest_stretch")))
    return out


def unstable_reasons(record: dict) -> tuple[str, ...]:
    """Decision 043 item 4: why an episode is left out other than its stretch reading (empty: none)."""
    why: list[str] = []
    missing = [k for k in REQUIRED if k not in record]
    if missing:
        why.append(f"runner error: missing {', '.join(missing)}")
    if record.get("ok") is not True and "ok" in record:
        why.append("ok is False")
    if record.get("finite") is False:
        why.append("finite is False")
    if record.get("exploded"):
        why.append("exploded")
    if record.get("error"):
        why.append(f"error: {str(record.get('error'))[:200]}")
    warn = record.get("warnings") or {}
    if not isinstance(warn, dict):
        why.append("runner error: warnings is not a mapping")
    else:
        hit = sorted(k for k, v in warn.items() if v)
        if hit:
            why.append(f"MuJoCo warning: {', '.join(hit)}")
    steps = record.get("steps")
    if "steps" in record and not isinstance(steps, list):
        why.append("runner error: steps is not a list")
        steps = []
    if "rest_stretch" in record and not _finite(record.get("rest_stretch")):
        why.append("rest_stretch (start settle) missing or non-finite")
    for i, s in enumerate(steps or []):
        if not isinstance(s, dict) or "ok" not in s:
            why.append(f"runner error: steps[{i}] has no ok")
        elif s["ok"] is True and not _finite(s.get("rest_stretch")):
            why.append(f"steps[{i}].rest_stretch missing or non-finite")
    if record.get("ok") is True and "final_rest_stretch" in record and not _finite(record.get("final_rest_stretch")):
        why.append("final_rest_stretch missing or non-finite")
    return tuple(why)


EDGE_FIELDS = {"rest_stretch": "rest_edges_at_or_over", "final_rest_stretch": "final_rest_edges_at_or_over"}


def recorded_edges(record: dict) -> int | None:
    """The runner's own count of edges at or over the bar, the most at any rest reading at or over it (decision 043 item
    4's "at the flagged reading"; the first point's included), or None where the runner recorded none there."""
    found: list[int] = []

    def take(n) -> None:
        if isinstance(n, numbers.Integral) and not isinstance(n, bool):
            found.append(int(n))

    if _finite(record.get("rest_stretch")) and float(record["rest_stretch"]) >= STRETCH_BAR:
        take(record.get(EDGE_FIELDS["rest_stretch"]))
    steps = record.get("steps")
    for s in steps if isinstance(steps, list) else []:
        if isinstance(s, dict) and _finite(s.get("rest_stretch")) and float(s["rest_stretch"]) >= STRETCH_BAR:
            take(s.get(EDGE_FIELDS["rest_stretch"]))
    if _finite(record.get("final_rest_stretch")) and float(record["final_rest_stretch"]) >= STRETCH_BAR:
        take(record.get(EDGE_FIELDS["final_rest_stretch"]))
    return max(found) if found else None


def classify(record: dict, edges_at_or_over: int | None = None) -> Verdict:
    """The rule on one runner record (module docstring, items 1, 2 and 4). `edges_at_or_over`: a count passed in, else
    the runner's own at the flagged readings (`recorded_edges`)."""
    if not isinstance(record, dict):
        raise TypeError(f"a runner record is a dict, got {type(record).__name__}")
    rw = gate_b.rest_worst(_readable(record))
    flagged = bool(math.isfinite(rw) and rw >= STRETCH_BAR)
    first = None
    if flagged:
        first = next(p for p, v in _readings(record) if _finite(v) and float(v) >= STRETCH_BAR)
        if edges_at_or_over is None:
            edges_at_or_over = recorded_edges(record)
    seed = record.get("seed")
    return Verdict(int(seed) if isinstance(seed, numbers.Integral) and not isinstance(seed, bool) else None,
                   float(rw), flagged, first, unstable_reasons(record),
                   None if edges_at_or_over is None else int(edges_at_or_over))


def edges_at_or_over(positions: np.ndarray, edges: np.ndarray, rest_len: np.ndarray) -> int:
    """How many mesh edges are at or over the bar in one vertex state (`Episode.stretch()`'s ratio, per edge)."""
    x = np.asarray(positions, float)
    r = np.linalg.norm(x[edges[:, 0]] - x[edges[:, 1]], axis=1) / rest_len
    return int(np.count_nonzero(r >= STRETCH_BAR))


# ---------------------------------------------------------------------------------------------------------------------
# Counts and the stop
# ---------------------------------------------------------------------------------------------------------------------

@dataclass
class Counts:
    episodes: int = 0
    flagged: int = 0
    unstable: int = 0
    excluded: int = 0  # flagged or unstable: the stop's numerator
    flagged_seeds: list[int] = field(default_factory=list)
    unstable_seeds: list[int] = field(default_factory=list)

    def add(self, v: Verdict) -> "Counts":
        self.episodes += 1
        self.flagged += int(v.flagged)
        self.unstable += int(bool(v.unstable))
        self.excluded += int(v.excluded)
        if v.flagged and v.seed is not None:
            self.flagged_seeds.append(v.seed)
        if v.unstable and v.seed is not None:
            self.unstable_seeds.append(v.seed)
        return self

    def __add__(self, o: "Counts") -> "Counts":
        return Counts(self.episodes + o.episodes, self.flagged + o.flagged, self.unstable + o.unstable,
                      self.excluded + o.excluded, self.flagged_seeds + o.flagged_seeds,
                      self.unstable_seeds + o.unstable_seeds)

    def to_dict(self) -> dict:
        return {"episodes": self.episodes, "flagged": self.flagged, "unstable": self.unstable, "excluded": self.excluded,
                "flagged_seeds": sorted(self.flagged_seeds), "unstable_seeds": sorted(self.unstable_seeds)}

    @classmethod
    def from_dict(cls, d: dict) -> "Counts":
        return cls(int(d["episodes"]), int(d["flagged"]), int(d["unstable"]), int(d["excluded"]),
                   [int(s) for s in d.get("flagged_seeds", [])], [int(s) for s in d.get("unstable_seeds", [])])


def over_the_stop(c: Counts) -> bool:
    """More than 1% of the episodes flagged or unstable, and at least STOP_MIN of them (decision 043 item 5)."""
    return c.excluded >= STOP_MIN and 100 * c.excluded > c.episodes


@dataclass
class Check:
    chunk: Counts
    run_so_far: Counts
    cumulative: Counts
    stop: bool
    on: list[str]


def check(chunk: Counts, run_before: Counts, cumulative_before: Counts) -> Check:
    """The stop check at the end of a run or chunk: the chunk's counts (a report), the run so far and the cumulative
    count (each may stop)."""
    run, cum = run_before + chunk, cumulative_before + chunk
    on = [n for n, c in (("run", run), ("cumulative", cum)) if over_the_stop(c)]
    return Check(chunk, run, cum, bool(on), on)


# ---------------------------------------------------------------------------------------------------------------------
# The ledger (the registry's blocks) and a counted run
# ---------------------------------------------------------------------------------------------------------------------

@dataclass
class Ledger:
    cumulative: Counts
    by_run: dict[str, Counts]
    stopped_by: list[str]

    @classmethod
    def read(cls, registry: Path, cloth: str = CLOTH) -> "Ledger":
        cum, by_run, stopped, seen = Counts(), {}, [], set()
        path = Path(registry)
        lines = path.read_text().splitlines() if path.exists() else []
        for ln in lines:
            if not ln.strip():
                continue
            obj = json.loads(ln)
            blk = (obj.get("metrics") or {}).get(METRICS_KEY) if isinstance(obj.get("metrics"), dict) else None
            if not blk:
                continue
            rid = str(obj.get("run_id"))
            if rid in seen:
                raise ValueError(f"registry line {rid} appears twice with a {METRICS_KEY} block")
            seen.add(rid)
            if blk.get("kind") not in COUNTED_KINDS:
                raise ValueError(f"registry line {rid}: a {METRICS_KEY} block of kind {blk.get('kind')!r} (only "
                                 f"{COUNTED_KINDS} are counted; evaluation episodes are outside the rule)")
            if blk.get("cloth") != cloth:
                continue
            c = Counts.from_dict(blk["chunk"])
            cum = cum + c
            lr = str(blk.get("logical_run") or rid)
            by_run[lr] = by_run.get(lr, Counts()) + c
            if blk.get("stop"):
                stopped.append(rid)
        return cls(cum, by_run, stopped)

    def run_so_far(self, logical_run: str) -> Counts:
        return self.by_run.get(logical_run, Counts())

    def may_start(self, answered_by: str | None = None) -> None:
        if self.stopped_by and not answered_by:
            raise StopAndAsk(f"decision 043's 1% stop is recorded by {self.stopped_by}: no new expert or DAgger run, "
                             "chunk or round starts on this cloth until Connor answers (pass the record of his answer)")


class RuleRun:
    """The rule over one logical run (one run, or the chunks of one; a new DAgger round is a new run)."""

    def __init__(self, kind: str, logical_run: str, cloth: str = CLOTH):
        if kind not in COUNTED_KINDS:
            raise ValueError(f"decision 043 counts expert and DAgger episodes only ({COUNTED_KINDS}), not {kind!r}")
        if cloth != CLOTH:
            raise ValueError(f"the rule is for the training cloth {CLOTH} (decision 043, Scope), not {cloth!r}")
        self.kind, self.logical_run, self.cloth = kind, str(logical_run), cloth
        self.chunk = Counts()
        self.verdicts: list[Verdict] = []

    def add(self, record: dict, edges_at_or_over: int | None = None) -> Verdict:
        v = classify(record, edges_at_or_over)
        self.chunk.add(v)
        self.verdicts.append(v)
        return v

    def end_chunk(self, ledger: Ledger, chunk_run_id: str) -> dict:
        """The registry block of this chunk (or run): the three counts, the stop and why; the chunk starts over."""
        chk = check(self.chunk, ledger.run_so_far(self.logical_run), ledger.cumulative)
        blk = {"rule": "decision 043", "cloth": self.cloth, "kind": self.kind, "logical_run": self.logical_run,
               "chunk_run_id": chunk_run_id, "bar": STRETCH_BAR, "stop_min": STOP_MIN,
               "chunk": chk.chunk.to_dict(), "run_so_far": chk.run_so_far.to_dict(),
               "cumulative": chk.cumulative.to_dict(), "stop": chk.stop, "on": chk.on,
               "flagged": [v.to_dict() for v in self.verdicts if v.flagged],
               "unstable": [v.to_dict() for v in self.verdicts if v.unstable],
               "ask_again": [{"seed": v.seed, "why": v.ask_again} for v in self.verdicts if v.ask_again]}
        self.chunk = Counts()
        self.verdicts = []
        return blk
