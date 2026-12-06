"""The recorded fixture of Gate B's 3 Dec reading inputs (tests/test_gate_b_rescore.py).

    python -m tools.gate_b_rescore_fixture   # writes tests/fixtures/gate_b_3dec_inputs.json.gz from the raw runs

Run `20261203-164950-B-gate-score` read the 2,000 episode records of runs `20261203-094338-B-gate-fold` and
`20261203-120606-B-gate-stress` and their trajectory logs (186 MB under ../bimanual-fold-raw/runs/). The fixture keeps
of each record only the fields `gate_b.readings` and `gate_b.episode_set` read, and of each trajectory log only its
off-table count at every logged step boundary (`gate_b.off_table_mask`, the only thing `off_table_record` takes from
it). `CountedLogs` gives `readings` stand-in logs with exactly those counts, sized by the counts, so the fixture
re-scores to the same readings without the raw logs. tests/test_gate_b_rescore.py checks the fixture against the raw
runs where they exist.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.cloth import gate_b as gb  # noqa: E402
from training.cloth import scripted_fold as sf  # noqa: E402
from training.cloth import sweep  # noqa: E402

SCORE_RUN = "20261203-164950-B-gate-score"
SOURCE_RUNS = ("20261203-094338-B-gate-fold", "20261203-120606-B-gate-stress")
THROUGHPUT_RUN = "20261203-141839-B-gate-throughput"
FIXTURE = REPO_ROOT / "tests" / "fixtures" / "gate_b_3dec_inputs.json.gz"
RECORD_FIELDS = ("seed", "kind", "ok", "finite", "exploded", "warnings", "error", "n_vertices", "peak_stretch",
                 "max_speed_m_s", "rest_stretch", "final_rest_stretch")
STEP_FIELDS = ("step", "ok", "rest_stretch", "lift_to")


def compact(r: dict) -> dict:
    """The fields of an episode record that the readings read (`readings`, `stable`, `rest_worst`, `fold_layering`,
    `off_table_record`, `is_fall`, `release_height_m`, `episode_set`)."""
    out = {k: r[k] for k in RECORD_FIELDS if k in r}
    if "metric" in r:
        out["metric"] = {k: r["metric"][k] for k in ("vertices_off_table",) if k in r["metric"]}
    steps = []
    for st in r.get("steps") or []:
        c = {k: st[k] for k in STEP_FIELDS if k in st}
        if "layering" in st:
            c["layering"] = {"fraction": st["layering"]["fraction"]}
        steps.append(c)
    if "steps" in r:
        out["steps"] = steps
    return out


def off_counts(positions: np.ndarray | None, bounds) -> list[int] | None:
    """A trajectory log's off-table count at each logged boundary (None: no log)."""
    if positions is None:
        return None
    return [int(gb.off_table_mask(p, bounds).sum()) for p in positions]


class CountedLogs:
    """Stand-in trajectory logs: seed -> positions with `counts[i]` vertices off the table at boundary i (one vertex 1 m
    below the table per count, the rest at the table's centre), sized by the largest count. `off_table_record` reads
    only these counts from a log, and the record's own n_vertices sets the outcome."""

    def __init__(self, counts: dict[int, list[int]]) -> None:
        self.counts = {int(k): v for k, v in counts.items()}

    def get(self, seed: int, default=None):
        c = self.counts.get(int(seed))
        if c is None:
            return default
        m = max([1, *c])
        x = np.zeros((len(c), m, 3), np.float32)
        for i, k in enumerate(c):
            x[i, :k, 2] = -1.0
        return x


def build(raw_runs: Path) -> dict:
    cfg0, _ = sweep.candidate(gb.GATE_CONFIG)
    bounds = gb.table_bounds(cfg0)
    recs, counts = [], {}
    for rid in SOURCE_RUNS:
        src = raw_runs / rid
        for line in (src / "episodes.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            recs.append(compact(r))
            f = src / "traj" / f"{int(r['seed'])}.npz"
            if f.exists():
                with np.load(f) as z:
                    counts[int(r["seed"])] = off_counts(z["positions"], bounds)
    return {"score_run": SCORE_RUN, "source_runs": list(SOURCE_RUNS), "candidate": gb.GATE_CONFIG,
            "table_bounds_m": list(bounds), "check_interval_s": cfg0.timestep * sf.STRETCH_EVERY,
            "records": recs, "off_table_counts": {str(k): v for k, v in sorted(counts.items())}}


def load(path: Path = FIXTURE) -> dict:
    with gzip.open(path, "rt") as f:
        return json.load(f)


def main() -> int:
    raw = sweep._raw_root()
    if raw is None:
        raise SystemExit("no ../bimanual-fold-raw/ beside the main checkout")
    data = build(raw / "runs")
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(FIXTURE, "wb", mtime=0) as f:
        f.write(json.dumps(data, separators=(",", ":")).encode())
    print(f"wrote {FIXTURE.relative_to(REPO_ROOT)}: {len(data['records'])} records, {FIXTURE.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
