"""Phase D's datasets: per-step expert rollouts (observation, the expert's action in spec 8's primitive, success, flags),
written in a documented format convertible to LeRobotDataset, with decision 043's exclusion built into the writer and
the reader, and training-range seeds only.

**Why not LeRobotDataset itself** (spec 8: "Save datasets in LeRobotDataset format if it costs little"). LeRobotDataset
v3.0 stores frames in Apache Parquet read through Hugging Face's `datasets` stack, camera frames as MP4, and metadata in
`meta/info.json`, `meta/stats.json`, `meta/tasks.parquet` and chunked Parquet under `meta/episodes/`; it ships in
`lerobot >= 0.4.0` (https://huggingface.co/docs/lerobot/lerobot-dataset-v3, fetched 2026-12-07). Writing it needs
Parquet (pyarrow) at least, and `lerobot` for its own writer: neither is in this repo's pinned environment
(pyproject.toml), and the student's input is a float32 height grid, not a camera image, so the MP4 path would not hold it
losslessly anyway. So the cost is not little, and this module writes its own format, documented below, and gives each
step as LeRobot's per-frame dict (`lerobot_frames`) for a converter that has `lerobot` installed.

**Format `bf-student-v1`** (one directory per dataset; every array sized by the grid, the arm count and the step limit):

    meta/info.json        format, grid spec, action codec (yaw bins), counts, the sources (runs) and the LeRobot mapping
    meta/episodes.jsonl   one line per KEPT episode: episode_index, seed, steps, success, the rule's verdict, source, file
    meta/excluded.jsonl   one line per episode LEFT OUT under decision 043 (flagged, unstable, non-finite or a runner
                          error), with the verdict; its steps are never written
    data/episode_NNNNNN.npz  per step t = 0 .. T-1 (T <= 13: up to 12 steps and the final "done" observation):
        grid (T, 2, ny, nx) float32 [mask, height m]; steps_taken (T,) int64; joints (T, 2, 7) float64 (left, right);
        the expert's label: label_done (T,), label_act (T, 2), label_pick_xy (T, 2, 2), label_place_xy (T, 2, 2),
        label_yaw (T, 2), label_mode (T, 2) (0 pinch, 1 scoop), label_lift (T, 2); the action that ran (the expert's in
        a demonstration, the student's or the expert's in a DAgger round): taken_* the same fields; actor (T,) int8
        (0 expert, 1 student).

**LeRobot mapping** (`lerobot_frames`; feature names from LeRobot's `lerobot/utils/constants.py`, fetched 2026-12-07:
DEFAULT_FEATURES `timestamp` float32, `frame_index`, `episode_index`, `index`, `task_index` int64; `observation.state`,
`action`, `next.done`): `observation.grid` (2, ny, nx) float32; `observation.state` the 14 joint values (left then right)
and the steps taken; `action` the label as 17 float32 (`ACTION_NAMES`); `next.done` True on an episode's last frame;
`timestamp` = frame_index (one observation per step, a step-level dataset: fps 1 by convention); task_index 0
("Tier-1 fold"). Stats, task table and Parquet layout are the converter's (LeRobot's own writer makes them).

**Seeds:** every episode's seed passes `training.seeds.training_seed` and lies outside Gate B's paired seeds 20000-21999,
when written and again when read: no held-out seed can enter a dataset or a training set built from one.

**Decision 043:** `DatasetWriter.add_episode` classifies the runner's record with `stretch_rule.classify` and writes the
steps only of a clean episode; `Dataset` refuses a directory whose kept episodes include one the rule excludes (a
hand-edited file), so a flagged, unstable or non-finite episode never reaches a behaviour-cloning set, a DAgger
aggregate or an export.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from real.depth.grid import DEFAULT_GRID
from real.loop.policy import LoopObservation
from training.expert.primitive import ARMS, MAX_STEPS, Action
from training.seeds import training_seed
from training.student import actions as A
from training.student import stretch_rule as SR

FORMAT = "bf-student-v1"
GATE_B_PAIRED = (20000, 22000)  # Gate B's paired seeds: never in a dataset (the expert's runs refuse them too)
MAX_FRAMES = MAX_STEPS + 1
LABEL_FIELDS = ("done", "act", "pick_xy", "place_xy", "yaw", "mode", "lift")
ACTOR = {"expert": 0, "student": 1}
ACTION_NAMES = ["done"] + [f"{arm}.{k}" for arm in ARMS for k in ("act", "pick_x", "pick_y", "yaw", "scoop", "place_x",
                                                                  "place_y", "lift")]
TASK = "Tier-1 fold"


class DatasetSeedError(ValueError):
    """A seed that may not enter a dataset."""


class ExcludedEpisodeError(ValueError):
    """A kept episode that decision 043's rule excludes."""


def check_seed(seed: object) -> int:
    """A dataset seed: training range (training_seed) and not one of Gate B's paired seeds."""
    try:
        s = training_seed(seed)
    except ValueError as e:
        raise DatasetSeedError(str(e)) from e
    if GATE_B_PAIRED[0] <= s < GATE_B_PAIRED[1]:
        raise DatasetSeedError(f"seed {s} is one of Gate B's paired seeds {GATE_B_PAIRED[0]}-{GATE_B_PAIRED[1] - 1}")
    return s


@dataclass
class Sample:
    """One step: what the policy saw, the expert's label, and the action that ran."""

    obs: LoopObservation
    label: Action
    taken: Action
    actor: str = "expert"


def _stack_actions(actions: list[Action], prefix: str) -> dict[str, np.ndarray]:
    enc = [A.encode(a) for a in actions]
    return {f"{prefix}_{k}": np.stack([np.asarray(getattr(e, k)) for e in enc]) for k in LABEL_FIELDS}


def episode_arrays(samples: list[Sample]) -> dict[str, np.ndarray]:
    if not 1 <= len(samples) <= MAX_FRAMES:
        raise ValueError(f"an episode has 1 to {MAX_FRAMES} observations, got {len(samples)}")
    grids = np.stack([np.asarray(s.obs.grid, np.float32) for s in samples])
    if grids.shape[1:] != (2, *DEFAULT_GRID.shape):
        raise ValueError(f"grids must be (2, {DEFAULT_GRID.shape}), got {grids.shape[1:]}")
    joints = np.stack([np.stack([np.asarray(s.obs.joints.get(a, np.full(7, np.nan)), np.float64) for a in ARMS])
                       for s in samples])
    out = {"grid": grids, "steps_taken": np.array([int(s.obs.step) for s in samples], np.int64), "joints": joints,
           "actor": np.array([ACTOR[s.actor] for s in samples], np.int8)}
    out.update(_stack_actions([s.label for s in samples], "label"))
    out.update(_stack_actions([s.taken for s in samples], "taken"))
    return out


class DatasetWriter:
    def __init__(self, root: Path, description: str, source: dict | None = None):
        self.root = Path(root)
        if self.root.exists() and any(self.root.iterdir()):
            raise FileExistsError(f"{self.root} exists and is not empty")
        (self.root / "meta").mkdir(parents=True, exist_ok=True)
        (self.root / "data").mkdir(exist_ok=True)
        self.description, self.source = description, source or {}
        self.kept = 0
        self.excluded = 0
        self.steps = 0
        self.counts = SR.Counts()
        self.closed = False

    def add_episode(self, record: dict, samples: list[Sample], meta: dict | None = None,
                    edges_at_or_over: int | None = None) -> SR.Verdict:
        """Write one episode's steps if decision 043's rule keeps it; returns the rule's verdict either way."""
        if self.closed:
            raise RuntimeError("the writer is closed")
        seed = check_seed(record.get("seed"))
        v = SR.classify(record, edges_at_or_over)
        self.counts.add(v)
        line = {"seed": seed, "verdict": v.to_dict(), "success": bool((record.get("metric") or {}).get("success")),
                "metric": _plain(record.get("metric") or {}), **({"meta": _plain(meta)} if meta else {})}
        if v.excluded:
            with (self.root / "meta" / "excluded.jsonl").open("a") as f:
                f.write(json.dumps({**line, "steps_left_out": len(samples)}) + "\n")
            self.excluded += 1
            return v
        arrs = episode_arrays(samples)
        name = f"data/episode_{self.kept:06d}.npz"
        np.savez_compressed(self.root / name, **arrs)
        with (self.root / "meta" / "episodes.jsonl").open("a") as f:
            f.write(json.dumps({"episode_index": self.kept, **line, "steps": len(samples), "file": name}) + "\n")
        self.kept += 1
        self.steps += len(samples)
        return v

    def close(self) -> dict:
        info = {"format": FORMAT, "description": self.description, "source": _plain(self.source),
                "grid": DEFAULT_GRID.to_dict(), "yaw_bins": A.YAW_BINS, "max_frames": MAX_FRAMES, "arms": list(ARMS),
                "episodes": self.kept, "steps": self.steps, "excluded_episodes": self.excluded,
                "rule": {"decision": "043", "counts": self.counts.to_dict()},
                "lerobot": {"features": lerobot_features(), "fps": 1, "task": TASK,
                            "source": "https://huggingface.co/docs/lerobot/lerobot-dataset-v3 and lerobot/utils/"
                                      "constants.py (fetched 2026-12-07)"}}
        (self.root / "meta" / "info.json").write_text(json.dumps(info, indent=1) + "\n")
        self.closed = True
        return info


def _plain(o):
    if isinstance(o, dict):
        return {str(k): _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def lerobot_features() -> dict:
    ny, nx = DEFAULT_GRID.shape
    return {"observation.grid": {"dtype": "float32", "shape": [2, ny, nx], "names": ["mask", "height_m"]},
            "observation.state": {"dtype": "float32", "shape": [15],
                                  "names": [f"{a}.q{i}" for a in ARMS for i in range(7)] + ["steps_taken"]},
            "action": {"dtype": "float32", "shape": [len(ACTION_NAMES)], "names": ACTION_NAMES},
            "next.done": {"dtype": "bool", "shape": [1], "names": None}}


class Dataset:
    """A written dataset, re-checked on read (seeds and decision 043's verdicts)."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.info = json.loads((self.root / "meta" / "info.json").read_text())
        if self.info.get("format") != FORMAT:
            raise ValueError(f"not a {FORMAT} dataset: {self.info.get('format')!r}")
        p = self.root / "meta" / "episodes.jsonl"
        self.episodes = [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()] if p.exists() else []
        for e in self.episodes:
            check_seed(e["seed"])
            if e["verdict"].get("excluded") or e["verdict"].get("flagged") or e["verdict"].get("unstable"):
                raise ExcludedEpisodeError(f"episode {e['episode_index']} (seed {e['seed']}) is excluded by decision 043")

    def episode(self, i: int) -> dict[str, np.ndarray]:
        with np.load(self.root / self.episodes[i]["file"]) as z:
            return {k: z[k] for k in z.files}

    def __len__(self) -> int:
        return sum(int(e["steps"]) for e in self.episodes)

    def training_arrays(self) -> dict[str, np.ndarray]:
        """Every kept step: grid, aux and the label's arrays, concatenated (small datasets; see steps_index for lazy)."""
        parts = [self.episode(i) for i in range(len(self.episodes))]
        out = {"grid": np.concatenate([p["grid"] for p in parts]),
               "aux": np.concatenate([np.stack([A.aux_features(int(s)) for s in p["steps_taken"]]) for p in parts])}
        for k in LABEL_FIELDS:
            out[f"label_{k}"] = np.concatenate([p[f"label_{k}"] for p in parts])
        out["seed"] = np.concatenate([np.full(len(p["grid"]), int(e["seed"]), np.int64)
                                      for p, e in zip(parts, self.episodes)])
        return out

    def labels(self, i: int) -> list[Action]:
        """Episode i's labels decoded back to Actions (exact points: pick_xy and place_xy are stored, not cells)."""
        z = self.episode(i)
        return [_action_from(z, "label", t) for t in range(len(z["grid"]))]

    def lerobot_frames(self):
        """Every kept step as LeRobot's per-frame dict (module docstring), in episode order."""
        index = 0
        for i, e in enumerate(self.episodes):
            z = self.episode(i)
            T = len(z["grid"])
            for t in range(T):
                state = np.r_[z["joints"][t].reshape(-1), float(z["steps_taken"][t])].astype(np.float32)
                yield {"observation.grid": z["grid"][t], "observation.state": state,
                       "action": action_vector(_action_from(z, "label", t)), "next.done": bool(t == T - 1),
                       "timestamp": np.float32(t), "frame_index": t, "episode_index": i, "index": index,
                       "task_index": 0, "task": TASK}
                index += 1


def _action_from(z: dict, prefix: str, t: int) -> Action:
    from training.expert.primitive import MODES, ArmAction, done

    if bool(z[f"{prefix}_done"][t]):
        return done("label: done")
    arms = {}
    for i, arm in enumerate(ARMS):
        if not z[f"{prefix}_act"][t][i]:
            arms[arm] = ArmAction()
            continue
        arms[arm] = ArmAction(True, tuple(float(v) for v in z[f"{prefix}_pick_xy"][t][i]), float(z[f"{prefix}_yaw"][t][i]),
                              MODES[int(z[f"{prefix}_mode"][t][i])], tuple(float(v) for v in z[f"{prefix}_place_xy"][t][i]),
                              float(z[f"{prefix}_lift"][t][i]))
    return Action(arms, label=prefix)


def action_vector(a: Action) -> np.ndarray:
    """An Action as LeRobot's `action` vector (ACTION_NAMES)."""
    e = A.encode(a)
    v = [e.done]
    for i in range(len(ARMS)):
        v += [e.act[i], e.pick_xy[i, 0], e.pick_xy[i, 1], e.yaw[i], float(e.mode[i]), e.place_xy[i, 0], e.place_xy[i, 1],
              e.lift[i]]
    return np.asarray(v, np.float32)


def aggregate(datasets: list[Dataset]) -> dict[str, np.ndarray]:
    """DAgger's aggregate: every kept step of every dataset (each re-checked on read)."""
    parts = [d.training_arrays() for d in datasets if len(d)]
    if not parts:
        raise ValueError("nothing to aggregate")
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
