"""Gate B parity on the flex training cloth: native headless against Simulo's flex-run (spec 6; decision 040).

Spec 6, Gate B: "Parity | Same seeds and actions: Simulo and headless outcomes agree on >= 90% of 50 episodes".
Connor's amendment 4 (4 Dec 2026, decision 036) keeps the check and asks for it to be measured now that the flex
training cloth runs in Simulo's worker (robot-sim decision 038, PR #60, merged into feat/bimanual-fold at de51b86).

    python -m training.eval.flex_parity run --stage training     # informational: training seeds 1000-1049
    python -m training.eval.flex_parity run --stage gate         # the frozen set gateB_parity, once per cloth
    python -m training.eval.flex_parity run --stage gate --candidate emp256_m0.5_2k_mu_mem256   # the training cloth
    python -m training.eval.flex_parity bench --source RUN_ID --side simulo --processes 4 --episodes 20   # its cloth

Set ROBOT_SIM_DIR to a robot-sim checkout at robot_sim.lock.json's commit (clean, `pnpm install --frozen-lockfile`
done). Run under the machine's heavy lock and memory guard: every stage starts up to `--processes` (<= 10) processes.

Protocol (frozen with this file before the gate run; docs/studies/flex-parity.md):
- **Episode.** The Tier-1 floating-gripper scripted fold on the accepted training cloth `emp256_m0.5_2k` (decision
  028's addendum; decision 036), exactly as robot-sim's `scripts/bimanual-flex/flex_scene.py` defines it: its bundle
  (`write_bundle`: bimanual-fold's `build_scene` exported as `floating.xml`) and its `episode` (bimanual-fold's
  `scripted_fold.run_episode`, FoldScript defaults, no grasp noise). flex_scene.py is imported from the robot-sim
  checkout, never copied.
- **Bundles.** Stage `training`: `flex_scene.py bundle --seed N` itself. Stage `gate`: the same writer
  (`flex_scene.write_bundle`) on the start `training.eval.heldout_sampler.heldout_garment` gives a frozen seed of
  `gateB_parity` (flex_scene.py's `bundle` refuses reserved seeds by design). Tests check that this path writes
  byte-identical bundles for training seeds 1000 and 1001. Material: decision 026's nominal values, as in every
  flex_scene.py bundle (decision 040).
- **Native** = `flex_scene.episode` on the bundle (MuJoCo 3.7.0), one process per episode. It writes the executed
  actions (`simulo-flex-actions/1`: each gripper's explicit pick, yaw and place), the final vertices and the
  step-boundary states. An observer on `AttachmentGrasp.close` records the vertex ids each grasp holds.
- **Simulo** = robot-sim's `flex-run` (Node, MuJoCo WASM, the worker's own `src/physics/flex` code) on the same
  bundle with the native episode's action list: the same seeds and actions. Explicit picks win over pick vertices
  in flex-run, so both sides pick, turn and place at the same points.
- **Outcome** = spec 1's success, scored by the same native scorer (`flex_scene.score`: training/eval/fold_metric.py)
  on each side's final vertices, with the side's own step count; a side whose episode did not run to its end (not
  `ok`) fails. Also reported per episode: each condition (IoU, area, on the table, steps), the final-state vertex
  distances, the distances at every step boundary, the held counts per step and whether both sides' grasps held the
  same vertices (Simulo's ids from tools/flex_parity/grasps.ts, a re-run of the same job whose final state must equal
  flex-run's byte for byte).
- **Gate number** = episodes whose native and Simulo outcomes agree, of the 50 `gateB_parity` seeds. Bar: 45/50 (spec
  6's 90%). Spec 3 stops the run if native and Simulo success rates differ by more than 10 points
  (`kickoff_stop`). A line decides the check only from clean trees at the pinned robot-sim commit, on exactly the
  set's 50 seeds, with every episode run on both sides.
- **Once.** The gate stage runs once; a re-run is allowed only after an infrastructure failure (a crash or a killed
  process), documented, never because of a result. The gate stage refuses to start when a gate run's registry line or
  run folder exists, unless `--rerun-after-infrastructure-failure '<what failed>'` is given; the line records it.
- **Descriptive, not the bar:** Cohen's kappa and the agreement expected by chance from the two success rates (most
  episodes fail on both sides, so raw agreement is high by chance alone), and whether flex-run executed exactly the
  native picks, yaws and places (`actions_max_abs_diff`, 0.0 when exact).

The cloth (decision 044, from robot-sim feat/bimanual-fold 7ef1a21, PR #63, where flex_scene.py writes both):
- `--candidate` chooses it and every line records it (`config.candidate_name`): `emp256_m0.5_2k` (the default,
  decision 040's cloth, whose run `20261205-130047-B-gate-parity` stays as it is) or the training cloth
  `emp256_m0.5_2k_mu_mem256` (Connor, 5 Dec 2026, decision 037). The protocol above is the same for both; each bundle
  names its cloth (`source.candidate`) and a run refuses a bundle of another.
- **Once per cloth.** Connor, 5 Dec 2026: "Gate B's parity result must come from this cloth. Reusing the
  gateB_parity seeds is fine; nothing is tuned on them." So the gate stage runs once per cloth: earlier gate runs are
  counted by the cloth their line or folder records (a run whose cloth cannot be read counts for every cloth), and a
  second run on the same cloth is refused as above.
- Run ids name the cloth: `-B-gate-parity` and `-B-flex-parity` for the default (decision 040's form), with
  `-friction` appended for the training cloth.
- Descriptive, recorded with each run: flex-run's memory (`ps` RSS of its process tree, sampled each second) and any
  system sleep or wake inside the run (`pmset -g log`): a timed run that spans a sleep has invalid clocks
  (`timing.timing_valid` false; the outcomes are unaffected).

Outputs per run: runs/<run_id>/ (run.json, bundles, native/, simulo/, grasps/, episodes.jsonl: one comparison per
seed, summary.json), copied to ../bimanual-fold-raw/runs/<run_id>/, and one registry line.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import importlib.util
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
CANDIDATE = "emp256_m0.5_2k"  # the default: decision 040's cloth (decision 028 addendum; decision 036)
TRAINING_CLOTH = "emp256_m0.5_2k_mu_mem256"  # Connor, 5 Dec 2026 (decision 037): the training cloth
CANDIDATES = (CANDIDATE, TRAINING_CLOTH)  # the cloths this harness measures (decision 044)
RUN_SLUG = {CANDIDATE: "", TRAINING_CLOTH: "-friction"}  # appended to the run id's slug
FLEX_SCENE_REL = "scripts/bimanual-flex/flex_scene.py"  # robot-sim, decision 038
FLEX_RUN_REL = "training/cloth-headless/dist/main.js"  # robot-sim `pnpm headless:build`
GATE_SET = "gateB_parity"  # experiments/heldout_seeds.json: "Gate B Simulo vs headless parity episodes."
TRAINING_SEEDS = (1000, 1050)  # decision 028's grid seeds; they pair with the fold-rate study (PR #26)
GATE_EPISODES = 50  # spec 6: "agree on >= 90% of 50 episodes"
GATE_BAR = 45  # 90% of 50
KICKOFF_POINTS = 10.0  # spec 3: stop and ask when native and Simulo success differ by more than 10 points
MAX_PROCESSES = 10  # the memory rule since 2 Dec 2026
GRASPS_TOOL = REPO_ROOT / "tools" / "flex_parity"
PHASES = ("start_settle", "left_side", "right_side", "hem_up", "final_settle")
SPLIT_MM = 10.0  # descriptive: the first step boundary where some vertex is more than 1 cm from the other side's


# ---------------------------------------------------------------------------
# robot-sim's flex_scene.py
# ---------------------------------------------------------------------------

def check_candidate(name: str) -> str:
    if name not in CANDIDATES:
        raise ValueError(f"cloth {name!r}: this harness measures {', '.join(CANDIDATES)}")
    return name


def run_id_suffix(stage: str, candidate: str) -> str:
    """`-B-gate-parity` / `-B-flex-parity` (decision 040's form) plus the cloth's slug."""
    return ("-B-gate-parity" if stage == "gate" else "-B-flex-parity") + RUN_SLUG[check_candidate(candidate)]


def bench_run_suffix(side: str, candidate: str) -> str:
    return f"-B-parity-bench-{side}" + RUN_SLUG[check_candidate(candidate)]


def flex_scene_path(rs_dir: Path) -> Path:
    return Path(rs_dir) / FLEX_SCENE_REL


def flex_scene_candidates(mod) -> tuple[str, ...]:
    """The cloths a flex_scene.py module writes: its CANDIDATES (robot-sim 7ef1a21 on), else its one CANDIDATE."""
    return tuple(getattr(mod, "CANDIDATES", (getattr(mod, "CANDIDATE", None),)))


def load_flex_scene(path: Path, candidate: str = CANDIDATE):
    """Import robot-sim's flex_scene.py from its checkout (it imports this repo's training code); it must write
    `candidate`."""
    spec = importlib.util.spec_from_file_location("flex_scene", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["flex_scene"] = mod
    spec.loader.exec_module(mod)
    if candidate not in flex_scene_candidates(mod):
        raise RuntimeError(f"{path} builds {flex_scene_candidates(mod)!r}, not {candidate!r}")
    return mod


def bundle_command(seed: int, out: Path | str, candidate: str | None = None) -> str:
    """The `source.command` flex_scene.py records for `bundle --seed N --out DIR [--candidate C]`.

    With `candidate` None this is the command without `--candidate`, which flex_scene.py accepts and records verbatim
    from its argv (decision 040's `test_bundle_kinds` pins that form). It only builds the string: it writes nothing and
    picks no cloth. Every bundle writer below names its cloth (`writer_candidate`), so a bundle is never written for a
    cloth this string leaves out (PR #35's review)."""
    return f"flex_scene.py bundle --seed {int(seed)} --out {out}" + (f" --candidate {candidate}" if candidate else "")


def training_bundle_kind(seed: int) -> dict:
    """flex_scene.py's `bundle --seed N` kind, verbatim (tests check the bytes against flex_scene.py's own bundle)."""
    return {"name": f"seed {int(seed)}", "garment": "randomize.sample_garment (decision 027), tucks included",
            "pose": "the seed's Tier-1 start (decision 020)", "material": "decision 026 nominal", "seed": int(seed)}


def heldout_bundle_kind(set_name: str, seed: int) -> dict:
    """flex_scene.py's `bundle` kind, for a frozen held-out seed drawn by the evaluation sampler."""
    return {"name": f"{set_name} seed {int(seed)}",
            "garment": "randomize.sample_garment (decision 027), tucks included, drawn by training.eval.heldout_sampler",
            "pose": "the seed's Tier-1 start (decision 020)", "material": "decision 026 nominal", "seed": int(seed),
            "heldOutSet": set_name}


# The bundle writers mirror flex_scene.py's `bundle` command, and each names its cloth: `candidate` has no default.
# (Until PR #31's post-approval review, 7 Dec 2026, a missing `candidate` fell back to flex_scene.py's own CANDIDATE.
# From robot-sim 7ef1a21 on that is the training cloth, while this harness's default is decision 040's, so decision
# 040's tests silently wrote the training cloth. `run` always named its cloth, so no recorded run changes.)

def writer_candidate(fsm, candidate: str) -> str:
    """`candidate`, checked: a cloth this harness measures and that the flex_scene.py module `fsm` writes."""
    c = check_candidate(candidate)
    if c not in flex_scene_candidates(fsm):
        raise RuntimeError(f"this flex_scene.py writes {flex_scene_candidates(fsm)!r}, not {c!r}")
    return c


def write_seed_bundle(fsm, out: Path, mesh, kind: dict, command: str, candidate: str) -> dict:
    """flex_scene.py's own bundle writer on `mesh` with the cloth's scene and script."""
    from training.cloth import sweep

    c = writer_candidate(fsm, candidate)
    cfg, script = sweep.candidate(c)
    if hasattr(fsm, "CANDIDATES"):  # robot-sim 7ef1a21 on: the writer names (and checks) the cloth
        return fsm.write_bundle(Path(out), mesh, cfg, script, kind, command, c)
    return fsm.write_bundle(Path(out), mesh, cfg, script, kind, command)


def write_heldout_bundle(fsm, set_name: str, seed: object, out: Path, candidate: str) -> dict:
    """A gate bundle: the evaluation sampler's start for a frozen seed of `set_name`, through flex_scene's writer."""
    from training.cloth import sweep
    from training.eval.heldout_sampler import heldout_garment, heldout_seed

    c = writer_candidate(fsm, candidate)
    s = heldout_seed(set_name, seed)  # raises before anything is built for any other seed
    mesh = heldout_garment(set_name, s, mesh_config=sweep.candidate_mesh(c))
    return write_seed_bundle(fsm, out, mesh, heldout_bundle_kind(set_name, s),
                             f"training.eval.flex_parity bundle --set {set_name} --seed {s} --out {out} --candidate {c}", c)


def write_training_bundle(fsm, seed: int, out: Path, candidate: str) -> dict:
    """flex_scene.py's own `bundle --seed N --out DIR [--candidate C]` (refuses reserved and Gate B seeds)."""
    c = writer_candidate(fsm, candidate)
    named = ["--candidate", c] if hasattr(fsm, "CANDIDATES") else []  # before 7ef1a21 the script wrote only `c`
    with contextlib.redirect_stdout(io.StringIO()):
        fsm.main(["bundle", "--seed", str(int(seed)), "--out", str(out)] + named)
    return json.loads((Path(out) / "flex-scene.json").read_text())


def bundle_candidate(bundle: Path) -> str:
    """The cloth a bundle's manifest names (`source.candidate`)."""
    return str(json.loads((Path(bundle) / "flex-scene.json").read_text())["source"]["candidate"])


def check_bundles(bundles: dict[int, Path], candidate: str) -> None:
    bad = {s: bundle_candidate(b) for s, b in bundles.items() if bundle_candidate(b) != candidate}
    if bad:
        raise SystemExit(f"bundles of another cloth than {candidate!r}: {bad}")


# ---------------------------------------------------------------------------
# One native episode (a child process)
# ---------------------------------------------------------------------------

def native_one(flex_scene: Path, bundle: Path, out: Path, candidate: str = CANDIDATE) -> dict:
    """flex_scene.episode on one bundle, with an observer recording each grasp's held vertex ids (grasps.json)."""
    from training.cloth import grasp as gmod

    if bundle_candidate(bundle) != candidate:
        raise SystemExit(f"{bundle} is {bundle_candidate(bundle)!r}, not {candidate!r}")
    fsm = load_flex_scene(flex_scene, candidate)
    orig = gmod.AttachmentGrasp.close
    closes: list[dict] = []

    def observed_close(self, name, *a, **k):
        att = orig(self, name, *a, **k)
        closes.append({"gripper": name, "time": float(self.scene.data.time), "held": [int(v) for v in att.vertices]})
        return att

    gmod.AttachmentGrasp.close = observed_close
    t0 = time.perf_counter()
    try:
        fsm.episode(Path(bundle), Path(out))
    finally:
        gmod.AttachmentGrasp.close = orig
    doc = {"closes": closes, "wall_s": time.perf_counter() - t0}
    (Path(out) / "grasps.json").write_text(json.dumps(doc) + "\n")
    return doc


# ---------------------------------------------------------------------------
# Running the sides
# ---------------------------------------------------------------------------

def check_processes(n: int) -> int:
    if not 1 <= int(n) <= MAX_PROCESSES:
        raise ValueError(f"processes must be 1 to {MAX_PROCESSES} (memory rule since 2 Dec 2026), got {n}")
    return int(n)


def _run(cmd: list[str], cwd: Path, log: Path, env: dict | None = None) -> tuple[int, float]:
    t0 = time.perf_counter()
    with log.open("w") as f:
        rc = subprocess.run(cmd, cwd=str(cwd), stdout=f, stderr=subprocess.STDOUT, env=env).returncode
    return rc, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Descriptive: flex-run's memory, system sleep during a timed run
# ---------------------------------------------------------------------------

def process_tree_rss(ps_text: str, root: int) -> dict[int, int]:
    """RSS (KiB) of `root` and each of its descendants, from `ps -A -o pid=,ppid=,rss=` output ({} if root is gone)."""
    parent, rss = {}, {}
    for ln in ps_text.splitlines():
        parts = ln.split()
        if len(parts) < 3:
            continue
        try:
            pid, ppid, kb = int(parts[0]), int(parts[1]), int(parts[2])
        except ValueError:
            continue
        parent[pid], rss[pid] = ppid, kb
    if root not in rss:
        return {}
    children: dict[int, list[int]] = {}
    for pid, ppid in parent.items():
        children.setdefault(ppid, []).append(pid)
    out, todo = {}, [root]
    while todo:
        p = todo.pop()
        if p in out:
            continue
        out[p] = rss[p]
        todo.extend(children.get(p, []))
    return out


class RssSampler:
    """Peak RSS of a process tree (flex-run's parent and its worker processes), from `ps` every `interval_s` seconds."""

    def __init__(self, root: int, interval_s: float = 1.0):
        self.root, self.interval_s = int(root), float(interval_s)
        self.peak_kib: dict[int, int] = {}
        self.peak_total_kib = 0
        self.samples = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def sample(self, ps_text: str) -> None:
        tree = process_tree_rss(ps_text, self.root)
        if not tree:
            return
        self.samples += 1
        for pid, kb in tree.items():
            self.peak_kib[pid] = max(self.peak_kib.get(pid, 0), kb)
        self.peak_total_kib = max(self.peak_total_kib, sum(tree.values()))

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                ps = subprocess.run(["ps", "-A", "-o", "pid=,ppid=,rss="], capture_output=True, text=True, timeout=30)
            except (OSError, subprocess.SubprocessError):
                continue
            self.sample(ps.stdout)

    def start(self) -> "RssSampler":
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=60)
        return self.summary()

    def summary(self) -> dict:
        kids = sorted(kb for pid, kb in self.peak_kib.items() if pid != self.root)
        mib = lambda kb: kb / 1024.0  # noqa: E731
        return {
            "samples": self.samples,
            "interval_s": self.interval_s,
            "processes_seen": len(self.peak_kib),
            "parent_peak_mib": mib(self.peak_kib[self.root]) if self.root in self.peak_kib else None,
            "child_peak_mib": ({"n": len(kids), "min": mib(kids[0]), "median": mib(float(np.median(kids))), "max": mib(kids[-1])}
                               if kids else None),
            "peak_total_mib": mib(self.peak_total_kib) if self.samples else None,
            "source": "ps -A -o pid=,ppid=,rss= (RSS, KiB), flex-run's process tree",
        }


def _run_sampled(cmd: list[str], cwd: Path, log: Path, env: dict | None = None) -> tuple[int, float, dict]:
    """_run with the process tree's RSS sampled each second."""
    t0 = time.perf_counter()
    with log.open("w") as f:
        p = subprocess.Popen(cmd, cwd=str(cwd), stdout=f, stderr=subprocess.STDOUT, env=env)
        sampler = RssSampler(p.pid).start()
        try:
            rc = p.wait()
        finally:
            mem = sampler.stop()
    return rc, time.perf_counter() - t0, mem


# the event column is padded with spaces and ends in a tab, so "Wake Requests" (scheduling notes) is not an event
PMSET_EVENT = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) [-+]\d{4} (Sleep|Wake|DarkWake) *\t")


def system_sleeps(start: dt.datetime, end: dt.datetime, log_text: str | None = None) -> list[str] | None:
    """System sleep and wake events between `start` and `end` (local time) from `pmset -g log`; None if unreadable.
    A timed run with any has invalid clocks (Connor's machine sleeps; simulation outcomes are unaffected)."""
    if log_text is None:
        try:
            log_text = subprocess.run(["pmset", "-g", "log"], capture_output=True, text=True, timeout=300).stdout
        except (OSError, subprocess.SubprocessError):
            return None
    out = []
    for ln in log_text.splitlines():
        m = PMSET_EVENT.match(ln)
        if m and start <= dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S") <= end:
            out.append(f"{m.group(1)} {m.group(2)}")
    return out


def clock_check(start: dt.datetime, end: dt.datetime) -> dict:
    ev = system_sleeps(start, end)
    return {"start": start.isoformat(timespec="seconds"), "end": end.isoformat(timespec="seconds"),
            "system_sleep_events": ev, "timing_valid": None if ev is None else not ev}


def _child_env() -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def write_bundles(rs: Path, stage: str, seeds: list[int], out: Path, processes: int,
                  candidate: str = CANDIDATE) -> dict[int, Path]:
    """One bundle per seed under out/bundles/<seed>/, written by child processes (at most `processes` at once)."""
    check_processes(processes)
    root = out / "bundles"
    root.mkdir(parents=True, exist_ok=True)
    logs = out / "logs"
    logs.mkdir(exist_ok=True)

    def one(s: int) -> tuple[int, int]:
        cmd = [sys.executable, "-m", "training.eval.flex_parity", "bundle-one", "--flex-scene", str(flex_scene_path(rs)),
               "--stage", stage, "--seed", str(s), "--out", str(root / str(s)), "--candidate", candidate]
        rc, _ = _run(cmd, REPO_ROOT, logs / f"bundle-{s}.log", _child_env())
        return s, rc

    with ThreadPoolExecutor(max_workers=processes) as ex:
        res = dict(ex.map(one, seeds))
    bad = [s for s, rc in res.items() if rc != 0]
    if bad:
        raise RuntimeError(f"bundle writer failed for seeds {bad} (logs in {logs})")
    return {s: root / str(s) for s in seeds}


def run_native(rs: Path, bundles: dict[int, Path], out: Path, processes: int,
               candidate: str = CANDIDATE) -> tuple[dict[int, dict], float]:
    """flex_scene.episode per bundle in child processes; returns per-seed {rc, wall_s} and the batch's wall time."""
    check_processes(processes)
    root = out / "native"
    root.mkdir(parents=True, exist_ok=True)
    logs = out / "logs"
    logs.mkdir(exist_ok=True)

    def one(item: tuple[int, Path]) -> tuple[int, dict]:
        s, b = item
        cmd = [sys.executable, "-m", "training.eval.flex_parity", "native-one", "--flex-scene", str(flex_scene_path(rs)),
               "--bundle", str(b), "--out", str(root / str(s)), "--candidate", candidate]
        rc, wall = _run(cmd, REPO_ROOT, logs / f"native-{s}.log", _child_env())
        return s, {"rc": rc, "wall_s": wall}

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=processes) as ex:
        res = dict(ex.map(one, sorted(bundles.items())))
    return res, time.perf_counter() - t0


def flex_run_jobs(bundles: dict[int, Path], native: Path, path: Path) -> list[dict]:
    """flex-run's jobs file: one floating job per seed, the native episode's action list."""
    jobs = [{"id": f"s{s}", "seed": int(s), "bundle": str(b), "mode": "floating",
             "actions": str(native / str(s) / "actions.json")} for s, b in sorted(bundles.items())]
    path.write_text("".join(json.dumps(j) + "\n" for j in jobs))
    return jobs


def run_simulo(rs: Path, bundles: dict[int, Path], native: Path, out: Path,
               processes: int) -> tuple[dict[int, dict], float, int, dict]:
    """robot-sim's flex-run over every seed on `processes` processes; returns its records by seed, wall time, exit code
    and its process tree's peak memory (RssSampler)."""
    check_processes(processes)
    jobs = out / "simulo-jobs.jsonl"
    flex_run_jobs(bundles, native, jobs)
    sim = out / "simulo"
    cmd = ["node", str(Path(rs) / FLEX_RUN_REL), "flex-run", "--jobs", str(jobs), "--out", str(sim),
           "--processes", str(processes)]
    (out / "logs").mkdir(exist_ok=True)
    rc, wall, mem = _run_sampled(cmd, Path(rs), out / "logs" / "flex-run.log")
    recs = {}
    p = sim / "episodes.jsonl"
    if p.exists():
        for ln in p.read_text().splitlines():
            if ln.strip():
                r = json.loads(ln)
                recs[int(r["seed"])] = r
    return recs, wall, rc, mem


def build_grasps_tool(rs: Path, out: Path) -> Path:
    """tools/flex_parity/grasps.ts built with the robot-sim checkout's vite; returns grasps.mjs."""
    tool = out / "grasps-tool"
    env = dict(os.environ, FLEX_PARITY_RS=str(rs), FLEX_PARITY_OUT=str(tool))
    (out / "logs").mkdir(parents=True, exist_ok=True)
    rc, _ = _run([str(Path(rs) / "node_modules" / ".bin" / "vite"), "build", "--config", str(GRASPS_TOOL / "vite.config.mjs")],
                 Path(rs), out / "logs" / "grasps-build.log", env)
    if rc != 0 or not (tool / "grasps.mjs").exists():
        raise RuntimeError(f"grasps tool build failed (log {out / 'logs' / 'grasps-build.log'})")
    return tool / "grasps.mjs"


def run_grasps(tool: Path, bundles: dict[int, Path], native: Path, out: Path, processes: int) -> dict[int, int]:
    """Simulo's held vertex ids per close: the grasp tool on each flex-run job (diagnostic)."""
    check_processes(processes)
    root = out / "grasps"
    root.mkdir(parents=True, exist_ok=True)

    def one(item: tuple[int, Path]) -> tuple[int, int]:
        s, b = item
        rc, _ = _run(["node", str(tool), str(b), str(native / str(s) / "actions.json"), str(root / str(s))], out,
                     out / "logs" / f"grasps-{s}.log")
        return s, rc

    with ThreadPoolExecutor(max_workers=processes) as ex:
        return dict(ex.map(one, sorted(bundles.items())))


def headless_build(rs: Path, out: Path) -> dict:
    """`pnpm headless:build` in the robot-sim checkout, so flex-run is the checked-out commit's; the dist's digest."""
    (out / "logs").mkdir(parents=True, exist_ok=True)
    rc, wall = _run(["pnpm", "headless:build"], Path(rs), out / "logs" / "headless-build.log")
    if rc != 0:
        raise RuntimeError(f"pnpm headless:build failed (log {out / 'logs' / 'headless-build.log'})")
    return {"dist_sha256": tree_digest(Path(rs) / "training" / "cloth-headless" / "dist"), "build_s": round(wall, 1)}


WASM_VERSION_JS = ("const m = await import(process.argv[1]); const mj = await m.default(); "
                   "console.log(JSON.stringify({engine: mj.mj_versionString()})); process.exit(0);")


def wasm_mujoco_version(rs: Path) -> dict:
    """The npm package flex-run loads (robot-sim's node_modules) and the MuJoCo engine version its WASM reports."""
    pkg = Path(rs) / "node_modules" / "@mujoco" / "mujoco"
    npm = json.loads((pkg / "package.json").read_text())["version"]
    r = subprocess.run(["node", "--input-type=module", "-e", WASM_VERSION_JS, str(pkg / "mujoco.js")],
                       capture_output=True, text=True, timeout=120)
    engine = None
    for ln in r.stdout.splitlines():
        if ln.startswith("{"):
            engine = json.loads(ln).get("engine")
    return {"npm": npm, "engine": engine}


def tree_digest(d: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(x for x in d.rglob("*") if x.is_file()):
        h.update(str(p.relative_to(d)).encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Scoring and comparing
# ---------------------------------------------------------------------------

def score_side(fsm, bundle: Path, final: Path, steps: int) -> dict:
    """flex_scene.score (fold_metric and layering) of one final state; its JSON print is swallowed."""
    with contextlib.redirect_stdout(io.StringIO()):
        return fsm.score(Path(bundle), Path(final), int(steps))


def native_boundaries(npz: Path) -> dict[str, np.ndarray]:
    z = np.load(npz, allow_pickle=False)
    return {str(p): np.asarray(z["positions"][i], dtype=np.float64) for i, p in enumerate(z["phases"])}


def simulo_boundaries(traj: Path, n: int) -> dict[str, np.ndarray]:
    import base64

    doc = json.loads(traj.read_text())
    if int(doc["nVertices"]) != n:
        raise ValueError(f"{traj}: {doc['nVertices']} vertices, the bundle has {n}")
    out = {}
    for f in doc["frames"]:
        ph = str(f["phase"])
        if ph.startswith("boundary:"):
            a = np.frombuffer(base64.b64decode(f["positions"]), dtype="<f4")
            out[ph.split(":", 1)[1]] = a.reshape(n, 3).astype(np.float64)
    return out


def vertex_distances_mm(a: np.ndarray, b: np.ndarray) -> dict:
    d = np.linalg.norm(np.asarray(a, float) - np.asarray(b, float), axis=1) * 1000.0
    return {"max_mm": float(d.max()), "mean_mm": float(d.mean()), "p95_mm": float(np.percentile(d, 95))}


def outcome(score: dict, ok: bool) -> dict:
    m = score["metric"]
    return {"success": bool(ok and m["success"]), "ok": bool(ok), "metric_success": bool(m["success"]),
            "iou": m.get("iou"), "iou_ok": m.get("iou_ok"), "area_ratio": m.get("area_ratio"), "area_ok": m.get("area_ok"),
            "on_table_ok": m.get("on_table_ok"), "vertices_off_table": m.get("vertices_off_table"),
            "steps": m.get("steps"), "steps_ok": m.get("steps_ok"), "layering": score["layering"].get("fraction")}


def held_by_step(steps: list[dict], key: str = "held") -> list[dict]:
    return [{g: int(v) for g, v in s.get(key, {}).items()} for s in steps]


def closes_by_step(closes: list[dict], held_counts: list[dict]) -> list[dict[str, list[int]]]:
    """Group close events into fold steps by the held counts' grippers (each step closes its grippers once, in order)."""
    out, k = [], 0
    for h in held_counts:
        step = {}
        for _ in h:
            if k < len(closes):
                c = closes[k]
                step[c["gripper"]] = sorted(int(v) for v in c["held"])
                k += 1
        out.append(step)
    return out


def compare_episode(fsm, seed: int, bundle: Path, nat_dir: Path, sim_rec: dict | None, sim_dir: Path,
                    grasp_dir: Path | None) -> dict:
    """One seed's comparison row."""
    man = json.loads((bundle / "flex-scene.json").read_text())
    n = int(man["garment"]["nVertices"])
    row: dict = {"seed": int(seed), "n_vertices": n, "kind": man["kind"]["name"], "candidate": man["source"]["candidate"]}
    garment = json.loads((bundle / "garment.json").read_text())
    row["tuck"] = (garment.get("meta") or {}).get("tuck")
    nrec = json.loads((nat_dir / "native-episode.json").read_text())
    nsteps = nrec["steps"]
    nscore = score_side(fsm, bundle, nat_dir / "final.f64", int(nrec["metric"]["steps"]))
    row["native"] = outcome(nscore, bool(nrec["ok"]))
    row["native_rescore_matches_record"] = all(
        (nrec["metric"].get(k) == nscore["metric"].get(k)) for k in nscore["metric"] if k != "success") and (
        bool(nrec["metric"]["success"]) == bool(nscore["metric"]["success"] and nrec["ok"]))
    row["native_record"] = {k: nrec.get(k) for k in ("ok", "finite", "exploded", "warnings", "sim_time_s", "wall_s", "build_s",
                                                    "rtf", "physics_steps", "rest_stretch_worst", "layering_max")}
    row["native_steps"] = [{"step": s["step"], "ok": s["ok"], "held": s.get("held", {}), "carry_s": s.get("carry_s"),
                            "physics_steps": s.get("physics_steps")} for s in nsteps]
    if sim_rec is None or "error" in sim_rec:
        row["simulo"] = None
        row["simulo_error"] = None if sim_rec is None else sim_rec.get("error")
        row["agree"] = None
        return row
    ssteps = sim_rec.get("steps", [])
    sscore = score_side(fsm, bundle, sim_dir / f"s{seed}" / "final.f64", len(ssteps))
    row["simulo"] = outcome(sscore, bool(sim_rec["ok"]))
    row["simulo_record"] = {k: sim_rec.get(k) for k in ("ok", "finite", "exploded", "warnings", "simTimeS", "wallS", "rtf",
                                                       "compileS", "restStretch", "finalRestStretch", "repairs", "framesDropped",
                                                       "arena")}
    row["simulo_record"]["physicsSteps"] = (sim_rec.get("stats") or {}).get("physicsSteps")
    row["simulo_steps"] = [{"step": s["step"], "ok": s["ok"], "held": s.get("held", {}), "carry_s": s.get("carryS")} for s in ssteps]
    row["agree"] = row["native"]["success"] == row["simulo"]["success"]
    # states
    xn = np.fromfile(nat_dir / "final.f64", dtype="<f8").reshape(n, 3)
    xs = np.fromfile(sim_dir / f"s{seed}" / "final.f64", dtype="<f8").reshape(n, 3)
    row["final_distance"] = vertex_distances_mm(xn, xs)
    nb = native_boundaries(nat_dir / "traj.npz")
    sb = simulo_boundaries(sim_dir / f"s{seed}" / "trajectory.json", n)
    row["boundary_distance"] = {p: vertex_distances_mm(nb[p], sb[p]) for p in PHASES if p in nb and p in sb}
    over = [p for p in PHASES if p in row["boundary_distance"] and row["boundary_distance"][p]["max_mm"] > SPLIT_MM]
    row["first_boundary_over_1cm"] = over[0] if over else None
    # grasps
    hn, hs = held_by_step(nsteps), held_by_step(ssteps)
    row["held_equal"] = [a == b for a, b in zip(hn, hs)]
    gn = json.loads((nat_dir / "grasps.json").read_text())["closes"]
    ids_n = closes_by_step(gn, hn)
    row["held_ids_native"] = ids_n
    if grasp_dir is not None and (grasp_dir / "grasps.json").exists():
        g = json.loads((grasp_dir / "grasps.json").read_text())
        ids_s = closes_by_step(g["closes"], hs)
        row["held_ids_simulo"] = ids_s
        row["held_ids_equal"] = [a == b for a, b in zip(ids_n, ids_s)]
        row["grasp_tool_final_identical"] = (grasp_dir / "final.f64").read_bytes() == (sim_dir / f"s{seed}" / "final.f64").read_bytes()
    else:
        row["held_ids_simulo"] = None
        row["held_ids_equal"] = None
        row["grasp_tool_final_identical"] = None
    diff = [i for i, e in enumerate(row["held_ids_equal"] or row["held_equal"]) if not e]
    row["first_grasp_split"] = PHASES[1 + diff[0]] if diff else None
    row["carry_s_diff"] = [abs(float(a["carry_s"]) - float(b["carry_s"])) if a.get("carry_s") is not None and b.get("carry_s") is not None
                           else None for a, b in zip(row["native_steps"], row["simulo_steps"])]
    actions = json.loads((nat_dir / "actions.json").read_text())["steps"]
    row["actions_max_abs_diff"] = actions_max_abs_diff(actions, [s.get("executed") or {} for s in ssteps])
    return row


def actions_max_abs_diff(native_steps: list[dict], executed: list[dict]) -> float | None:
    """Largest |difference| between the native episode's actions (pick, yaw, place per gripper) and what flex-run
    executed (its steps[].executed); None if the step or gripper sets differ. 0.0 means the same actions, exactly."""
    if len(native_steps) != len(executed):
        return None
    worst = 0.0
    for a, e in zip(native_steps, executed):
        if set(a["grippers"]) != set(e):
            return None
        for g, ga in a["grippers"].items():
            ge = e[g]
            vals = [(ga["pick"][0], ge["pick"][0]), (ga["pick"][1], ge["pick"][1]), (ga["yaw"], ge["yaw"]),
                    (ga["place"][0], ge["place"][0]), (ga["place"][1], ge["place"][1])]
            worst = max(worst, *(abs(float(x) - float(y)) for x, y in vals))
    return worst


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def exact_binomial_two_sided(k: int, n: int) -> float:
    """Two-sided exact binomial test at p = 0.5 (McNemar's exact test on the discordant pairs)."""
    if n == 0:
        return 1.0
    pmf = [math.comb(n, i) / 2 ** n for i in range(n + 1)]
    return float(min(1.0, sum(p for p in pmf if p <= pmf[k] * (1 + 1e-12))))


def chance_agreement(ns: int, ss: int, n: int) -> float | None:
    """The agreement expected by chance from the two success rates alone (independent sides); None if n = 0.

    Descriptive only: spec 6's bar is the raw agreement. When most episodes fail on both sides, raw agreement is high
    by chance alone; Cohen's kappa (`cohen_kappa`) says how much of it the paired outcomes add.
    """
    if n == 0:
        return None
    pn, ps = ns / n, ss / n
    return pn * ps + (1 - pn) * (1 - ps)


def cohen_kappa(agree: int, ns: int, ss: int, n: int) -> float | None:
    """Cohen's kappa of the paired outcomes; None where undefined (n = 0, or chance agreement 1: one outcome only)."""
    pe = chance_agreement(ns, ss, n)
    if pe is None or pe >= 1.0:
        return None
    return (agree / n - pe) / (1.0 - pe)


def summarize(rows: list[dict]) -> dict:
    both = [r for r in rows if r.get("simulo") is not None]
    n = len(both)
    ns = sum(r["native"]["success"] for r in both)
    ss = sum(r["simulo"]["success"] for r in both)
    agree = sum(bool(r["agree"]) for r in both)
    n_only = sum(r["native"]["success"] and not r["simulo"]["success"] for r in both)
    s_only = sum(r["simulo"]["success"] and not r["native"]["success"] for r in both)
    diff_pts = 100.0 * (ns - ss) / n if n else float("nan")

    def med(v):
        v = [x for x in v if x is not None]
        return float(np.median(v)) if v else None

    def steps_equal(key: str, i: int) -> int | None:
        vals = [r[key][i] for r in both if r.get(key) is not None and len(r[key]) > i]
        return int(sum(vals)) if vals else None

    first_split: dict[str, int] = {}
    first_over: dict[str, int] = {}
    for r in both:
        k = str(r["first_grasp_split"])
        first_split[k] = first_split.get(k, 0) + 1
        k = str(r.get("first_boundary_over_1cm"))
        first_over[k] = first_over.get(k, 0) + 1
    out = {
        "episodes": len(rows),
        "episodes_both_sides": n,
        "simulo_errors": len(rows) - n,
        "native_successes": int(ns),
        "simulo_successes": int(ss),
        "native_rate": ns / n if n else None,
        "simulo_rate": ss / n if n else None,
        "native_rate_wilson95": wilson(ns, n),
        "simulo_rate_wilson95": wilson(ss, n),
        "success_difference_points": diff_pts,
        "agree": int(agree),
        "agree_rate": agree / n if n else None,
        "agree_wilson95": wilson(agree, n),
        "agree_by_chance": chance_agreement(ns, ss, n),
        "cohen_kappa": cohen_kappa(agree, ns, ss, n),
        "both_succeed": int(sum(r["native"]["success"] and r["simulo"]["success"] for r in both)),
        "native_only_successes": int(n_only),
        "simulo_only_successes": int(s_only),
        "discordant_exact_p": exact_binomial_two_sided(min(n_only, s_only), n_only + s_only),
        "bar_agree": GATE_BAR,
        "parity_pass": bool(n == GATE_EPISODES and agree >= GATE_BAR),
        "kickoff_stop": bool(n and abs(diff_pts) > KICKOFF_POINTS),
        "kickoff_points": KICKOFF_POINTS,
        "native_ok": int(sum(r["native"]["ok"] for r in both)),
        "simulo_ok": int(sum(r["simulo"]["ok"] for r in both)),
        "native_fail_conditions": _fail_conditions([r["native"] for r in both]),
        "simulo_fail_conditions": _fail_conditions([r["simulo"] for r in both]),
        "iou_median": {"native": med([r["native"]["iou"] for r in both]), "simulo": med([r["simulo"]["iou"] for r in both])},
        "area_ratio_median": {"native": med([r["native"]["area_ratio"] for r in both]),
                              "simulo": med([r["simulo"]["area_ratio"] for r in both])},
        "iou_abs_diff_median": med([abs(r["native"]["iou"] - r["simulo"]["iou"]) for r in both
                                    if r["native"]["iou"] is not None and r["simulo"]["iou"] is not None]),
        "layering_final_mean": {"native": _mean([r["native"]["layering"] for r in both]),
                                "simulo": _mean([r["simulo"]["layering"] for r in both])},
        "final_distance_max_mm_median": med([r["final_distance"]["max_mm"] for r in both]),
        "final_distance_max_mm_max": max((r["final_distance"]["max_mm"] for r in both), default=None),
        "final_distance_mean_mm_median": med([r["final_distance"]["mean_mm"] for r in both]),
        "boundary_distance_max_mm_median": {p: med([r["boundary_distance"].get(p, {}).get("max_mm") for r in both]) for p in PHASES},
        "boundary_distance_mean_mm_median": {p: med([r["boundary_distance"].get(p, {}).get("mean_mm") for r in both]) for p in PHASES},
        "held_counts_equal_by_step": [steps_equal("held_equal", i) for i in range(3)],
        "held_ids_equal_by_step": [steps_equal("held_ids_equal", i) for i in range(3)],
        "held_counts_equal_all_steps": int(sum(all(r["held_equal"]) and len(r["held_equal"]) == 3 for r in both)),
        "first_grasp_split": first_split,
        "first_boundary_over_1cm": first_over,
        "native_rescore_mismatches": int(sum(not r["native_rescore_matches_record"] for r in rows)),
        "grasp_tool_final_mismatches": int(sum(r.get("grasp_tool_final_identical") is False for r in both)),
        "grasp_tool_missing": int(sum(r.get("grasp_tool_final_identical") is None for r in both)),
        "actions_not_replayed_exactly": int(sum(r.get("actions_max_abs_diff") != 0.0 for r in both)),
        "agree_by_tuck": _agree_by(both, lambda r: "tucked" if r.get("tuck") else "untucked"),
        **arena_summary(rows),
    }
    return out


CNSTRFULL = "mjWARN_CNSTRFULL"  # a step's constraints did not fit in the arena: MuJoCo dropped them all (decision 037)


def arena_summary(rows: list[dict]) -> dict:
    """Descriptive: episodes whose MuJoCo warnings include CNSTRFULL on each side, and Simulo's arena and its peak use
    (flex-run's `arena`, robot-sim 7ef1a21 on; None where the record lacks it)."""
    def has(rec: dict | None) -> bool:
        return bool(((rec or {}).get("warnings") or {}).get(CNSTRFULL))

    arenas = [(r.get("simulo_record") or {}).get("arena") for r in rows]
    arenas = [a for a in arenas if a]
    mib = 1024.0 * 1024.0
    return {
        "cnstrfull_episodes": {"native": int(sum(has(r.get("native_record")) for r in rows)),
                               "simulo": int(sum(has(r.get("simulo_record")) for r in rows if r.get("simulo") is not None))},
        "simulo_arena_mib": max((a["bytes"] / mib for a in arenas), default=None),
        "simulo_arena_peak_use_mib": ({"min": min(a["peakBytes"] for a in arenas) / mib,
                                       "max": max(a["peakBytes"] for a in arenas) / mib} if arenas else None),
    }


def _mean(v):
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def _fail_conditions(outs: list[dict]) -> dict:
    c = {"not_ok": 0, "iou": 0, "area": 0, "table": 0, "steps": 0}
    for o in outs:
        if o["success"]:
            continue
        if not o["ok"]:
            c["not_ok"] += 1
        c["iou"] += o["iou_ok"] is False
        c["area"] += o["area_ok"] is False
        c["table"] += o["on_table_ok"] is False
        c["steps"] += o["steps_ok"] is False
    return {k: int(v) for k, v in c.items()}


def _agree_by(rows: list[dict], key) -> dict:
    out: dict[str, dict] = {}
    for r in rows:
        g = out.setdefault(key(r), {"episodes": 0, "agree": 0, "native": 0, "simulo": 0})
        g["episodes"] += 1
        g["agree"] += bool(r["agree"])
        g["native"] += r["native"]["success"]
        g["simulo"] += r["simulo"]["success"]
    return {k: {kk: int(vv) for kk, vv in v.items()} for k, v in out.items()}


def timing(native: dict[int, dict], native_wall: float, sim: dict[int, dict], sim_wall: float, processes: int) -> dict:
    n_eps, s_eps = len(native), len(sim)
    rtf = [float(r["rtf"]) for r in sim.values() if r.get("rtf") is not None]
    comp = [float(r["compileS"]) for r in sim.values() if r.get("compileS") is not None]
    return {
        "processes": processes,
        "native_wall_s": round(native_wall, 1),
        "native_episodes": n_eps,
        "native_episodes_per_hour": 3600.0 * n_eps / native_wall if native_wall > 0 else None,
        "simulo_wall_s": round(sim_wall, 1),
        "simulo_episodes": s_eps,
        "simulo_episodes_per_hour": 3600.0 * s_eps / sim_wall if sim_wall > 0 else None,
        "simulo_rtf_per_process": {"mean": _mean(rtf), "min": min(rtf, default=None), "max": max(rtf, default=None)},
        "simulo_compile_s_mean": _mean(comp),
        "simulo_wall_s_per_episode_mean": _mean([float(r["wallS"]) + float(r.get("compileS") or 0) for r in sim.values()
                                                if r.get("wallS") is not None]),
    }


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def stage_seeds(stage: str) -> list[int]:
    if stage == "training":
        from training.seeds import training_seed

        return [training_seed(s) for s in range(*TRAINING_SEEDS)]
    if stage == "gate":
        from training.eval.heldout_sampler import heldout_seeds

        seeds = heldout_seeds(GATE_SET)
        if len(seeds) != GATE_EPISODES:
            raise RuntimeError(f"{GATE_SET} has {len(seeds)} seeds, spec 6 asks for {GATE_EPISODES}")
        return seeds
    raise ValueError(f"unknown stage {stage!r}")


def decides(stage: str, rec: dict, rows: list[dict], seeds: list[int]) -> tuple[str | None, str]:
    """The gate a run's line decides, and why (only the gate stage, from clean pinned trees, every episode both sides)."""
    if stage != "gate":
        return None, "nothing: training seeds (informational parity)"
    why = []
    if rec["dirty"]:
        why.append("a dirty tree")
    if not rec["robot_sim_matches_lock"]:
        why.append("robot-sim is not at the lock's commit")
    if sorted(r["seed"] for r in rows) != sorted(seeds) or len(seeds) != GATE_EPISODES:
        why.append("the episode set is not exactly gateB_parity's 50 seeds")
    if any(r.get("simulo") is None for r in rows):
        why.append("an episode has no Simulo outcome (an infrastructure failure: re-run allowed, documented)")
    if why:
        return None, "nothing: " + "; ".join(why)
    return "B-parity", "B-parity: spec 6's parity check under Connor's amendment 4"


GATE_RUN_SUFFIX = "-B-gate-parity"
# decision 040's suffix, then a cloth's slug (RUN_SLUG); nothing else ends a gate run's id
GATE_RUN_RE = re.compile(re.escape(GATE_RUN_SUFFIX) + "(" + "|".join(re.escape(v) for v in RUN_SLUG.values()) + ")$")


def is_gate_run_id(run_id: str) -> bool:
    return bool(GATE_RUN_RE.search(str(run_id)))


def _config_candidate(config) -> str | None:
    return config.get("candidate_name") if isinstance(config, dict) else None


def _folder_candidate(d: Path) -> str | None:
    """The cloth a run folder records: run.json (written first) or summary.json; None if neither says."""
    for name, key in (("run.json", lambda o: o.get("candidate")), ("summary.json", lambda o: _config_candidate(o.get("config")))):
        p = d / name
        if p.exists():
            try:
                c = key(json.loads(p.read_text()))
            except (ValueError, AttributeError):
                c = None
            if c:
                return str(c)
    return None


def earlier_gate_runs(registry: Path, run_roots: list[Path], candidate: str = CANDIDATE) -> list[str]:
    """Run ids of every earlier gate-stage run on `candidate`'s cloth: registry lines and run folders (a crashed run
    leaves its folder). Once per cloth (decision 044), Connor, 5 Dec 2026: "Gate B's parity result must come from this
    cloth. Reusing the gateB_parity seeds is fine; nothing is tuned on them." A line or folder that does not record its
    cloth counts for every cloth."""
    found = set()
    if registry.exists():
        for ln in registry.read_text().splitlines():
            if ln.strip():
                obj = json.loads(ln)
                rid = str(obj.get("run_id", ""))
                if is_gate_run_id(rid) and _config_candidate(obj.get("config")) in (None, candidate):
                    found.add(rid)
    for root in run_roots:
        if root.is_dir():
            found.update(p.name for p in root.iterdir() if p.is_dir() and is_gate_run_id(p.name)
                         and _folder_candidate(p) in (None, candidate))
    return sorted(found)


def start_run_dir(root: Path, run_id: str, stage: str, candidate: str) -> Path:
    """Create runs/<run_id>/ (refusing an existing one) and write run.json, naming the cloth, before anything else."""
    out = Path(root) / run_id
    out.mkdir(parents=True)
    (out / "run.json").write_text(json.dumps({"run_id": run_id, "stage": stage, "candidate": candidate}) + "\n")
    return out


def gate_rerun_check(earlier: list[str], reason: str | None) -> dict | None:
    """The gate stage runs once. A re-run needs a stated infrastructure failure (a crash or a killed process), which
    the new line records; it is never allowed because of a result (the reason is for the records, not checked)."""
    if earlier and not (reason and reason.strip()):
        raise SystemExit(f"{GATE_SET} already ran ({', '.join(earlier)}). Re-run only after an infrastructure failure "
                         "(a crash or a killed process), never because of a result: --rerun-after-infrastructure-failure "
                         "'<what failed>'")
    if reason and not earlier:
        raise SystemExit("--rerun-after-infrastructure-failure given, but no earlier gate run exists")
    return {"earlier_runs": earlier, "reason": reason.strip()} if earlier else None


def _raw_root() -> Path | None:
    from tools.robot_sim import _main_checkout_root

    main = _main_checkout_root(REPO_ROOT) or REPO_ROOT
    raw = main.parent / "bimanual-fold-raw"
    return raw if raw.exists() else None


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def cmd_run(args) -> int:
    from tools import robot_sim
    from training.cloth import sweep

    processes = check_processes(args.processes)
    candidate = check_candidate(args.candidate)
    rs = robot_sim.find_robot_sim(REPO_ROOT)
    rec = robot_sim.run_record_fields(REPO_ROOT)
    lock = robot_sim.load_lock(REPO_ROOT / "robot_sim.lock.json")
    if not args.no_record and (rec["dirty"] or not rec["robot_sim_matches_lock"]):
        raise SystemExit(f"a recorded run needs clean trees and robot-sim at the lock's commit: {rec}")
    if args.stage == "gate" and args.no_record:
        raise SystemExit("the gate stage always records its line (it runs once per cloth)")
    fs_path = flex_scene_path(rs)
    load_flex_scene(fs_path, candidate)  # refuses a robot-sim checkout whose flex_scene.py does not write the cloth
    rerun = None
    if args.stage == "gate":
        raw = _raw_root()
        rerun = gate_rerun_check(earlier_gate_runs(REPO_ROOT / "experiments" / "registry.jsonl",
                                                   [REPO_ROOT / "runs", *([raw / "runs"] if raw else [])], candidate),
                                 args.rerun_after_infrastructure_failure)
    elif args.rerun_after_infrastructure_failure:
        raise SystemExit("--rerun-after-infrastructure-failure is for the gate stage")
    seeds = stage_seeds(args.stage)
    if args.limit:
        if args.stage == "gate":
            raise SystemExit("the gate stage runs all of gateB_parity")
        seeds = seeds[: args.limit]
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + run_id_suffix(args.stage, candidate)
    out = start_run_dir(REPO_ROOT / "runs", run_id, args.stage, candidate)
    import mujoco

    cfg = {
        "stage": args.stage,
        "candidate": sweep.candidate_record(candidate),
        "candidate_name": candidate,
        "seeds": {"set": GATE_SET} if args.stage == "gate" else {"range": [seeds[0], seeds[-1] + 1]},
        "material": "decision 026 nominal (flex_scene.py bundles; decision 040)",
        "episode": "flex_scene.py episode: scripted_fold.run_episode, FoldScript defaults, no grasp noise, floating grippers",
        "simulo": "robot-sim flex-run (MuJoCo WASM, src/physics/flex), floating mode, the native episode's actions",
        "outcome": "spec 1 success by flex_scene.py score (training/eval/fold_metric.py) on each side's final vertices, and ok",
        "gate_bar_agree": GATE_BAR,
        "kickoff_points": KICKOFF_POINTS,
        "processes": processes,
        "flex_scene_sha256": hashlib.sha256(fs_path.read_bytes()).hexdigest(),
        "robot_sim_lock": lock["commit"],
        "mujoco_native": mujoco.__version__,
        "mujoco_wasm": wasm_mujoco_version(rs),
    }
    if rerun is not None:
        cfg["rerun_after_infrastructure_failure"] = rerun
    print(f"[{run_id}] {len(seeds)} seeds, stage {args.stage}, cloth {candidate}, {processes} processes", flush=True)
    power = {"start": sweep.power_state()}
    t_all = time.perf_counter()
    cfg["headless_build"] = headless_build(rs, out)
    tool = build_grasps_tool(rs, out)
    cfg["grasps_tool_sha256"] = hashlib.sha256(tool.read_bytes()).hexdigest()
    t0 = time.perf_counter()
    bundles = write_bundles(rs, args.stage, seeds, out, processes, candidate)
    check_bundles(bundles, candidate)
    bundle_s = time.perf_counter() - t0
    print(f"[{run_id}] bundles in {bundle_s:.0f} s", flush=True)
    clocks = {}
    t_nat = dt.datetime.now()
    nat, nat_wall = run_native(rs, bundles, out, processes, candidate)
    clocks["native"] = (t_nat, dt.datetime.now())
    print(f"[{run_id}] native in {nat_wall:.0f} s; failed: {[s for s, r in nat.items() if r['rc'] != 0]}", flush=True)
    if any(r["rc"] != 0 for r in nat.values()):
        raise SystemExit(f"native episodes failed to run: {[s for s, r in nat.items() if r['rc'] != 0]} (logs in {out / 'logs'})")
    t_sim = dt.datetime.now()
    sim, sim_wall, sim_rc, sim_mem = run_simulo(rs, bundles, out / "native", out, processes)
    clocks["simulo"] = (t_sim, dt.datetime.now())
    print(f"[{run_id}] flex-run in {sim_wall:.0f} s, exit {sim_rc}; memory {json.dumps(sim_mem)}", flush=True)
    g_rc = run_grasps(tool, bundles, out / "native", out, processes)
    print(f"[{run_id}] grasp tool: failed {[s for s, rc in g_rc.items() if rc != 0]}", flush=True)
    power["end"] = sweep.power_state()
    fsm = load_flex_scene(fs_path, candidate)
    rows = []
    for s in seeds:
        rows.append(compare_episode(fsm, s, bundles[s], out / "native" / str(s), sim.get(s), out / "simulo",
                                    out / "grasps" / str(s) if g_rc.get(s) == 0 else None))
    with (out / "episodes.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r, default=float, separators=(",", ":")) + "\n")
    summary = summarize(rows)
    summary["timing"] = timing(nat, nat_wall, {s: r for s, r in sim.items() if "error" not in r}, sim_wall, processes)
    summary["timing"]["bundles_s"] = round(bundle_s, 1)
    summary["timing"]["clock"] = {k: clock_check(a, b) for k, (a, b) in clocks.items()}
    summary["timing"]["timing_valid"] = all(c["timing_valid"] for c in summary["timing"]["clock"].values())
    summary["simulo_memory"] = sim_mem
    summary["flex_run_exit"] = sim_rc
    gate, why = decides(args.stage, rec, rows, stage_seeds(args.stage) if args.stage == "gate" else seeds)
    summary["decides"] = why
    wall = time.perf_counter() - t_all
    (out / "summary.json").write_text(json.dumps({"run_id": run_id, "config": cfg, "summary": summary, "wall_s": wall,
                                                  "power": power, **rec}, indent=1, default=float) + "\n")
    print(json.dumps({k: summary[k] for k in ("episodes_both_sides", "native_successes", "simulo_successes", "agree",
                                               "success_difference_points", "parity_pass", "kickoff_stop", "decides")},
                     default=float), flush=True)
    if summary["kickoff_stop"]:
        print(f"[{run_id}] STOP AND ASK (spec 3): native and Simulo success differ by "
              f"{summary['success_difference_points']:.1f} points (> {KICKOFF_POINTS})", flush=True)
    if args.no_record:
        return 0
    line = {
        "run_id": run_id,
        "date": now.isoformat(timespec="seconds"),
        "kind": "eval" if args.stage == "gate" else "study",
        "phase": "B",
        "gate": gate,
        **rec,
        "config_hash": config_hash(cfg),
        "config": cfg,
        "seeds": cfg["seeds"],
        "wall_time_s": round(wall, 1),
        "power": power,
        "metrics": summary,
        "logs": [f"runs/{run_id}/episodes.jsonl", f"runs/{run_id}/summary.json", f"../bimanual-fold-raw/runs/{run_id}/"],
        "media": [],
        "notes": (f"Gate B parity (spec 6; Connor's amendment 4; decision 040), {args.stage} stage, cloth {candidate}: "
                  f"native flex_scene.py episode (MuJoCo {mujoco.__version__}) against robot-sim flex-run (MuJoCo WASM) "
                  f"with the same bundles and actions, {len(seeds)} episodes on {processes} processes, nominal material, "
                  f"floating grippers. " + ("Decides B-parity." if gate else "Decides nothing.")),
    }
    with (REPO_ROOT / "experiments" / "registry.jsonl").open("a") as f:
        f.write(json.dumps(line, separators=(",", ":"), default=float) + "\n")
    raw = _raw_root()
    if raw is not None:
        shutil.copytree(out, raw / "runs" / run_id)
    print(f"wrote runs/{run_id}/, registry line {run_id}")
    return 0


def _source_dir(run_id: str) -> Path:
    for d in (REPO_ROOT / "runs" / run_id, *([_raw_root() / "runs" / run_id] if _raw_root() else [])):
        if (d / "summary.json").exists():
            return d
    raise SystemExit(f"run {run_id} not found under runs/ or ../bimanual-fold-raw/runs/")


def cmd_bench(args) -> int:
    """Throughput of one side on the first K episodes of an earlier training-stage run, on N processes."""
    from tools import robot_sim
    from training.cloth import sweep

    processes = check_processes(args.processes)
    src = _source_dir(args.source)
    src_summary = json.loads((src / "summary.json").read_text())
    if src_summary["config"]["stage"] != "training":
        raise SystemExit("bench re-runs training-stage episodes only (gate seeds run once)")
    candidate = check_candidate(src_summary["config"].get("candidate_name", CANDIDATE))
    seeds = sorted(int(p.name) for p in (src / "bundles").iterdir() if p.is_dir())[: args.episodes]
    bundles = {s: src / "bundles" / str(s) for s in seeds}
    check_bundles(bundles, candidate)
    rs = robot_sim.find_robot_sim(REPO_ROOT)
    rec = robot_sim.run_record_fields(REPO_ROOT)
    if not args.no_record and (rec["dirty"] or not rec["robot_sim_matches_lock"]):
        raise SystemExit(f"a recorded run needs clean trees and robot-sim at the lock's commit: {rec}")
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + bench_run_suffix(args.side, candidate)
    out = start_run_dir(REPO_ROOT / "runs", run_id, "bench", candidate)
    power = {"start": sweep.power_state()}
    cfg = {"source_run": args.source, "side": args.side, "processes": processes, "episodes": len(seeds),
           "seeds": {"range": [seeds[0], seeds[-1] + 1]}, "candidate_name": candidate}
    if args.side == "simulo":
        cfg["headless_build"] = headless_build(rs, out)
        t_start = dt.datetime.now()
        sim, wall, rc, mem = run_simulo(rs, bundles, src / "native", out, processes)
        t_end = dt.datetime.now()
        recs = [r for r in sim.values() if "error" not in r]
        same = sum((out / "simulo" / f"s{s}" / "final.f64").read_bytes() == (src / "simulo" / f"s{s}" / "final.f64").read_bytes()
                   for s in seeds if (out / "simulo" / f"s{s}" / "final.f64").exists())
        rtf = [float(r["rtf"]) for r in recs]
        metrics = {"episodes": len(recs), "wall_s": round(wall, 1), "episodes_per_hour": 3600.0 * len(recs) / wall,
                   "rtf_per_process": {"mean": _mean(rtf), "min": min(rtf, default=None), "max": max(rtf, default=None)},
                   "sim_time_s_total": sum(float(r["simTimeS"]) for r in recs),
                   "compile_s_mean": _mean([float(r["compileS"]) for r in recs]),
                   "final_identical_to_source": int(same), "exit": rc, "memory": mem}
    else:
        t_start = dt.datetime.now()
        nat, wall = run_native(rs, bundles, out, processes, candidate)
        t_end = dt.datetime.now()
        recs = [json.loads((out / "native" / str(s) / "native-episode.json").read_text()) for s in seeds
                if (out / "native" / str(s) / "native-episode.json").exists()]
        same = sum((out / "native" / str(s) / "final.f64").read_bytes() == (src / "native" / str(s) / "final.f64").read_bytes()
                   for s in seeds if (out / "native" / str(s) / "final.f64").exists())
        rtf = [float(r["rtf"]) for r in recs]
        metrics = {"episodes": len(recs), "wall_s": round(wall, 1), "episodes_per_hour": 3600.0 * len(recs) / wall,
                   "rtf_per_process": {"mean": _mean(rtf), "min": min(rtf, default=None), "max": max(rtf, default=None)},
                   "sim_time_s_total": sum(float(r["sim_time_s"]) for r in recs),
                   "build_s_mean": _mean([float(r["build_s"]) for r in recs]),
                   "final_identical_to_source": int(same), "failed": [s for s, r in nat.items() if r["rc"] != 0]}
    metrics["clock"] = clock_check(t_start, t_end)
    metrics["timing_valid"] = metrics["clock"]["timing_valid"]
    power["end"] = sweep.power_state()
    (out / "summary.json").write_text(json.dumps({"run_id": run_id, "config": cfg, "metrics": metrics, "power": power, **rec},
                                                 indent=1, default=float) + "\n")
    print(json.dumps(metrics, default=float), flush=True)
    if args.no_record:
        return 0
    line = {"run_id": run_id, "date": now.isoformat(timespec="seconds"), "kind": "bench", "phase": "B", "gate": None, **rec,
            "config_hash": config_hash(cfg), "config": cfg, "seeds": cfg["seeds"], "wall_time_s": round(wall, 1),
            "power": power, "metrics": metrics,
            "logs": [f"runs/{run_id}/summary.json", f"../bimanual-fold-raw/runs/{run_id}/"], "media": [],
            "notes": (f"Gate B parity throughput (Connor's amendment 2), cloth {candidate}: {args.side} on {len(seeds)} "
                      f"episodes of {args.source} on {processes} processes. Decides nothing.")}
    with (REPO_ROOT / "experiments" / "registry.jsonl").open("a") as f:
        f.write(json.dumps(line, separators=(",", ":"), default=float) + "\n")
    raw = _raw_root()
    if raw is not None:
        shutil.copytree(out, raw / "runs" / run_id)
    print(f"wrote runs/{run_id}/, registry line {run_id}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    cloth = dict(choices=CANDIDATES, default=CANDIDATE,
                 help=f"the cloth (default {CANDIDATE}, decision 040's; {TRAINING_CLOTH} is the training cloth, decision 037)")
    a = sub.add_parser("run", help="bundles, native, Simulo, scores, the comparison and a registry line")
    a.add_argument("--stage", choices=("training", "gate"), required=True)
    a.add_argument("--candidate", **cloth)
    a.add_argument("--processes", type=int, default=MAX_PROCESSES)
    a.add_argument("--limit", type=int, default=None, help="training stage: only the first N seeds (debugging)")
    a.add_argument("--no-record", action="store_true", help="no registry line (training stage only)")
    a.add_argument("--rerun-after-infrastructure-failure", metavar="WHAT_FAILED", default=None,
                   help="gate stage only: re-run after a crash or a killed process (recorded); never because of a result")
    a = sub.add_parser("bench", help="one side's throughput on an earlier training-stage run's episodes (its cloth)")
    a.add_argument("--source", required=True)
    a.add_argument("--side", choices=("native", "simulo"), required=True)
    a.add_argument("--processes", type=int, required=True)
    a.add_argument("--episodes", type=int, required=True)
    a.add_argument("--no-record", action="store_true")
    a = sub.add_parser("bundle-one", help=argparse.SUPPRESS)
    a.add_argument("--flex-scene", type=Path, required=True)
    a.add_argument("--stage", choices=("training", "gate"), required=True)
    a.add_argument("--seed", type=int, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--candidate", **cloth)
    a = sub.add_parser("native-one", help=argparse.SUPPRESS)
    a.add_argument("--flex-scene", type=Path, required=True)
    a.add_argument("--bundle", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--candidate", **cloth)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "run":
        return cmd_run(args)
    if args.cmd == "bench":
        return cmd_bench(args)
    if args.cmd == "bundle-one":
        fsm = load_flex_scene(args.flex_scene, args.candidate)
        if args.stage == "gate":
            write_heldout_bundle(fsm, GATE_SET, args.seed, args.out, args.candidate)
        else:
            write_training_bundle(fsm, args.seed, args.out, args.candidate)
        return 0
    if args.cmd == "native-one":
        native_one(args.flex_scene, args.bundle, args.out, args.candidate)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
