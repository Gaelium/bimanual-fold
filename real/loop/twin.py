"""The sim twin of both arms in the real loop (spec 9 E4: "the sim arms follow commands as a twin, the mirror streams to
both real arms"; decision 046).

The twin is `models/rig-cloth/rig.xml` (decision 031's cloth-gripper arms on the rig, as Simulo composes the rig: its
position servos from the cloth profiles, 2 ms step), with no cloth: the arms' commands come from the executor's
checked plan, exactly as `training.executor.episode.FullArmEpisode` sets them (`ctrl = segment.at(t)` for both arms,
the jaw slide last), and before the jaw closes or opens the twin waits for the acting arms to arrive by the
executor's own rule (ARRIVE_VEL_RAD_S, ARRIVE_MIN_S, ARRIVE_MAX_S). The executor is not changed: the twin runs its
`StepPlan.segments`.

It runs in real time on its own thread: its simulated time is held to the wall clock (it steps until it has caught
up, and a starved thread catches up by stepping several physics steps; a lag of more than LAG_RESET_S re-anchors it
and is counted), and every 10 ms it hands both arms' joint positions (q7 per arm: six joints in radians and the jaw
slide in metres) to a sink: the Node runner's `simulationStore`, which robot-sim's mirror streams to both arms.

A program is a list of items: `Segment` (a planned segment), `Arrive(acting)`, `Hold(seconds)` and `Marker(name)`
(`marker_listeners` hear each marker as the twin reaches it). `run(program)` blocks until it ends, `abort()` stops it
or its deadline passes (the twin then holds its last command, and between programs it holds the last one's). An
abort is sticky: a program run after `abort()` does not start (its timeline is one aborted `not_started` entry) until
`clear_abort()`, so an abort that comes between the loop's last check and the program's start is not lost. The last
timeline entry of an aborted program carries `aborted` and `abort_reason` ("abort" or "deadline"); a program aborted
before any item started (its deadline passed on a dead or un-started thread) is one `not_started` entry, so an aborted
timeline is never empty. A program with a non-finite or malformed item (`item_problem`: a NaN waypoint would zero all
14 controls through MuJoCo's bad-control handling) is refused with ValueError before it starts (review round 3), and
an aborted program never advances. The joint log (the
twin's commanded and actual q at 50 Hz) is preallocated to `log_capacity` rows and stops filling when full.

The twin is simulator state: it goes out to the arms (the command path), never into the policy or the executor's
planning, which read the camera observation and the arms' joint readback (spec 3).
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import mujoco
import numpy as np

from tools import rig_model
from training.executor import motion as MO
from training.executor.episode import ARRIVE_MAX_S, ARRIVE_MIN_S, ARRIVE_VEL_RAD_S

SIDES = ("left", "right")
TWIN_XML = rig_model.MODELS_DIR / "rig-cloth" / "rig.xml"
SEND_PERIOD_S = 0.010
LOG_EVERY = 2  # log every second pose sent: 50 Hz
LAG_RESET_S = 0.25
LOG_CAPACITY = 45_000  # 15 min at 50 Hz: a 12-step trial with observes fits (spec 1's step limit bounds it)


@dataclass(frozen=True)
class Arrive:
    acting: tuple[str, ...]

    def __init__(self, acting):
        object.__setattr__(self, "acting", tuple(acting))


@dataclass(frozen=True)
class Hold:
    seconds: float


@dataclass(frozen=True)
class Marker:
    name: str


def _finite_nonneg(x) -> bool:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return False
    return math.isfinite(v) and v >= 0.0


def item_problem(item) -> str | None:
    """Why the twin must not run a program item, or None (review round 3). A segment needs a finite duration >= 0 and,
    for both arms, an (n >= 1, 7) array of finite waypoints: a NaN reaching `data.ctrl` makes MuJoCo's bad-control
    handling zero all 14 controls on every step, so both arms would swing toward the all-zero pose, and a NaN duration
    or hold made run() spin with the program set (`Condition.wait` with a NaN timeout does not block, since `nan > 0`
    is false, and the item never finishes). A hold needs a finite time >= 0; an arrive names only the two arms."""
    if isinstance(item, MO.Segment):
        if not _finite_nonneg(item.duration):
            return f"segment '{item.name}': duration {item.duration!r} is not a finite time >= 0"
        q = item.q if isinstance(item.q, dict) else {}
        for s in SIDES:
            if s not in q:
                return f"segment '{item.name}': no waypoints for the {s} arm"
            try:
                w = np.asarray(q[s], float)
            except (TypeError, ValueError):
                return f"segment '{item.name}': the {s} arm's waypoints are not numbers"
            if w.ndim != 2 or w.shape[0] < 1 or w.shape[1] != 7:
                return f"segment '{item.name}': the {s} arm's waypoints have shape {w.shape}, not (n >= 1, 7)"
            if not np.isfinite(w).all():
                return f"segment '{item.name}': the {s} arm's waypoints are not finite"
        return None
    if isinstance(item, Hold):
        return None if _finite_nonneg(item.seconds) else f"hold: {item.seconds!r} is not a finite time >= 0"
    if isinstance(item, Arrive):
        bad = [a for a in item.acting if a not in SIDES]
        return f"arrive: unknown arm(s) {bad}" if bad else None
    if isinstance(item, Marker):
        return None
    return f"not a twin item: {type(item).__name__}"


def program_problem(program: list) -> str | None:
    for item in program:
        if (p := item_problem(item)) is not None:
            return p
    return None


class Twin:
    def __init__(self, sink: Callable[[dict, float], None], *, model_path=TWIN_XML, log_capacity: int = LOG_CAPACITY):
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.key = rig_model.keyframe(m, "park")
        mujoco.mj_resetDataKeyframe(m, self.data, self.key)
        self.qadr = {s: rig_model.joint_qpos_adr(m, f"{s}_") for s in SIDES}
        self.act = {s: rig_model.actuator_ids(m, f"{s}_") for s in SIDES}
        self.dofadr = {s: np.array([m.jnt_dofadr[m.jnt_qposadr.tolist().index(int(a))] for a in self.qadr[s][:6]])
                       for s in SIDES}
        self.sink = sink
        self.marker_listeners: list[Callable[[dict], None]] = []  # called on the twin's thread: must not block
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._program: list | None = None
        self._item_start: float | None = None
        self._timeline: list[dict] = []
        self._abort = False
        self._markers: list[dict] = []
        self._prog_wall0 = 0.0
        self._prog_sim0 = 0.0
        self._stats = {"lag_resets": 0, "max_lag_s": 0.0, "sends": 0, "rtf_last_program": None,
                       "sim_s_last_program": None, "wall_s_last_program": None, "log_truncated": False}
        cap = int(log_capacity)
        self._log = {"t_mono": np.zeros(cap), "sim_t": np.zeros(cap), "q": np.zeros((cap, 14), np.float32),
                     "ctrl": np.zeros((cap, 14), np.float32)}
        self._n_log = 0

    # -- state ------------------------------------------------------------------------------------------------
    def park_q7(self) -> dict[str, np.ndarray]:
        k = self.model.key_qpos[self.key]
        return {s: k[self.qadr[s]].copy() for s in SIDES}

    def q7(self, side: str) -> np.ndarray:
        with self._lock:
            return self.data.qpos[self.qadr[side]].copy()

    def stats(self) -> dict:
        with self._lock:
            return dict(self._stats)

    def log_arrays(self) -> dict[str, np.ndarray]:
        with self._lock:
            n = self._n_log
            return {k: v[:n].copy() for k, v in self._log.items()}

    # -- thread -----------------------------------------------------------------------------------------------
    def start(self) -> None:
        if self._thread is None:
            self._wall0 = time.monotonic() - float(self.data.time)
            self._thread = threading.Thread(target=self._run, name="twin", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self.abort()
        if self._thread is not None:
            self._thread.join(5)
            self._thread = None

    def _pose(self) -> dict[str, list[float]]:
        return {s: [float(v) for v in self.data.qpos[self.qadr[s]]] for s in SIDES}

    def _run(self) -> None:
        m, d = self.model, self.data
        next_send = time.monotonic()
        sends = 0
        while not self._stop.is_set():
            now = time.monotonic()
            with self._cv:
                lag = (now - self._wall0) - d.time
                if lag > LAG_RESET_S:
                    self._stats["lag_resets"] += 1
                    self._wall0 = now - d.time
                    lag = 0.0
                self._stats["max_lag_s"] = max(self._stats["max_lag_s"], lag)
                while d.time < now - self._wall0:
                    self._apply(d.time)
                    mujoco.mj_step(m, d)
                pose = self._pose() if now >= next_send else None
                sim_t = float(d.time)
                if pose is not None:
                    sends += 1
                    self._stats["sends"] = sends
                    if sends % LOG_EVERY == 0:
                        self._log_row(now, sim_t)
            if pose is not None:
                next_send += SEND_PERIOD_S
                if next_send < now:
                    next_send = now + SEND_PERIOD_S
                try:
                    self.sink(pose, sim_t)
                except Exception:  # noqa: BLE001 - a closed sink must not kill the twin
                    pass
            time.sleep(0.001)

    def _log_row(self, now: float, sim_t: float) -> None:
        i = self._n_log
        if i >= len(self._log["t_mono"]):
            self._stats["log_truncated"] = True
            return
        self._log["t_mono"][i] = now
        self._log["sim_t"][i] = sim_t
        self._log["q"][i] = np.r_[self.data.qpos[self.qadr["left"]], self.data.qpos[self.qadr["right"]]]
        self._log["ctrl"][i] = np.r_[self.data.ctrl[self.act["left"]], self.data.ctrl[self.act["right"]]]
        self._n_log = i + 1

    # -- programs (called under the lock, in sim time) --------------------------------------------------------
    def _event(self, item, name: str, **extra) -> dict:
        e = {"name": name, "kind": type(item).__name__, "t_mono": time.monotonic(), "sim_t": float(self.data.time),
             **extra}
        return e

    def _apply(self, t: float) -> None:
        prog = self._program
        if not prog or self._abort:  # an aborted program never advances: the twin holds its last command
            return
        while prog:
            item = prog[0]
            if self._item_start is None:
                self._item_start = t
                self._timeline.append(self._event(item, getattr(item, "name", type(item).__name__.lower())))
                if isinstance(item, Marker):
                    self._markers.append(self._timeline[-1])
                    self._cv.notify_all()
                    for cb in list(self.marker_listeners):
                        try:
                            cb(dict(self._timeline[-1]))
                        except Exception:  # noqa: BLE001 - a listener never stops the twin
                            pass
            el = t - self._item_start
            fin = False
            if isinstance(item, MO.Segment):
                q = item.at(min(el, item.duration))
                for s in SIDES:
                    self.data.ctrl[self.act[s]] = q[s]
                fin = el >= item.duration
            elif isinstance(item, Arrive):
                dofs = np.concatenate([self.dofadr[s] for s in item.acting]) if item.acting else np.zeros(0, int)
                slow = not len(dofs) or float(np.abs(self.data.qvel[dofs]).max()) < ARRIVE_VEL_RAD_S
                fin = (el >= ARRIVE_MIN_S and slow) or el >= ARRIVE_MAX_S
            elif isinstance(item, Hold):
                fin = el >= item.seconds
            else:  # Marker
                fin = True
            if not fin:
                return
            ent = self._timeline[-1]
            ent.update(t_end_mono=time.monotonic(), sim_end=float(t), sim_s=float(t - self._item_start))
            prog.pop(0)
            self._item_start = None
            if not prog:
                self._program = None
                self._cv.notify_all()
                return

    def run(self, program: list, timeout_s: float | None = None) -> list[dict]:
        """Run a program to its end (or `abort()`, or its deadline); returns its timeline (one entry per item started).
        A sticky abort (module docstring) returns at once with one aborted `not_started` entry. A program with a
        non-finite or malformed item (`item_problem`), or a non-finite deadline, is refused with ValueError before any
        item starts (review round 3): no marker, no ctrl written; the twin holds its last command."""
        problem = program_problem(program)
        if problem is None and timeout_s is not None and not _finite_nonneg(timeout_s):
            problem = f"deadline {timeout_s!r} is not a finite time >= 0"
        if problem is not None:
            raise ValueError(f"twin: program refused before it started: {problem}")
        with self._cv:
            self._timeline = []
            self._markers = []
            self._item_start = None
            self._prog_wall0, self._prog_sim0 = time.monotonic(), float(self.data.time)
            reason = None
            try:
                if self._abort:
                    reason = "abort"
                    self._timeline.append({"name": "not_started", "kind": "Abort", "t_mono": time.monotonic(),
                                           "sim_t": float(self.data.time), "sim_s": 0.0})
                else:
                    self._program = list(program)
                    total = sum(getattr(i, "duration", 0.0) or getattr(i, "seconds", 0.0) for i in program)
                    limit = timeout_s if timeout_s is not None else total + 5.0 * len(program) + 10.0
                    deadline = time.monotonic() + limit
                    while self._program is not None and not self._abort:
                        left = deadline - time.monotonic()
                        if left <= 0:
                            self._abort = True
                            reason = "deadline"
                            break
                        self._cv.wait(min(left, 0.1))
                    if self._program is not None and reason is None:
                        reason = "abort"
            finally:  # whatever happens here, the twin thread never keeps running this program
                self._program = None
            aborted = reason is not None
            if aborted and not self._timeline:  # no item started (a dead or un-started thread): say so, aborted
                self._timeline.append({"name": "not_started", "kind": "Abort", "t_mono": time.monotonic(),
                                       "sim_t": float(self.data.time), "sim_s": 0.0})
            if aborted and self._timeline:
                self._timeline[-1]["aborted"] = True
                self._timeline[-1]["abort_reason"] = reason
                self._timeline[-1].setdefault("t_end_mono", time.monotonic())
            wall = time.monotonic() - self._prog_wall0
            sim = float(self.data.time) - self._prog_sim0
            self._stats.update(rtf_last_program=sim / wall if wall > 0 else None, sim_s_last_program=sim,
                               wall_s_last_program=wall)
            return list(self._timeline)

    def abort(self) -> None:
        """Stop the running program, and refuse every later one until `clear_abort()`."""
        with self._cv:
            self._abort = True
            self._cv.notify_all()

    def clear_abort(self) -> None:
        with self._cv:
            self._abort = False

    def wait_marker(self, name: str, timeout_s: float = 60.0) -> dict | None:
        deadline = time.monotonic() + timeout_s
        with self._cv:
            while True:
                for e in self._markers:
                    if e["name"] == name:
                        return e
                left = deadline - time.monotonic()
                if left <= 0 or self._stop.is_set():
                    return None
                self._cv.wait(min(left, 0.1))
