"""One trial's log (spec 9 E4: "Log raw stereo frames, observation grids, actions, joint logs, gripper feedback, the
final photo and the verdict"; decision 046), with a byte bound.

Layout of a trial folder (outside the repo, under ../bimanual-fold-raw/):

    camera/<trial>/         the camera service's own recorder (record_start / record_stop): every observation's raw
                            side-by-side frame, its cloth mask and its grid, in order (real/camera/recording.py),
                            bounded by the service's --record-max-frames / --record-max-gib (CAMERA_MAX_FRAMES,
                            CAMERA_MAX_BYTES below)
    steps.jsonl             per step: the observation's header, the action (the one that ran, the policy's done,
                            or the one an infeasible step stopped on), every action refused as infeasible
                            (`actions_refused`, in the order of `infeasible_reports`), the plan's summary, the timeline
    events.jsonl            the loop's timeline: phases, fleet events (faults, arm states), injected faults
    feedback.jsonl          joint readback and every servo's reading (position, load, temperature) at each observe and
                            after each jaw close and release; the gripper's is the cloth jaw's feedback (logged only:
                            the loop has no grasp-check point and never calls decision 045's GraspCheckHook, so spec
                            7's check is not claimed; decision 046)
    twin_joints.npz         the twin's command and position, both arms, 50 Hz (bounded by twin.LOG_CAPACITY)
    start_overlay.png       the Tier-1 start outline on the first camera image
    final_photo.png         the last observation's rectified left image (the stand-in for the trial's photo)
    trial.json              configuration, start pose, verdict, summary
    <arm>-events.jsonl      the mock bridges' event logs (torque, writes, faults; time.monotonic())
    *-console.log, fleet.log  process output (pairing codes redacted)

The JSONL logs share one byte budget (LOG_MAX_BYTES): a line that does not fit is dropped and counted, never
written in part; `trial.json` records the counts.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import cv2
import numpy as np

LOG_MAX_BYTES = 64 * 2 ** 20
CAMERA_MAX_FRAMES = 32  # spec 1's 12 steps need 13 observations; the rest is margin
CAMERA_MAX_BYTES = 2 ** 30  # 1 GiB: decision 034's HD2K renders are 8.0-8.2 MB per frame as PNG (PROTOCOL.md)


def _default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    return str(o)


class TrialLog:
    def __init__(self, root: Path, max_bytes: int = LOG_MAX_BYTES):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_bytes = int(max_bytes)
        self.bytes = 0
        self.dropped: dict[str, int] = {}
        self._lock = threading.Lock()
        self._fh: dict[str, object] = {}

    def write(self, stream: str, obj: dict) -> bool:
        line = (json.dumps(obj, default=_default, separators=(",", ":")) + "\n").encode()
        with self._lock:
            if self.bytes + len(line) > self.max_bytes:
                self.dropped[stream] = self.dropped.get(stream, 0) + 1
                return False
            fh = self._fh.get(stream)
            if fh is None:
                fh = self._fh[stream] = (self.root / f"{stream}.jsonl").open("ab")
            fh.write(line)
            fh.flush()
            self.bytes += len(line)
        return True

    def event(self, t_mono: float, event: str, /, **fields) -> None:
        self.write("events", {"t": t_mono, "event": event, **fields})

    def image(self, name: str, rgb: np.ndarray) -> Path:
        p = self.root / name
        cv2.imwrite(str(p), cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR))
        return p

    def arrays(self, name: str, **arrays) -> Path:
        p = self.root / name
        np.savez_compressed(p, **arrays)
        return p

    def finish(self, trial: dict) -> Path:
        with self._lock:
            for fh in self._fh.values():
                fh.close()
            self._fh.clear()
        trial = {**trial, "log_bytes": self.bytes, "log_max_bytes": self.max_bytes, "log_dropped_lines": self.dropped}
        p = self.root / "trial.json"
        p.write_text(json.dumps(trial, indent=1, default=_default) + "\n")
        return p


def folder_bytes(root: Path) -> int:
    return sum(f.stat().st_size for f in Path(root).rglob("*") if f.is_file())
