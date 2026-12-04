"""Stereo recordings: the trial logs' raw frames (spec 9 E4) and the replay source's input, one format for both.

A recording is a directory:

    recording.json     {format, created, source, mode, eye_width, eye_height, calibration, pose, notes}
    calibration.conf   the ZED .conf the frames are rectified with (a real unit's factory file, or the ideal pair of a
                       render, written by real.depth.calibration.to_conf_text with synthetic_ideal=1)
    frames.jsonl       one line per frame: {i, t_s, t_wall, sbs, sbs_sha256, mask, grid, kind, ...}
    sbs/NNNNNN.png     the raw side-by-side frame, RGB stored losslessly as PNG (OpenCV writes it as BGR)
    mask/NNNNNN.png    optional: the cloth mask in the rectified left image (0 / 255), rendered recordings only
    grid/NNNNNN.npz    optional: the observation grid the service built from the frame (mask, height, ...)

`t_s` is the frame's time from the recording's first frame; `kind` is "observation" (a frame the service processed,
with its grid) or "stream" (a raw frame taken at the recorder's own rate). Pairing codes never enter a recording.

`from_e1_figures` turns decision 034's stored rendered pairs (the evaluation run's figure arrays: the left and right
render, the rendered mask, the camera, and the frozen pipeline's grid) into a recording, without re-rendering.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import queue
import re
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from real.camera.errors import RecordingError
from real.camera.frames import StereoFrame, mode_of_sbs, side_by_side
from real.depth.calibration import StereoCalibration, ideal_calibration, load_calibration, to_conf_text
from real.depth.geometry import CameraPose

FORMAT = "bimanual-fold-stereo-recording/1"
TRIAL_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
E1_EVAL_RUN = "20261204-095418-E-depth-eval"
E1_PHASES = ("start_settle", "left_side", "right_side", "hem_up", "final_settle")
GRID_KEYS = ("mask", "height", "height_unclipped", "coverage", "n_valid", "filled", "seen")


def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def encode_png_rgb(rgb: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise RecordingError("PNG encoding failed")
    return buf.tobytes()


def decode_png_rgb(b: bytes) -> np.ndarray:
    im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise RecordingError("PNG decoding failed")
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def pose_to_json(pose: CameraPose | None, source: str) -> dict | None:
    if pose is None:
        return None
    # full precision (CameraPose.to_dict rounds to 1e-9, which moves heights by ~1e-7 m): JSON floats round-trip exactly
    return {"R_world_from_camera": np.asarray(pose.R, float).tolist(), "t_m": np.asarray(pose.t, float).tolist(),
            "frame": "rectified left camera in the table frame (OpenCV axes)", "source": source}


def pose_from_json(d: dict | None) -> CameraPose | None:
    if d is None:
        return None
    return CameraPose(np.array(d["R_world_from_camera"], float), np.array(d["t_m"], float))


@dataclass
class FrameEntry:
    i: int
    t_s: float
    t_wall: float
    sbs: str
    sbs_sha256: str
    mask: str | None
    grid: str | None
    kind: str


class Recording:
    """A recording on disk, read lazily: one frame in memory at a time."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        meta_path = self.root / "recording.json"
        if not meta_path.exists():
            raise RecordingError(f"{self.root} is not a recording (no recording.json)")
        self.meta = json.loads(meta_path.read_text())
        if self.meta.get("format") != FORMAT:
            raise RecordingError(f"{self.root}: format {self.meta.get('format')!r}, expected {FORMAT}")
        self.mode = str(self.meta["mode"])
        self.entries: list[FrameEntry] = []
        fl = self.root / "frames.jsonl"
        for line in (fl.read_text().splitlines() if fl.exists() else []):
            d = json.loads(line)
            self.entries.append(FrameEntry(int(d["i"]), float(d["t_s"]), float(d["t_wall"]), d["sbs"], d["sbs_sha256"],
                                           d.get("mask"), d.get("grid"), d.get("kind", "observation")))
        if not self.entries:
            raise RecordingError(f"{self.root}: no frames")

    def __len__(self) -> int:
        return len(self.entries)

    @property
    def calibration_text(self) -> str:
        return (self.root / self.meta["calibration"]["file"]).read_text()

    def calibration(self) -> StereoCalibration:
        c = self.meta["calibration"]
        return load_calibration(self.calibration_text, self.mode, lens_model=c.get("lens_model", "auto"), serial=c.get("serial"))

    def pose(self) -> CameraPose | None:
        return pose_from_json(self.meta.get("pose"))

    def frame(self, k: int, verify: bool = True) -> tuple[np.ndarray, np.ndarray | None, FrameEntry]:
        """(side-by-side RGB, mask or None, entry) of the k-th frame; verify checks the PNG's sha256."""
        e = self.entries[k]
        b = (self.root / e.sbs).read_bytes()
        if verify and _sha256(b) != e.sbs_sha256:
            raise RecordingError(f"{self.root / e.sbs}: sha256 differs from frames.jsonl")
        sbs = decode_png_rgb(b)
        mask = None
        if e.mask:
            m = cv2.imread(str(self.root / e.mask), cv2.IMREAD_GRAYSCALE)
            if m is None:
                raise RecordingError(f"cannot read {e.mask}")
            mask = m > 127
        return sbs, mask, e

    def grid(self, k: int) -> dict[str, np.ndarray] | None:
        e = self.entries[k]
        if not e.grid:
            return None
        with np.load(self.root / e.grid, allow_pickle=False) as z:
            return {key: z[key] for key in z.files}


class RecordingWriter:
    """Writes a recording. PNG encoding and file writes run on one writer thread behind a bounded queue, so recording
    never holds more than QUEUE frames in memory; `put` blocks up to `block_s` for an observation frame (the trial log
    must hold every one) and never blocks for a stream frame, which is dropped and counted instead.

    Bounds: at most max_frames frames and max_bytes bytes on disk; past either the writer refuses further frames
    (RecordingError) and records why in recording.json."""

    QUEUE = 4  # frames waiting for the writer: 4 x 16.5 MB at HD2K

    def __init__(self, root: str | Path, *, mode: str, calibration_text: str, calibration_meta: dict,
                 pose: CameraPose | None, pose_source: str, source: dict, max_frames: int = 2000,
                 max_bytes: int = 4 * 1024 ** 3, notes: str = ""):
        self.root = Path(root)
        if self.root.exists() and any(self.root.iterdir()):
            raise RecordingError(f"{self.root} exists and is not empty")
        for sub in ("sbs", "mask", "grid"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)
        (self.root / "calibration.conf").write_text(calibration_text)
        self.meta = {"format": FORMAT, "created": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                     "source": source, "mode": mode, "eye_width": None, "eye_height": None,
                     "calibration": {"file": "calibration.conf", **calibration_meta},
                     "pose": pose_to_json(pose, pose_source), "notes": notes, "closed": False}
        self.max_frames = int(max_frames)
        self.max_bytes = int(max_bytes)
        self.n = 0
        self.bytes = 0
        self.dropped = 0
        self.stopped_reason: str | None = None
        self.error: str | None = None
        self._t0: float | None = None
        self._mode = mode
        self._q: queue.Queue = queue.Queue(maxsize=self.QUEUE)
        self._lock = threading.Lock()
        self._fl = (self.root / "frames.jsonl").open("a")
        self._write_meta()
        self._thread = threading.Thread(target=self._run, name="recording-writer", daemon=True)
        self._thread.start()

    def _write_meta(self) -> None:
        self.meta.update(frames=self.n, bytes=self.bytes, dropped=self.dropped, stopped_reason=self.stopped_reason,
                         error=self.error)
        tmp = self.root / "recording.json.tmp"
        tmp.write_text(json.dumps(self.meta, indent=1) + "\n")
        tmp.replace(self.root / "recording.json")

    def put(self, frame: StereoFrame, *, grid: dict[str, np.ndarray] | None = None, kind: str = "observation",
            block_s: float = 5.0) -> bool:
        """Queue one frame; False if it was dropped (a stream frame with the queue full)."""
        if self.error:
            raise RecordingError(f"recording failed: {self.error}")
        mode = mode_of_sbs(frame.sbs.shape[1], frame.sbs.shape[0])
        if mode is not None and mode != self._mode:
            raise RecordingError(f"frame mode {mode} != recording mode {self._mode}")
        with self._lock:
            if self.stopped_reason:
                raise RecordingError(f"recording stopped: {self.stopped_reason}")
            if self.n >= self.max_frames:
                self.stopped_reason = f"max_frames {self.max_frames} reached"
                raise RecordingError(f"recording stopped: {self.stopped_reason}")
            if self._t0 is None:
                self._t0 = frame.t_mono
            i = self.n
            self.n += 1
        item = (i, frame, grid, kind)
        try:
            if kind == "observation":
                self._q.put(item, timeout=block_s)
            else:
                self._q.put_nowait(item)
        except queue.Full:
            with self._lock:  # its index stays unused: file names may skip a number, frames.jsonl lists what exists
                self.dropped += 1
            if kind == "observation":
                raise RecordingError("the recording writer fell behind by more than its queue") from None
            return False
        return True

    def _run(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            try:
                self._write(*item)
            except Exception as exc:  # noqa: BLE001 - recorded and surfaced to the caller on the next put/close
                self.error = f"{type(exc).__name__}: {exc}"
                with self._lock:
                    self._write_meta()

    def _write(self, i: int, frame: StereoFrame, grid: dict | None, kind: str) -> None:
        w, h = frame.eye_size
        if self.meta["eye_width"] is None:
            self.meta["eye_width"], self.meta["eye_height"] = w, h
        png = encode_png_rgb(frame.sbs)
        size = len(png)
        if self.bytes + size > self.max_bytes:
            with self._lock:
                self.stopped_reason = f"max_bytes {self.max_bytes} reached"
                self.dropped += 1
            return
        name = f"sbs/{i:06d}.png"
        (self.root / name).write_bytes(png)
        mask_name = None
        if frame.mask is not None:
            mask_name = f"mask/{i:06d}.png"
            ok, mb = cv2.imencode(".png", frame.mask.astype(np.uint8) * 255)
            (self.root / mask_name).write_bytes(mb.tobytes())
            size += len(mb)
        grid_name = None
        if grid is not None:
            grid_name = f"grid/{i:06d}.npz"
            np.savez_compressed(self.root / grid_name, **grid)
            size += (self.root / grid_name).stat().st_size
        t_s = frame.t_mono - (self._t0 if self._t0 is not None else frame.t_mono)
        line = {"i": i, "t_s": round(t_s, 6), "t_wall": frame.t_wall, "sbs": name, "sbs_sha256": _sha256(png),
                "mask": mask_name, "grid": grid_name, "kind": kind, "source_index": frame.index}
        self._fl.write(json.dumps(line, separators=(",", ":")) + "\n")
        self._fl.flush()
        with self._lock:
            self.bytes += size

    def close(self) -> dict:
        self._q.put(None)
        self._thread.join(timeout=60)
        self._fl.close()
        self.meta["closed"] = True
        with self._lock:
            # frames counts what is on disk: a frame dropped at the byte bound was counted when queued
            self.n = sum(1 for _ in (self.root / "frames.jsonl").read_text().splitlines())
            self._write_meta()
        if self.error:
            raise RecordingError(f"recording failed: {self.error}")
        return {"frames": self.n, "bytes": self.bytes, "dropped": self.dropped, "stopped_reason": self.stopped_reason}


def trial_dir(root: str | Path, trial: str) -> Path:
    """The directory of a trial's recording under the record root; the name cannot leave the root."""
    if not isinstance(trial, str) or not TRIAL_NAME.match(trial) or ".." in trial:
        raise RecordingError("a trial name is 1-64 characters of letters, digits, '.', '_' or '-', starting with a "
                             "letter or digit")
    return Path(root) / trial


def from_e1_figures(run_dir: str | Path, seed: int, out: str | Path, frame_interval_s: float = 1.0) -> Path:
    """A recording of decision 034's rendered pairs of one seed: the five step boundaries of its evaluation run's figure
    arrays (figure_<seed>_<phase>.npz), in order. Each frame is the rendered left and right image side by side (an ideal,
    already rectified pair), with the rendered cloth mask; the run's frozen-pipeline grid is kept as the frame's grid, so
    a replay can be checked against it. The calibration is the ideal pair of the run (its K, the rig's baseline)."""
    from real.stereo_render.renderer import nominal_rig

    run_dir = Path(run_dir)
    paths = [run_dir / f"figure_{seed}_{p}.npz" for p in E1_PHASES]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise RecordingError(f"{run_dir}: missing {missing}")
    baseline = nominal_rig().baseline_m  # the renders' pairs keep the rig's baseline under the pose perturbation
    first = np.load(paths[0], allow_pickle=False)
    K = first["K"]
    calib = ideal_calibration("HD2K", float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]), baseline)
    pose = CameraPose(first["R"], first["t"])
    w = RecordingWriter(out, mode="HD2K", calibration_text=to_conf_text([calib], synthetic_ideal=True),
                        calibration_meta={"serial": None, "synthetic_ideal": True, "lens_model": "auto"},
                        pose=pose, pose_source=f"the rendered camera of {run_dir.name}, seed {seed} (perfect extrinsics)",
                        source={"kind": "render", "run": run_dir.name, "seed": int(seed), "phases": list(E1_PHASES),
                                "decision": "034"},
                        notes="decision 034's rendered ZED Mini pairs (MuJoCo native) of Gate B's logged flex shirt; "
                              "the grids are the evaluation run's frozen-pipeline output")
    try:
        for k, p in enumerate(paths):
            z = np.load(p, allow_pickle=False)
            if not (np.array_equal(z["K"], K) and np.array_equal(z["R"], first["R"]) and np.array_equal(z["t"], first["t"])):
                raise RecordingError(f"{p.name}: another camera than the first phase's")
            sbs = side_by_side(z["left"], z["right"])
            fr = StereoFrame(k, k * frame_interval_s, 0.0, sbs, z["mask"].astype(bool))
            grid = {"mask": z["grid_mask"], "height": z["grid_height"]}
            w.put(fr, grid=grid, kind="observation", block_s=120.0)
    finally:
        w.close()
    return Path(out)


def copy_recording(src: str | Path, dst: str | Path) -> Path:
    shutil.copytree(src, dst)
    return Path(dst)
