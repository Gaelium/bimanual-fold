"""Command line of the camera service.

    # live ZED Mini (hardware phase only; name the device index, there is no default)
    python -m real.camera serve --source uvc --device 1 --calibration SN<serial>.conf --camera-json <E3 dir>/camera.json \
        [--mode HD2K] [--fps 15] [--background-recording <empty-table recording>] [--record-root ../bimanual-fold-raw/trials]

    # replay of a recording (the readiness gate's replayed stream); a trial log brings its own empty-table reference
    python -m real.camera serve --source replay --recording <dir> [--clock step|realtime] [--loop]

    # decision 034's rendered pairs of one seed as a recording (no re-rendering)
    python -m real.camera from-e1 --seed 20600 --out ../bimanual-fold-raw/recordings/e1-eval-20600

Common: --port (default 5310; loopback only, never 5173/5174/5183), --allow-origin ORIGIN (repeatable),
--allow-dev-origins, --record-max-frames (2000), --record-max-gib (4). The pairing code is printed at start and changes
every time.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from real.camera import service as svc
from real.camera.errors import CameraServiceError
from real.camera.frames import StereoFrame
from real.camera.masks import MAX_REFERENCE_FRAMES, BackgroundSubtraction, RecordedMask
from real.camera.processor import Processor
from real.camera.recording import E1_EVAL_RUN, Recording, from_e1_figures
from real.camera.sources import FPS_BY_MODE, ReplaySource, UVCSource
from real.depth.calibration import RESOLUTIONS, load_calibration
from real.depth.geometry import CameraPose, nominal_left_pose

REPO_ROOT = Path(__file__).resolve().parents[2]


def pose_from_camera_json(path: Path) -> CameraPose:
    """E3's camera.json (real/calibration/session.py camera_step): T_W_C, the rectified left camera in the zone frame."""
    d = json.loads(Path(path).read_text())
    if d.get("step") != "camera" or "T_W_C" not in d:
        raise SystemExit(f"{path}: not E3's camera.json (no T_W_C)")
    if not d.get("pass", False):
        print(f"[camera] WARNING: {path} records a failed camera check (verdict {d.get('verdict')!r})", flush=True)
    import numpy as np

    T = np.array(d["T_W_C"], float)
    return CameraPose(T[:3, :3], T[:3, 3])


def build(args) -> svc.CameraService:
    origins = svc.resolve_origins(dev=args.allow_dev_origins, extra=args.allow_origin)
    if args.source == "replay":
        if not args.recording:
            raise SystemExit("--recording is required with --source replay")
        rec = Recording(args.recording)
        source = ReplaySource(rec, clock=args.clock, loop=args.loop, speed=args.speed)
        calib_text = rec.calibration_text
        calib = rec.calibration()
        calib_meta = rec.meta["calibration"]
        pose = rec.pose()
        pose_source = (rec.meta.get("pose") or {}).get("source", "")
        has_masks = any(e.mask for e in rec.entries)
        mask_kind = args.mask or ("recorded" if has_masks else "background")
    else:
        if args.device is None:
            raise SystemExit("--device is required with --source uvc (no default: a Mac's built-in camera is usually 0)")
        if not args.calibration:
            raise SystemExit("--calibration SN<serial>.conf is required with --source uvc (the unit's factory file)")
        calib_text = Path(args.calibration).read_text()
        calib = load_calibration(Path(args.calibration), args.mode, lens_model=args.lens_model)
        calib_meta = {"serial": calib.serial, "synthetic_ideal": False, "lens_model": args.lens_model,
                      "source_file": Path(args.calibration).name}  # a recording names its own copy "file"
        source = UVCSource(args.device, args.mode, args.fps)
        pose = None
        pose_source = ""
        mask_kind = args.mask or "background"
    if args.camera_json:
        pose = pose_from_camera_json(Path(args.camera_json))
        pose_source = f"E3 camera.json ({Path(args.camera_json).name})"
    elif args.pose == "nominal":
        from real.depth.calibration import make_rectifier

        pose = nominal_left_pose().rectified(make_rectifier(calib).R1)
        pose_source = "the rig's nominal left camera (decision 008), turned by the rectification: uncalibrated"
    masker = RecordedMask() if mask_kind == "recorded" else BackgroundSubtraction()
    proc = Processor(calib, pose, masker)
    if args.background_recording:  # named on the command line: it wins over a trial log's own reference
        if not isinstance(masker, BackgroundSubtraction):
            raise SystemExit("--background-recording needs --mask background")
        bg = Recording(args.background_recording)
        imgs = []
        for k in range(min(len(bg), MAX_REFERENCE_FRAMES)):
            sbs, _, _ = bg.frame(k)
            imgs.append(proc.rectified(StereoFrame(k, 0.0, 0.0, sbs))[0])
        masker.set_reference(imgs, source=f"--background-recording {bg.root.name} ({len(imgs)} frames)")
    elif args.source == "replay" and isinstance(masker, BackgroundSubtraction):
        ref = rec.background()  # a trial log's empty-table reference (background.png), if it was recorded with one
        if ref is not None:
            meta = rec.meta["background"]
            masker.set_reference([ref], source=f"{rec.root.name}/{meta['file']} (the recording's own reference)",
                                 frames=int(meta.get("frames", 1)))
    return svc.CameraService(source, proc, calibration_text=calib_text, calibration_meta=calib_meta,
                             pose_source=pose_source, allowed_origins=origins, record_root=args.record_root,
                             record_max_frames=args.record_max_frames,
                             record_max_bytes=int(args.record_max_gib * 1024 ** 3))


def make_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m real.camera", description="E1 camera service (decision 034 addendum)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="run the service")
    s.add_argument("--source", choices=("uvc", "replay"), required=True)
    s.add_argument("--host", default="127.0.0.1", help="a loopback address (anything else is refused)")
    s.add_argument("--port", type=int, default=svc.DEFAULT_PORT)
    s.add_argument("--allow-origin", action="append", default=[], metavar="ORIGIN")
    s.add_argument("--allow-dev-origins", action="store_true")
    s.add_argument("--device", type=int, default=None, help="UVC device index (required for --source uvc)")
    s.add_argument("--mode", choices=sorted(RESOLUTIONS), default="HD2K")
    s.add_argument("--fps", type=int, default=15, help=f"per mode: {FPS_BY_MODE}")
    s.add_argument("--calibration", help="the unit's factory SN<serial>.conf")
    s.add_argument("--lens-model", default="auto", choices=("auto", "radtan8", "fisheye4"))
    s.add_argument("--camera-json", help="E3's camera.json (the rectified left camera in the table frame)")
    s.add_argument("--pose", choices=("none", "nominal"), default="none",
                   help="without --camera-json: 'nominal' uses decision 008's design pose (uncalibrated)")
    s.add_argument("--mask", choices=("recorded", "background"), default=None)
    s.add_argument("--background-recording", help="a recording of the empty table (background subtraction's reference)")
    s.add_argument("--recording", help="replay: the recording directory")
    s.add_argument("--clock", choices=("step", "realtime"), default="step")
    s.add_argument("--loop", action="store_true")
    s.add_argument("--speed", type=float, default=1.0)
    s.add_argument("--record-root", help="where record_start writes trial logs (outside the repo)")
    s.add_argument("--record-max-frames", type=int, default=2000)
    s.add_argument("--record-max-gib", type=float, default=4.0, help="the recorder's byte bound in GiB (2**30 bytes)")
    e = sub.add_parser("from-e1", help="decision 034's rendered pairs of one seed as a recording")
    e.add_argument("--seed", type=int, required=True)
    e.add_argument("--run-dir", default=None, help=f"default ../bimanual-fold-raw/runs/{E1_EVAL_RUN}")
    e.add_argument("--out", required=True)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = make_parser().parse_args(argv)

    if args.cmd == "from-e1":
        from real.stereo_render.cloth_logs import raw_runs_root

        run_dir = Path(args.run_dir) if args.run_dir else raw_runs_root() / E1_EVAL_RUN
        out = from_e1_figures(run_dir, args.seed, args.out)
        print(f"wrote {out} ({len(Recording(out))} frames)")
        return 0

    try:
        service = build(args)
    except (CameraServiceError, ValueError) as exc:
        print(f"[camera] {exc}", file=sys.stderr)
        return 2
    try:
        asyncio.run(service.serve_forever(args.host, args.port))
    except KeyboardInterrupt:
        print("\n[camera] shutting down")
    except ValueError as exc:
        print(f"[camera] {exc}", file=sys.stderr)
        return 2
    finally:
        service.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
