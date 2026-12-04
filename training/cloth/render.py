"""Milestone capture "first simulated fold" (spec 10): native renders of one scripted fold episode (decision 028).

    MUJOCO_GL=cgl python -m training.cloth.render --seed 1003 [--config base] [--source-run RUN_ID]
    MUJOCO_GL=cgl python -m training.cloth.render --seed 1007 --config emp16 --clip-name flex-hem-best \
        --phases hem_up,final_settle --what "best hem fold"     # decision 028 addendum: one fold's frames only

Re-runs the episode for a training seed with the candidate configuration,
records the state every `--every` physics steps, replays the frames through
MuJoCo's offscreen renderer from a top view and a 3/4 view, and writes:
- raw PNG frames and full-size H.264 MP4s to ../bimanual-fold-raw/runs/<run_id>/;
- curated MP4s (640 x 480) and a final-state still per view to media/clips/
  (Git LFS), each with a row in media/manifest.csv;
- one registry line (kind "study") naming the media, with the power state at the start and end.

Frames are rendered, labelled and written one at a time (`render_frames` is a
generator and `write_view` streams to the PNGs and both MP4 writers), so
memory does not grow with the episode's length.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import shutil
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "cgl")

import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from training.cloth.scene import build_scene, config_hash  # noqa: E402
from training.cloth.scripted_fold import EpisodeRecorder, episode_rng, run_episode, seeded_garment  # noqa: E402
from training.cloth.sweep import candidate, candidate_mesh, power_state  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
VIEWS = {
    # name: (lookat, distance, azimuth, elevation)
    "top": ((0.0, 0.0, 0.0), 1.05, 90.0, -90.0),
    "persp": ((0.0, 0.0, 0.0), 1.0, 60.0, -40.0),
}
CAPTION = {
    "top": "Top view",
    "persp": "3/4 view",
}


def _camera(view: str) -> mujoco.MjvCamera:
    lookat, dist, az, el = VIEWS[view]
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance = dist
    cam.azimuth = az
    cam.elevation = el
    return cam


def _label(img: np.ndarray, text: str, sub: str) -> np.ndarray:
    out = img.copy()
    for t, y, s in ((text, 28, 0.7), (sub, 54, 0.55)):
        # outline from thickness-1 copies offset by a pixel: a thicker stroke advances further per glyph in OpenCV 5
        for dx, dy in ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)):
            cv2.putText(out, t, (14 + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX, s, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(out, t, (14, y), cv2.FONT_HERSHEY_SIMPLEX, s, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def render_frames(scene, frames: list[dict], view: str, size: tuple[int, int], title: str):
    """Yield the labelled BGR image of each recorded frame, one at a time."""
    m, d = scene.model, scene.data
    r = mujoco.Renderer(m, size[1], size[0])
    cam = _camera(view)
    opt = mujoco.MjvOption()
    try:
        for f in frames:
            d.qpos[:] = f["qpos"]
            d.mocap_pos[:] = f["mocap_pos"]
            d.mocap_quat[:] = f["mocap_quat"]
            mujoco.mj_forward(m, d)
            r.update_scene(d, cam, opt)
            img = r.render()[:, :, ::-1]
            yield _label(img, title, f"t = {f['time']:5.2f} s   {f['phase'].replace(':', ' ')}")
    finally:
        r.close()


def _mp4_writer(path: Path, size: tuple[int, int], fps: float) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"avc1"), fps, size)
    if not vw.isOpened():
        raise RuntimeError("OpenCV could not open an H.264 writer")
    return vw


def write_view(scene, frames: list[dict], view: str, title: str, fps: float, raw: Path | None, clips: Path | None,
               big: tuple[int, int] = (1280, 960), small: tuple[int, int] = (640, 480), name: str = "first-fold") -> int:
    """Render one view and stream it: raw PNG frames and MP4 at `big` under `raw`, curated MP4 and final still at
    `small` under `clips` (either None to skip), as <name>-<view>.mp4 and <name>-<view>-final.png. Returns the number
    of frames."""
    raw_vw = _mp4_writer(raw / f"{name}-{view}.mp4", big, fps) if raw is not None else None
    clip_vw = _mp4_writer(clips / f"{name}-{view}.mp4", small, fps) if clips is not None else None
    if raw is not None:
        (raw / "frames" / view).mkdir(parents=True, exist_ok=True)
    n, last = 0, None
    try:
        for i, fr in enumerate(render_frames(scene, frames, view, big, title)):
            n = i + 1
            if raw_vw is not None:
                cv2.imwrite(str(raw / "frames" / view / f"{i:05d}.png"), fr)
                raw_vw.write(fr)
            if clip_vw is not None:
                last = cv2.resize(fr, small, interpolation=cv2.INTER_AREA)
                clip_vw.write(last)
    finally:
        for vw in (raw_vw, clip_vw):
            if vw is not None:
                vw.release()
    if clips is not None and last is not None:
        cv2.imwrite(str(clips / f"{name}-{view}-final.png"), last)
    return n


def keep_phases(frames: list[dict], prefixes: tuple[str, ...]) -> list[dict]:
    """The frames whose phase starts with one of the prefixes (all frames without prefixes)."""
    return [f for f in frames if not prefixes or f["phase"].startswith(prefixes)]


def main(argv: list[str] | None = None) -> int:
    from tools.robot_sim import _main_checkout_root, run_record_fields

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--config", default="base")
    ap.add_argument("--no-tuck", action="store_true")
    ap.add_argument("--every", type=int, default=6, help="record every N physics steps")
    ap.add_argument("--source-run", default=None, help="the sweep run this seed was chosen from")
    ap.add_argument("--no-record", action="store_true")
    ap.add_argument("--supersedes", default=None, help="run_id this run corrects (experiments/README.md, Corrections)")
    ap.add_argument("--clip-name", default="first-fold", help="file name stem of the clips (default: the first-fold milestone)")
    ap.add_argument("--phases", default="", help="comma-separated phase prefixes to keep, e.g. hem_up,final_settle (default all)")
    ap.add_argument("--what", default="first simulated fold", help="what the clip shows, for captions")
    ap.add_argument("--notes", default=None, help="the registry line's notes (default: the milestone's or the layering addendum's)")
    ap.add_argument("--scene", default=None, help="the manifest rows' scene label (default: the milestone's or the layering addendum's)")
    args = ap.parse_args(argv)
    phases = tuple(x for x in args.phases.split(",") if x)
    name, what = args.clip_name, args.what
    cfg, script = candidate(args.config)
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + "-B-flex-render"
    rec_fields = run_record_fields(REPO_ROOT)
    lock = REPO_ROOT / "robot_sim.lock.json"
    if lock.exists():  # no robot-sim code runs here: record the pinned commit, and the checkout's HEAD beside it
        rec_fields["robot_sim_checkout_head"] = rec_fields["robot_sim_commit"]
        rec_fields["robot_sim_commit"] = json.loads(lock.read_text())["commit"]
    main_root = _main_checkout_root(REPO_ROOT) or REPO_ROOT
    raw = main_root.parent / "bimanual-fold-raw" / "runs" / run_id
    mesh = seeded_garment(args.seed, tuck=not args.no_tuck, mesh_config=candidate_mesh(args.config))
    recorder = EpisodeRecorder(every=args.every)
    power = {"start": power_state()}  # a timed run: rtf and episode wall depend on it (flex study section 3.9)
    t0 = time.perf_counter()
    result = run_episode(mesh, cfg, script, rng=episode_rng(args.seed), recorder=recorder)
    sim_wall = time.perf_counter() - t0
    scene = build_scene(mesh, cfg)
    fps = 1.0 / (args.every * cfg.timestep)
    title = "MuJoCo 3.7.0 flex shirt, floating grippers, scripted fold" + (f" ({args.config})" if name != "first-fold" else "")
    frames = keep_phases(recorder.frames, phases)
    media: list[tuple[str, str, str, str]] = []  # (path, view, caption, kind)
    clips = REPO_ROOT / "media" / "clips"
    m = result["metric"]
    lay = [s.get("layering", {}).get("fraction") for s in result["steps"]]
    verdict = (f"seed {args.seed}: IoU {m['iou']:.2f}, area {m['area_ratio']:.2f} of flat, "
               f"{'success' if m['success'] else 'fail'} under spec 1's metric")
    if name != "first-fold":
        verdict += ", inside another layer after folds 1/2/3: " + " / ".join("-" if v is None else f"{100 * v:.1f}%" for v in lay)
    for view in VIEWS:
        n_frames = write_view(scene, frames, view, title, fps, None if args.no_record else raw, None if args.no_record else clips,
                              name=name)
        if not args.no_record:
            media.append((f"../bimanual-fold-raw/runs/{run_id}/{name}-{view}.mp4", view,
                          f"{CAPTION[view]}: {what}, {verdict} (raw 1280x960, {fps:.1f} fps, real time)", "raw"))
            media.append((f"../bimanual-fold-raw/runs/{run_id}/frames/{view}/", view,
                          f"{CAPTION[view]}: raw PNG frames of the {what} ({n_frames} frames)", "raw"))
            media.append((f"media/clips/{name}-{view}.mp4", view,
                          f"{CAPTION[view]}: {what}, {verdict} (640x480, {fps:.1f} fps, real time)", "clip"))
            media.append((f"media/clips/{name}-{view}-final.png", view,
                          f"{CAPTION[view]}: final state of the {what}, {verdict} (640x480 still)", "clip"))
    wall = time.perf_counter() - t0
    power["end"] = power_state()
    if args.no_record:
        print(json.dumps(m))
        return 0
    result.pop("grasp_log", None)
    (raw / "episode.json").write_text(json.dumps({"seed": args.seed, "config": args.config, "result": result}, indent=1, default=float) + "\n")
    with (REPO_ROOT / "media" / "manifest.csv").open("a", newline="") as f:
        w = csv.writer(f)
        for path, view, caption, _ in media:
            cam = "native top (perspective)" if view == "top" else "native 3/4 perspective"
            w.writerow([path, now.date().isoformat(), run_id, rec_fields["bimanual_fold_commit"], rec_fields["robot_sim_commit"],
                        args.scene or f"flex scripted fold, candidate {args.config} (decision 028{' addendum' if name != 'first-fold' else ''})",
                        cam, caption])
    conf = {"seed": args.seed, "candidate": args.config, "scene": cfg.to_dict(), "scene_hash": cfg.hash(), "script": script.to_dict(),
            "tuck": not args.no_tuck, "every": args.every, "fps": fps, "views": {k: list(map(list, [v[0]])) + list(v[1:]) for k, v in VIEWS.items()},
            "source_run": args.source_run,
            **({"clip_name": name, "phases": list(phases), "what": what} if name != "first-fold" else {}),
            **({"garment_mesh": vars(candidate_mesh(args.config))} if candidate_mesh(args.config) else {})}
    line = {
        "run_id": run_id, "date": now.isoformat(timespec="seconds"), "kind": "study", "phase": "B", "gate": None, **rec_fields,
        "config_hash": config_hash(conf), "config": conf, "seeds": [args.seed], "wall_time_s": round(wall, 1), "power": power,
        "metrics": {"metric": m, "peak_stretch": result["peak_stretch"], "rest_stretch": result["rest_stretch"],
                    "layering_per_fold": [s.get("layering", {}).get("fraction") for s in result["steps"]],
                    "rtf": result["rtf"], "episode_wall_s": sim_wall, "frames": len(recorder.frames),
                    **({"frames_rendered": len(frames)} if len(frames) != len(recorder.frames) else {})},
        "logs": [f"../bimanual-fold-raw/runs/{run_id}/episode.json"],
        "media": [p for p, *_ in media],
        **({"supersedes": args.supersedes} if args.supersedes else {}),
        "notes": args.notes or ("Milestone 'first simulated fold' (spec 10): native renders of the scripted floating-gripper fold (decision 028)."
                  if name == "first-fold" else
                  f"Flex layering attempts (decision 028 addendum): native renders of the {what} ({args.config}, seed {args.seed})."),
    }
    with (REPO_ROOT / "experiments" / "registry.jsonl").open("a") as f:
        f.write(json.dumps(line, separators=(",", ":"), default=float) + "\n")
    print(f"wrote {raw}, media/clips/{name}-*.mp4, registry line {run_id}: {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
