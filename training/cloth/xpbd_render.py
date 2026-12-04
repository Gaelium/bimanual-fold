"""Renders of the XPBD backend (decision 030): its first simulated fold, and a flex vs XPBD side-by-side hem fold.

    MUJOCO_GL=cgl ROBOT_SIM_DIR=... python -m training.cloth.xpbd_render --seed 1000 --config s40_cal \
        [--flex-config elliptic_margin] [--source-run RUN_ID]

Runs one seeded episode on robot-sim's XPBD cloth through `xpbd-serve`
(training.cloth.xpbd_episode, every `--every` XPBD steps recorded) and draws
each frame with MuJoCo's offscreen renderer: the XPBD positions are written
into a flex scene built for the same placed garment (decision 028's scene,
used for drawing only: nothing is stepped), the floating grippers at the
server's TCP poses. Views:

- `rigtop`: the rig's top camera (models/rig/camera.json): the left optical
  centre, straight down, collar up, the prior intrinsics' vertical field of
  view, 16:9;
- `persp`: the flex renders' 3/4 view (training.cloth.render.VIEWS).

The first-fold clips run from the start settle to the end of the first fold
step (its settle included). With `--source-run`, the frame-logged episode is
compared with the same seed and candidate in that recorded run (one command
per fold step, no frame log): the steps reached, the explosion and the
layering after each fold go into the registry line and the captions.

The side-by-side re-runs the same seed's flex episode (`--flex-config`, the
flex study's recommended elliptic_margin by default: decision 027's mesh, the
same vertices as the XPBD garment) and shows its hem fold (and final settle)
beside XPBD's, both in the 3/4 view, aligned at the hem fold's start, at the
XPBD frame rate.

Writes raw PNG frames and full-size MP4s to ../bimanual-fold-raw/runs/<run_id>/,
curated MP4s and final stills to media/clips/ (Git LFS) with manifest rows, and
one registry line. Frames are drawn one at a time (generators, streamed to the
writers), so memory grows only with the recorded positions (vertices x frames).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "cgl")

import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from training.cloth import render as flex_render  # noqa: E402
from training.cloth.scene import build_scene, config_hash  # noqa: E402
from training.cloth.scripted_fold import EpisodeRecorder, episode_rng, run_episode, seeded_garment  # noqa: E402
from training.cloth.sweep import candidate as flex_candidate, candidate_mesh, power_state  # noqa: E402
from training.cloth.xpbd_client import XpbdServer, robot_sim_env_dir  # noqa: E402
from training.cloth.xpbd_episode import FrameLog, XpbdBatch  # noqa: E402
from training.cloth.xpbd_sweep import candidate as xpbd_candidate  # noqa: E402
from training.garment.export import flex_qpos_addresses  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
CAMERA_JSON = REPO_ROOT / "models" / "rig" / "camera.json"
GRIPPER_ANGLE = {"open": 0.5, "closed": 1.11}  # training.cloth.scene GRIPPER_OPEN_RAD / GRIPPER_CLOSED_RAD
HEM_PHASES = ("hem_up", "final_settle")


def rig_top_view() -> dict:
    """The rig camera as a MuJoCo free camera: position, straight down, vertical field of view, aspect."""
    cam = json.loads(CAMERA_JSON.read_text())
    c = cam["pose"]["left_optical_centre_m"]
    r = np.array(cam["pose"]["R_world_from_camera"], dtype=float)
    if not np.allclose(r, [[1, 0, 0], [0, -1, 0], [0, 0, -1]]):
        raise ValueError("camera.json is no longer straight down with image x along +x; update rig_top_view")
    w, h = cam["capture"]["width"], cam["capture"]["height"]
    fy = cam["intrinsics_prior"]["fy"]
    return {"lookat": (c[0], c[1], 0.0), "distance": float(c[2]), "azimuth": 90.0, "elevation": -90.0,
            "fovy_deg": math.degrees(2 * math.atan(h / 2 / fy)), "size": (w // 2, h // 2), "source": str(CAMERA_JSON.relative_to(REPO_ROOT))}


def views() -> dict[str, dict]:
    lookat, dist, az, el = flex_render.VIEWS["persp"]
    return {"rigtop": rig_top_view(),
            "persp": {"lookat": lookat, "distance": dist, "azimuth": az, "elevation": el, "fovy_deg": None, "size": (1280, 960)}}


CAPTION = {"rigtop": "Rig top camera (camera.json)", "persp": "3/4 view"}


def _cam(v: dict) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = v["lookat"]
    cam.distance = v["distance"]
    cam.azimuth = v["azimuth"]
    cam.elevation = v["elevation"]
    return cam


def _quat_to_mat(q) -> np.ndarray:
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, dtype=float))
    return m.reshape(3, 3)


class XpbdPainter:
    """Writes XPBD frames into a flex scene built for the same placed garment (drawing only)."""

    def __init__(self, scene):
        self.scene = scene
        m = scene.model
        fid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, "shirt")
        adr, num = int(m.flex_vertadr[fid]), int(m.flex_vertnum[fid])
        self.qadr = flex_qpos_addresses(m, "shirt")
        self.body_pos = m.body_pos[m.flex_vertbodyid[adr:adr + num]].copy()

    def __call__(self, f: dict) -> None:
        d = self.scene.data
        d.qpos[self.qadr] = np.asarray(f["x"], dtype=float) - self.body_pos
        for g, pose in (f.get("grippers") or {}).items():
            if pose:
                self.scene.set_gripper(g, np.asarray(pose["pos"], float), _quat_to_mat(pose["quat"]),
                                       GRIPPER_ANGLE.get((f.get("jaw") or {}).get(g), 0.5))
        mujoco.mj_forward(self.scene.model, d)


def flex_painter(scene):
    def paint(f: dict) -> None:
        d = scene.data
        d.qpos[:] = f["qpos"]
        d.mocap_pos[:] = f["mocap_pos"]
        d.mocap_quat[:] = f["mocap_quat"]
        mujoco.mj_forward(scene.model, d)
    return paint


def draw(scene, paint, frames, view: dict, size: tuple[int, int], title: str, t0: float = 0.0):
    """Yield the labelled BGR image of each frame, one at a time."""
    m = scene.model
    fovy0 = float(m.vis.global_.fovy)
    if view.get("fovy_deg"):
        m.vis.global_.fovy = view["fovy_deg"]
    r = mujoco.Renderer(m, size[1], size[0])
    cam, opt = _cam(view), mujoco.MjvOption()
    try:
        for f in frames:
            paint(f)
            r.update_scene(scene.data, cam, opt)
            img = r.render()[:, :, ::-1]
            sub = f"t = {f['time'] - t0:5.2f} s   {f['phase'].replace(':', ' ')}"
            if "max_edge_stretch" in f:
                sub += f"   max edge stretch {f['max_edge_stretch']:.2f}" + ("  EXPLODED" if f.get("exploded") else "")
            yield flex_render._label(img, title, sub)
    finally:
        r.close()
        m.vis.global_.fovy = fovy0


def stream(images, raw_dir: Path | None, clip_dir: Path | None, name: str, big: tuple[int, int], small: tuple[int, int],
           fps: float) -> int:
    """Write images to raw PNGs + MP4 (`big`) and a curated MP4 + final still (`small`). Returns the frame count."""
    raw_vw = flex_render._mp4_writer(raw_dir / f"{name}.mp4", big, fps) if raw_dir is not None else None
    clip_vw = flex_render._mp4_writer(clip_dir / f"{name}.mp4", small, fps) if clip_dir is not None else None
    if raw_dir is not None:
        (raw_dir / "frames" / name).mkdir(parents=True, exist_ok=True)
    n, last = 0, None
    try:
        for i, img in enumerate(images):
            n = i + 1
            if img.shape[1::-1] != big:
                img = cv2.resize(img, big, interpolation=cv2.INTER_AREA)
            if raw_vw is not None:
                cv2.imwrite(str(raw_dir / "frames" / name / f"{i:05d}.png"), img)
                raw_vw.write(img)
            last = cv2.resize(img, small, interpolation=cv2.INTER_AREA)
            if clip_vw is not None:
                clip_vw.write(last)
    finally:
        for vw in (raw_vw, clip_vw):
            if vw is not None:
                vw.release()
    if clip_dir is not None and last is not None:
        cv2.imwrite(str(clip_dir / f"{name}-final.png"), last)
    return n


def aligned(frames_a: list[dict], frames_b: list[dict], fps: float) -> list[tuple[dict, dict]]:
    """Pairs of frames at times k / fps from each list's first frame (each holds its last frame once it ends)."""
    ta = np.array([f["time"] for f in frames_a]) - frames_a[0]["time"]
    tb = np.array([f["time"] for f in frames_b]) - frames_b[0]["time"]
    n = int(math.floor(max(ta[-1], tb[-1]) * fps)) + 1
    out = []
    for k in range(n):
        t = k / fps
        ia = min(int(np.searchsorted(ta, t + 1e-9, side="right")) - 1, len(ta) - 1)
        ib = min(int(np.searchsorted(tb, t + 1e-9, side="right")) - 1, len(tb) - 1)
        out.append((frames_a[max(ia, 0)], frames_b[max(ib, 0)]))
    return out


def first_fold_frames(frames: list[dict], first_step: str) -> list[dict]:
    """The start settle and the first fold step's frames (phases `<step>:<phase>`)."""
    return [f for f in frames if f["phase"] == "start_settle" or f["phase"].startswith(first_step + ":")]


def compare_with_source(ep: dict, src: dict | None) -> dict | None:
    """How the frame-logged episode compares with the recorded one-command episode of the same seed and candidate."""
    if src is None:
        return None

    def lay(r):
        return [s.get("layering", {}).get("fraction") for s in r["steps"]]

    def boom(r):
        return r["steps"][-1]["step"] if r.get("exploded") and r["steps"] else ("start_settle" if r.get("exploded") else None)

    la, lb = lay(ep), lay(src)
    same_steps = [s["step"] for s in ep["steps"]] == [s["step"] for s in src["steps"]]
    return {"same_steps": same_steps, "same_explosion": boom(ep) == boom(src), "exploded_in": boom(ep),
            "source_exploded_in": boom(src),
            "layering_abs_diff": [None if a is None or b is None else abs(a - b) for a, b in zip(la, lb)],
            "first_fold_identical": bool(la) and bool(lb) and la[0] is not None and la[0] == lb[0],
            "identical": same_steps and boom(ep) == boom(src) and la == lb}


def source_episode(run_id: str | None, seed: int, config: str) -> dict | None:
    if run_id is None:
        return None
    from tools.robot_sim import _main_checkout_root

    for root in (REPO_ROOT / "runs" / run_id, (_main_checkout_root(REPO_ROOT) or REPO_ROOT).parent / "bimanual-fold-raw" / "runs" / run_id):
        f = root / "episodes.jsonl"
        if f.is_file():
            for line in f.open():
                r = json.loads(line)
                if r.get("seed") == seed and r.get("config") == config:
                    return r
            raise SystemExit(f"{f} has no episode for seed {seed}, candidate {config}")
    raise SystemExit(f"no episodes.jsonl for --source-run {run_id}")


def run_xpbd(seed: int, config: str, every: int, work: Path, tuck: bool = True) -> tuple[dict, list[dict], float]:
    cfg, script = xpbd_candidate(config)
    fl = FrameLog(env=0, every_steps=every)
    t0 = time.perf_counter()
    with XpbdServer.start(robot_sim_env_dir(), max_envs=1, stderr_path=work / "server.err") as srv:
        srv.open(envs=1, **cfg.open_fields())
        b = XpbdBatch(srv, [seed], cfg, script, tuck=tuck, work_dir=work, frames=fl)
        ep = b.run()[0]
    return ep, fl.frames, time.perf_counter() - t0


def main(argv: list[str] | None = None) -> int:
    from tools.robot_sim import _main_checkout_root, run_record_fields

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--config", default="s40_cal", help="XPBD candidate (training.cloth.xpbd_sweep.CANDIDATES)")
    ap.add_argument("--flex-config", default="elliptic_margin", help="flex candidate for the side-by-side")
    ap.add_argument("--every", type=int, default=2, help="record every N XPBD steps (dt 1/60 s: 2 is 30 fps)")
    ap.add_argument("--source-run", default=None)
    ap.add_argument("--no-record", action="store_true")
    args = ap.parse_args(argv)
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + "-B-xpbd-render"
    rec = run_record_fields(REPO_ROOT)
    raw = (_main_checkout_root(REPO_ROOT) or REPO_ROOT).parent / "bimanual-fold-raw" / "runs" / run_id
    work = REPO_ROOT / "runs" / run_id / "work"
    work.mkdir(parents=True, exist_ok=True)
    power = {"start": power_state()}
    t0 = time.perf_counter()
    xcfg, _ = xpbd_candidate(args.config)
    src = source_episode(args.source_run, args.seed, args.config)
    ep, xframes, x_wall = run_xpbd(args.seed, args.config, args.every, work)
    match = compare_with_source(ep, src)
    first = ep["steps"][0]["step"] if ep["steps"] else None
    fps = 1.0 / (args.every * xcfg.dt)
    fcfg, fscript = flex_candidate(args.flex_config)
    if candidate_mesh(args.flex_config) is not None:
        raise SystemExit("the side-by-side needs a flex candidate on decision 027's default mesh (the XPBD garment's)")
    mesh = seeded_garment(args.seed, tuck=True)
    scene = build_scene(mesh, fcfg)
    paint = XpbdPainter(scene)
    rec_f = EpisodeRecorder(every=max(1, round(1.0 / (fps * fcfg.timestep))))
    t_f = time.perf_counter()
    fres = run_episode(mesh, fcfg, fscript, rng=episode_rng(args.seed), recorder=rec_f)
    f_wall = time.perf_counter() - t_f
    fscene = build_scene(mesh, fcfg)
    lay = [s.get("layering", {}).get("fraction") for s in ep["steps"]]
    m = ep["metric"]
    verdict = (f"seed {args.seed}: " + ("exploded (edge stretch >= 2) in the " + ep["steps"][-1]["step"] + " fold"
                                        if ep["exploded"] else
                                        f"IoU {m['iou']:.2f}, {'success' if m['success'] else 'fail'} under spec 1's metric")
               + ", inside another layer after folds: " + " / ".join("-" if v is None else f"{100 * v:.1f}%" for v in lay))
    if match is not None:
        verdict += (f"; the recorded run {args.source_run} " + ("gives the same episode" if match["identical"] else
                    "gives the same first fold, then differs" if match["first_fold_identical"] else "differs from the first fold on"))
    first_verdict = (f"seed {args.seed}, inside another layer after the first fold: "
                     + ("exploded" if not lay or lay[0] is None else f"{100 * lay[0]:.1f}%")
                     + ("" if match is None else f" ({'same as' if match['first_fold_identical'] else 'differs from'} the recorded run {args.source_run})"))
    title = f"XPBD (robot-sim xpbd-serve, {args.config}), floating grippers, scripted fold"
    vs = views()
    clips = None if args.no_record else REPO_ROOT / "media" / "clips"
    rawd = None if args.no_record else raw
    media: list[tuple[str, str, str]] = []
    for vname, v in vs.items():
        name = f"xpbd-first-fold-{vname}"
        size = v["size"]
        small = (640, 360) if vname == "rigtop" else (640, 480)
        ff = first_fold_frames(xframes, first) if first else xframes
        n = stream(draw(scene, paint, ff, v, size, title), rawd, clips, name, size, small, fps)
        media += [(f"../bimanual-fold-raw/runs/{run_id}/{name}.mp4", vname, f"{CAPTION[vname]}: XPBD's first simulated fold, {first_verdict} (raw {size[0]}x{size[1]}, {fps:.0f} fps, real time)"),
                  (f"../bimanual-fold-raw/runs/{run_id}/frames/{name}/", vname, f"{CAPTION[vname]}: raw PNG frames of XPBD's first simulated fold ({n} frames)"),
                  (f"media/clips/{name}.mp4", vname, f"{CAPTION[vname]}: XPBD's first simulated fold, {first_verdict} ({small[0]}x{small[1]}, {fps:.0f} fps, real time)"),
                  (f"media/clips/{name}-final.png", vname, f"{CAPTION[vname]}: last frame of XPBD's first simulated fold, {first_verdict} ({small[0]}x{small[1]} still)")]
    # side-by-side hem fold, 3/4 view
    xh = [f for f in xframes if f["phase"].startswith(HEM_PHASES)]
    fh = [f for f in rec_f.frames if f["phase"].startswith(HEM_PHASES)]
    flay = [s.get("layering", {}).get("fraction") for s in fres["steps"]]
    fm = fres["metric"]
    fverdict = (f"IoU {fm['iou']:.2f}, {'success' if fm['success'] else 'fail'}, inside another layer after the hem fold "
                + ("-" if len(flay) < 3 or flay[2] is None else f"{100 * flay[2]:.1f}%"))
    side = None
    if xh and fh:
        pv = vs["persp"]
        half = (640, 480)
        pairs = aligned(fh, xh, fps)
        fl_title = f"MuJoCo 3.7.0 flex ({args.flex_config})"
        xp_title = f"XPBD ({args.config})"
        t_f0, t_x0 = fh[0]["time"], xh[0]["time"]

        def both():
            fa = draw(fscene, flex_painter(fscene), (a for a, _ in pairs), pv, half, fl_title, t_f0)
            xb = draw(scene, paint, (b for _, b in pairs), pv, half, xp_title, t_x0)
            for ia, ib in zip(fa, xb):
                yield np.hstack([ia, ib])

        side = "flex-vs-xpbd-hem-persp"
        n = stream(both(), rawd, clips, side, (1280, 480), (1280, 480), fps)
        hem_x = "exploded" if ep["exploded"] and ep["steps"][-1]["step"] == "hem_up" else (
            "-" if len(lay) < 3 or lay[2] is None else f"inside another layer {100 * lay[2]:.1f}%")
        cap = (f"3/4 view, side by side from the hem fold's start, seed {args.seed}: flex {args.flex_config} ({fverdict}) and "
               f"XPBD {args.config} ({hem_x if len(ep['steps']) == 3 else 'did not reach the hem fold: ' + verdict})")
        media += [(f"../bimanual-fold-raw/runs/{run_id}/{side}.mp4", "persp", f"{cap} (raw 1280x480, {fps:.0f} fps, real time)"),
                  (f"../bimanual-fold-raw/runs/{run_id}/frames/{side}/", "persp", f"raw PNG frames of the flex vs XPBD hem fold ({n} frames)"),
                  (f"media/clips/{side}.mp4", "persp", f"{cap} (1280x480, {fps:.0f} fps, real time)"),
                  (f"media/clips/{side}-final.png", "persp", f"{cap}: last frame (1280x480 still)")]
    wall = time.perf_counter() - t0
    power["end"] = power_state()
    print(verdict, "| flex:", fverdict, "| side-by-side:", side)
    if args.no_record:
        return 0
    raw.mkdir(parents=True, exist_ok=True)
    for r in (ep, fres):
        r.pop("grasp_log", None)
    (raw / "episodes.json").write_text(json.dumps({"seed": args.seed, "xpbd_config": args.config, "xpbd": ep,
                                                   "flex_config": args.flex_config, "flex": fres}, indent=1, default=float) + "\n")
    with (REPO_ROOT / "media" / "manifest.csv").open("a", newline="") as f:
        w = csv.writer(f)
        for path, vname, caption in media:
            cam = "rig top camera (models/rig/camera.json, prior intrinsics)" if vname == "rigtop" else "native 3/4 perspective"
            scene_desc = ("flex vs XPBD scripted hem fold (decision 030)" if path.split("/")[-1].startswith("flex-vs") or "/flex-vs" in path
                          else f"XPBD scripted fold, candidate {args.config} (decision 030)")
            w.writerow([path, now.date().isoformat(), run_id, rec["bimanual_fold_commit"], rec["robot_sim_commit"], scene_desc, cam, caption])
    conf = {"seed": args.seed, "xpbd_candidate": args.config, "xpbd": xcfg.to_dict(), "flex_candidate": args.flex_config,
            "flex_scene_hash": fcfg.hash(), "every_xpbd_steps": args.every, "fps": fps,
            "views": {k: {kk: (list(vv) if isinstance(vv, tuple) else vv) for kk, vv in v.items()} for k, v in vs.items()},
            "source_run": args.source_run}
    line = {"run_id": run_id, "date": now.isoformat(timespec="seconds"), "kind": "study", "phase": "B", "gate": None, **rec,
            "config_hash": config_hash(conf), "config": conf, "seeds": [args.seed], "wall_time_s": round(wall, 1), "power": power,
            "metrics": {"xpbd": {"metric": m, "exploded": ep["exploded"], "peak_stretch": ep["peak_stretch"], "layering_per_fold": lay,
                                 "frames": len(xframes), "episode_wall_s_frame_logged": x_wall, "source_run_comparison": match},
                        "flex": {"metric": fm, "layering_per_fold": flay, "episode_wall_s": f_wall}},
            "logs": [f"../bimanual-fold-raw/runs/{run_id}/episodes.json"], "media": [p for p, *_ in media],
            "notes": "XPBD renders (decision 030): the first simulated XPBD fold (rig top camera and 3/4 view) and a flex vs XPBD "
                     "hem fold side by side for the video beat 'the cloth solver that could not train and the bake-off that replaced it'."}
    with (REPO_ROOT / "experiments" / "registry.jsonl").open("a") as f:
        f.write(json.dumps(line, separators=(",", ":"), default=float) + "\n")
    print(f"wrote {raw}, media/clips/xpbd-first-fold-*, registry line {run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
