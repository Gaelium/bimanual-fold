"""Milestone capture "first two-arm motion" (spec 10): plan, simulate and render the scripted motion (decision 021).

    MUJOCO_GL=cgl python -m training.studies.two_arm_motion.run              # plan, simulate, render, record
    MUJOCO_GL=cgl python -m training.studies.two_arm_motion.run --no-record  # plan and simulate; print the metrics

Plans the motion (training.studies.two_arm_motion.plan), times it and runs it on models/rig/rig.xml's
actuators (training.studies.two_arm_motion.simulate), then replays the simulated state at 30 fps through
MuJoCo's offscreen renderer from the rig's ZED Mini left camera (prior intrinsics, rendered at 1472 x 828,
2/3 of HD2K) and from a fixed 3/4 view (1280 x 720). The arms are drawn with their CAD meshes (colliders
hidden); the nominal shirt is a 1 mm visual-only plate over its flat outline (no cloth), with the hem picks
(red) and the collar-line places (green) as discs. Writes:
- ../bimanual-fold-raw/runs/<run_id>/: unlabelled PNG frames per view (the ZED view's are the simulated
  left image), labelled full-size H.264 MP4s, motion.json (plan, schedule, metrics, per-joint tracking) and
  trajectory.npz (time, simulated qpos and commanded joints at every frame);
- media/clips/ (Git LFS): labelled 960 x 540 MP4s per view and a still per view at the middle of the carry,
  each with a row in media/manifest.csv;
- one registry line (kind "study", phase A) naming the media.

Frames are rendered and written one at a time, so memory does not grow with the motion's length.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "cgl")

import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from tools import rig_model as rmod  # noqa: E402
from training.studies.two_arm_motion import plan as P  # noqa: E402
from training.studies.two_arm_motion import simulate as S  # noqa: E402

REPO_ROOT = rmod.REPO_ROOT
SLUG = "first-two-arm-motion"
VIEWS = {
    # name: (MuJoCo camera, raw size, caption)
    "zed-left": ("zed_left", (1472, 828), "ZED Mini left camera (rig camera, HD2K prior intrinsics)"),
    "persp": ("three_quarter", (1280, 720), "3/4 view from the hem side"),
}
CLIP_SIZE = (960, 540)
THREE_QUARTER = {"pos": (-0.45, -1.15, 0.80), "lookat": (0.0, 0.02, 0.08), "fovy": 45.0}
SHIRT_RGBA = (0.93, 0.93, 0.95, 1.0)
PICK_RGBA = (0.85, 0.15, 0.15, 1.0)
PLACE_RGBA = (0.15, 0.65, 0.25, 1.0)
TITLE = "Rig model (decision 021): scripted two-arm hem fold motion, no cloth, MuJoCo 3.7.0"
QUIRK = ("the block that seems to float by each wrist is the gripper servo, which the CAD export puts in the wrist_yaw "
         "link (models/README.md)")


def _xyaxes(pos, lookat) -> list[float]:
    f = np.asarray(lookat, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f)
    x = np.cross(f, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(x, f)
    return [*x, *y]


def render_model(targets: dict | None = None) -> mujoco.MjModel:
    """rig.xml with CAD visuals, the nominal shirt plate, the pick/place discs and the 3/4 camera (visual only)."""
    from training.studies.placement.render import prism

    placement = json.loads((REPO_ROOT / "models" / "rig" / "placement.json").read_text())
    spec = rmod.with_cad_visuals(rmod.rig_spec(), rmod.load_manifest())
    wb = spec.worldbody
    v, f = prism(np.array(placement["shirt"]["nominal_outline"], float), 0.0002, 0.0012)
    spec.add_mesh(name="shirt_plate", uservert=v.flatten().tolist(), userface=f.flatten().tolist())
    wb.add_geom(name="shirt_plate", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="shirt_plate", rgba=SHIRT_RGBA,
                contype=0, conaffinity=0, mass=0, density=0)
    tg = targets or P.hem_targets(placement)
    for pre, t in tg.items():
        for kind, rgba in (("pick", PICK_RGBA), ("place", PLACE_RGBA)):
            wb.add_geom(name=f"{pre}{kind}_marker", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.009, 0.0004, 0],
                        pos=[float(t[kind][0]), float(t[kind][1]), 0.0016], rgba=rgba, contype=0, conaffinity=0, mass=0, density=0)
    tq = THREE_QUARTER
    wb.add_camera(name="three_quarter", pos=list(tq["pos"]), xyaxes=_xyaxes(tq["pos"], tq["lookat"]), fovy=tq["fovy"])
    return spec.compile()


def _label(img: np.ndarray, text: str, sub: str) -> np.ndarray:
    from training.cloth.render import _label as label

    return label(img, text, sub)


def _writer(path: Path, size: tuple[int, int], fps: float) -> cv2.VideoWriter:
    from training.cloth.render import _mp4_writer

    return _mp4_writer(path, size, fps)


def render_view(m: mujoco.MjModel, frames: list[S.Frame], view: str, raw: Path | None, clips: Path | None,
                still_time: float, fps: float) -> int:
    """Render one view frame by frame: unlabelled PNGs and a labelled MP4 at the raw size under `raw`, a labelled
    CLIP_SIZE MP4 and the still nearest still_time under `clips` (either None to skip). Returns the frame count."""
    cam, size, _ = VIEWS[view]
    d = mujoco.MjData(m)
    raw_vw = _writer(raw / f"{SLUG}-{view}.mp4", size, fps) if raw is not None else None
    clip_vw = _writer(clips / f"{SLUG}-{view}.mp4", CLIP_SIZE, fps) if clips is not None else None
    if raw is not None:
        (raw / "frames" / view).mkdir(parents=True, exist_ok=True)
    still_i = int(np.argmin([abs(f.time - still_time) for f in frames]))
    n = 0
    r = mujoco.Renderer(m, size[1], size[0])
    try:
        for i, f in enumerate(frames):
            d.qpos[:] = f.qpos
            mujoco.mj_forward(m, d)
            r.update_scene(d, camera=cam)
            img = r.render()[:, :, ::-1]
            lab = _label(img, TITLE, f"t = {f.time:5.2f} s   {f.stage}")
            if raw is not None:
                cv2.imwrite(str(raw / "frames" / view / f"{i:05d}.png"), img)
                raw_vw.write(lab)
            if clips is not None:
                small = cv2.resize(lab, CLIP_SIZE, interpolation=cv2.INTER_AREA)
                clip_vw.write(small)
                if i == still_i:
                    cv2.imwrite(str(clips / f"{SLUG}-{view}-carry.png"), small)
            n = i + 1
    finally:
        r.close()
        for vw in (raw_vw, clip_vw):
            if vw is not None:
                vw.release()
    return n


def config() -> dict:
    return {"plan": P.config(), "timing": {"v_peak_rad_s": S.V_PEAK_RAD_S, "t_min_s": S.T_MIN_S, "hold_start_s": S.HOLD_START_S,
                                           "hold_end_s": S.HOLD_END_S, "dwell_s": S.DWELL_S, "profile": "minimum jerk"},
            "fps": S.FPS, "views": {k: {"camera": v[0], "size": list(v[1])} for k, v in VIEWS.items()},
            "three_quarter": {k: list(v) if isinstance(v, tuple) else v for k, v in THREE_QUARTER.items()},
            "clip_size": list(CLIP_SIZE), "rig_xml_sha256": rmod.file_sha256(rmod.RIG_XML),
            "rig_json_sha256": rmod.file_sha256(rmod.RIG_JSON)}


def config_hash(conf: dict) -> str:
    return hashlib.sha256(json.dumps(conf, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def verdict_text(check: dict, metrics: dict) -> str:
    """The one-line result in the clip captions: the plan check, the tracking and every contact count by kind
    (arm-table contacts would fail S3 in a gate episode unless they are a scoop's lower fingertip)."""
    return (f"plan check {'PASS' if check['ok'] else 'FAIL'} (arm-arm >= {check['min_arm_arm_m'] * 1000:.0f} mm), "
            f"tracking max {max(metrics['tracking_max_abs_error_rad'].values()):.3f} rad, "
            f"TCP max {max(metrics['tcp_max_error_mm'].values()):.0f} mm, "
            f"{metrics['arm_table_contacts']} arm-table / {metrics['arm_arm_contacts']} arm-arm / "
            f"{metrics['arm_platform_contacts']} arm-platform step-contacts")


def main(argv: list[str] | None = None) -> int:
    from tools.robot_sim import _main_checkout_root, run_record_fields

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-record", action="store_true", help="plan and simulate only; print the metrics")
    ap.add_argument("--supersedes", default=None, help="run_id this run corrects (experiments/README.md, Corrections)")
    args = ap.parse_args(argv)
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + "-A-two-arm-motion"
    rec_fields = run_record_fields(REPO_ROOT)
    t0 = time.perf_counter()
    plan = P.plan_motion()
    plan_wall = time.perf_counter() - t0
    sch = S.schedule(plan.segments)
    t1 = time.perf_counter()
    sim = S.simulate(sch)
    sim_wall = time.perf_counter() - t1
    summary = P.plan_summary(plan)
    verdict = verdict_text(plan.check, sim.metrics)
    print(verdict)
    if args.no_record:
        print(json.dumps({"plan": summary, "metrics": sim.metrics}, indent=1, default=float))
        return 0
    main_root = _main_checkout_root(REPO_ROOT) or REPO_ROOT
    raw = main_root.parent / "bimanual-fold-raw" / "runs" / run_id
    raw.mkdir(parents=True, exist_ok=True)
    clips = REPO_ROOT / "media" / "clips"
    carry = next(st for st in sch.stages if st.name.startswith("carry"))
    still_time = carry.t0 + carry.T / 2
    m = render_model()
    t2 = time.perf_counter()
    media: list[tuple[str, str, str]] = []  # (path, view, caption)
    dur = f"{sch.duration:.1f} s, {S.FPS} fps, real time"
    for view, (_, size, cap) in VIEWS.items():
        n = render_view(m, sim.frames, view, raw, clips, still_time, S.FPS)
        media += [
            (f"../bimanual-fold-raw/runs/{run_id}/{SLUG}-{view}.mp4", view,
             f"{cap}: first two-arm motion, park -> hem corners -> collar line -> park, on the rig's actuators; {verdict} (raw {size[0]}x{size[1]}, {dur})"),
            (f"../bimanual-fold-raw/runs/{run_id}/frames/{view}/", view,
             f"{cap}: unlabelled PNG frames of the first two-arm motion ({n} frames, {size[0]}x{size[1]})"),
            (f"media/clips/{SLUG}-{view}.mp4", view,
             f"{cap}: first two-arm motion, park -> hem corners -> collar line -> park, scripted (no cloth); {verdict}; "
             f"{QUIRK} ({CLIP_SIZE[0]}x{CLIP_SIZE[1]}, {dur})"),
            (f"media/clips/{SLUG}-{view}-carry.png", view,
             f"{cap}: both arms mid-carry, hem corners on the way to the collar line (t = {still_time:.1f} s; {CLIP_SIZE[0]}x{CLIP_SIZE[1]} still)"),
        ]
    render_wall = time.perf_counter() - t2
    stages = [{"name": st.name, "t0_s": round(st.t0, 4), "T_s": round(st.T, 4), "knots": {p: len(k) for p, k in st.knots.items()},
               "path_inf_norm_rad": {p: round(v, 4) for p, v in st.path_len.items()}} for st in sch.stages]
    (raw / "motion.json").write_text(json.dumps({"run_id": run_id, "plan": summary, "stages": stages, "metrics": sim.metrics,
                                                  "tracking_per_joint": sim.per_joint}, indent=1, default=float) + "\n")
    np.savez_compressed(raw / "trajectory.npz", time=np.array([f.time for f in sim.frames]),
                        qpos=np.array([f.qpos for f in sim.frames]),
                        q_cmd=np.array([np.r_[f.q_cmd["left_"], f.q_cmd["right_"]] for f in sim.frames]),
                        stage=np.array([f.stage for f in sim.frames]))
    with (REPO_ROOT / "media" / "manifest.csv").open("a", newline="") as fh:
        w = csv.writer(fh)
        for path, view, caption in media:
            camname = "native ZED Mini left (HD2K prior intrinsics)" if view == "zed-left" else "native 3/4 perspective"
            w.writerow([path, now.date().isoformat(), run_id, rec_fields["bimanual_fold_commit"], rec_fields["robot_sim_commit"],
                        "rig model, scripted two-arm motion (decision 021)", camname, caption])
    conf = config()
    wall = time.perf_counter() - t0
    line = {
        "run_id": run_id, "date": now.isoformat(timespec="seconds"), "kind": "study", "phase": "A", "gate": None, **rec_fields,
        "config_hash": config_hash(conf), "config": conf, "seeds": [], "wall_time_s": round(wall, 1),
        "metrics": {
            "plan_ok": plan.check["ok"], "plan_min_arm_arm_m": plan.check["min_arm_arm_m"], "plan_min_table_m": plan.check["min_table_m"],
            "plan_min_platform_m": plan.check["min_platform_m"], "plan_samples": plan.check["samples"],
            "grasps": {p: {"pick": g["pick"]["family"] + f"@{g['pick']['psi_deg']:g}", "place": g["place"]["family"] + f"@{g['place']['psi_deg']:g}"}
                       for p, g in summary["grasps"].items()},
            **{k: v for k, v in sim.metrics.items() if k not in ("steps", "timestep_s")},
            "plan_wall_s": round(plan_wall, 1), "sim_wall_s": round(sim_wall, 2), "render_wall_s": round(render_wall, 1),
        },
        "logs": [f"../bimanual-fold-raw/runs/{run_id}/motion.json", f"../bimanual-fold-raw/runs/{run_id}/trajectory.npz"],
        "media": [p for p, *_ in media],
        **({"supersedes": args.supersedes} if args.supersedes else {}),
        "notes": ("Milestone 'first two-arm motion' (spec 10): scripted park -> hem corners -> collar line -> park on the "
                  "rig model (decision 021), planned with decision 006's IK and sweep-bounded check, run on the rig's "
                  "position servos. No cloth: the shirt is a visual plate."),
    }
    with (REPO_ROOT / "experiments" / "registry.jsonl").open("a") as fh:
        fh.write(json.dumps(line, separators=(",", ":"), default=float) + "\n")
    print(f"wrote {raw}, media/clips/{SLUG}-*, registry line {run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
