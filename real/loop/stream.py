"""The readiness gate's replayed stream (spec 9 E4; decision 046): rendered stereo frames of one full-arm simulated
episode on a training seed, as a camera-service recording.

    python -m real.loop.stream --candidates 1000,1002,1003,1004,1005 --slug e4-stream

The episode is decision 045's full-arm executor on the training cloth (`training.executor.run`'s scene, cloth, Tier-1
start and grasp noise off; the rig-cloth arms) driven in closed loop by the loop's own policy, the plumbing stand-in
(real/loop/policy.py), observing what the real loop observes: at each observation the cloth as it lies is rendered as
decision 034's ZED Mini pair (real/stereo_render: the seed's appearance and camera-pose perturbation, HD2K, the
rendered cloth mask), the pair goes through the camera service's own processor (decision 034's frozen pipeline, with
the calibration and pose read back from the recording's own files, as `serve --source replay` loads them), and the
stand-in acts on that grid; the executor plans from the arms' configuration and the episode runs the step. So the
recording holds one frame per observation, in order, and a replay of it gives the real loop the same grids, hence the
same steps (the stand-in reads only the grid): the replay does not respond to the mock arms, but it agrees with what
they were told to do.

The rendered arms are the renderer's (models/rig's arms at their park keyframe; decision 034); the episode's arms are
rig-cloth's, also at park at every observation. Their grippers differ in the image; the cloth mask is the render's
segmentation of the cloth alone, so the grid does not see them.

Seed rule (pre-registered in docs/studies/e4-readiness.md): the candidates are decision 045's exercise seeds on which
the executor planned both arms (run 20261207-031634-D-executor-exercise), in increasing order; the stream is the
first candidate on which the stand-in's steps are all planned and run to the end. Every seed tried is recorded.
Training range only: the executor's seed guard refuses reserved seeds, Gate B's 20000-21999 and expert v1's
7000-7199.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "cgl")

import numpy as np  # noqa: E402

from real.camera.frames import StereoFrame, side_by_side  # noqa: E402
from real.camera.masks import RecordedMask  # noqa: E402
from real.camera.processor import Processor  # noqa: E402
from real.camera.recording import RecordingWriter, pose_from_json  # noqa: E402
from real.depth.calibration import ideal_calibration, load_calibration, to_conf_text  # noqa: E402
from real.loop.policy import LoopObservation, StandInPolicy  # noqa: E402
from training.expert.primitive import MAX_STEPS  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
EXERCISE_RUN = "20261207-031634-D-executor-exercise"
FRAME_INTERVAL_S = 1.0


def processor_for(w: RecordingWriter) -> Processor:
    """The camera service's processor for a replay of this recording, built from the recording's own calibration file
    and pose as `Recording.calibration()` / `Recording.pose()` and real/camera/__main__.py's `build` read them."""
    c = w.meta["calibration"]
    text = (w.root / c["file"]).read_text()
    calib = load_calibration(text, w.meta["mode"], lens_model=c.get("lens_model", "auto"), serial=c.get("serial"))
    return Processor(calib, pose_from_json(w.meta["pose"]), RecordedMask())


def episode_stream(seed: int, out: Path, policy: StandInPolicy | None = None, kin=None, execute: bool = True) -> dict:
    """Run one seed's closed-loop episode and write its recording to `out`; returns the episode's record.

    execute=False plans each step but does not run it (the cloth never moves): a cheap stream for smoke tests of the
    loop's plumbing, never the gate's."""
    from real.stereo_render import appearance as ap
    from real.stereo_render import renderer as rr
    from real.stereo_render.cloth_logs import SHIRT_TEX_M
    from training.cloth import scripted_fold as sf
    from training.cloth import sweep
    from training.cloth.grasp import GraspNoise
    from training.executor import motion as MO
    from training.executor import run as xrun
    from training.executor.episode import FullArmEpisode
    from training.executor.scene import build_arm_scene
    from training.garment.mesh import BACK

    [seed] = xrun.check_seeds([seed])
    policy = policy or StandInPolicy()
    t0 = time.perf_counter()
    cfg, script = sweep.candidate(xrun.CLOTH)
    mesh = sf.seeded_garment(seed, mesh_config=sweep.candidate_mesh(xrun.CLOTH))
    sc = build_arm_scene(mesh, cfg)
    ep = FullArmEpisode(sc, script, GraspNoise(), sf.episode_rng(seed))
    ex = MO.Executor(script, sc.park, sf.max_carry_distance(cfg, script), kin)
    rest = np.asarray(mesh.rest, np.float64)
    c = 0.5 * (rest[:, :2].min(0) + rest[:, :2].max(0))
    uv = (rest[:, :2] - c) / SHIRT_TEX_M + 0.5  # real/stereo_render/cloth_logs.py's texture layout
    uv[np.asarray(mesh.vertex_panel) == BACK, 0] += 0.5
    app = ap.sample_appearance(seed)
    record: dict = {"seed": seed, "tier1": mesh.meta["tier1"], "n_vertices": mesh.n_vertices, "steps": [],
                    "observations": [], "ok": True, "reason": None,
                    "appearance": {"table_kind": app.table_kind, "shirt_texture": app.shirt_texture,
                                   "pose_dpos_m": list(app.pose_dpos_m), "pose_drot_deg": list(app.pose_drot_deg)}}
    positions = []
    ok = ep.hold(script.start_settle, "start_settle")
    if not ok:
        return {**record, "ok": False, "reason": "start_settle failed"}
    with rr.RigStereoRenderer(np.asarray(mesh.triangles, np.int64), uv.astype(np.float32), sc.positions()) as R:
        rig = R.rig0.perturbed(app.pose_dpos_m, app.pose_drot_deg)
        R.set_camera(rig)
        R.set_appearance(app)
        R.set_step(None)
        calib = ideal_calibration("HD2K", rig.fx, rig.fx, rig.cx, rig.cy, rig.baseline_m)
        w = RecordingWriter(out, mode="HD2K", calibration_text=to_conf_text([calib], synthetic_ideal=True),
                            calibration_meta={"serial": None, "synthetic_ideal": True, "lens_model": "auto"},
                            pose=rig.pose, pose_source=f"the rendered camera of seed {seed} (perfect extrinsics)",
                            source={"kind": "render", "seed": int(seed), "decision": "034", "episode": "046 stream"},
                            max_frames=MAX_STEPS + 1,
                            notes="decision 034's rendered ZED Mini pairs of a full-arm episode (decision 045's "
                                  "executor) driven by the real loop's plumbing stand-in; one frame per observation")
        proc = None
        try:
            for k in range(MAX_STEPS + 1):
                V = sc.positions()
                positions.append(V.astype(np.float32))
                R.set_cloth(V)
                o = R.render(noise_seed=int(seed) * 100 + k)
                fr = StereoFrame(k, k * FRAME_INTERVAL_S, 0.0, side_by_side(o["left"], o["right"]), o["mask"])
                if proc is None:
                    proc = processor_for(w)
                ob = proc.process(fr, ("grid",))
                grid = ob.arrays["grid"]
                w.put(fr, grid={"mask": grid[0], "height": grid[1]}, kind="observation", block_s=120.0)
                record["observations"].append({"index": k, "cloth_cells": int((grid[0] >= 0.5).sum()),
                                               "render_s": round(o["render_s"], 3),
                                               "process_s": round(ob.timings_s.get("process", 0.0), 3)})
                lo = LoopObservation(k, grid, proc.grid_spec.to_dict(), {"index": k}, ep.current_q7(), {})
                action = policy.act(lo)
                if action.done:
                    record["done"] = action.label
                    break
                plan = ex.plan(action, ep.current_q7())
                st = {"step": k, "action": action.to_dict(), "plan_ok": plan.ok, "infeasible": plan.infeasible}
                if not plan.ok:
                    record["steps"].append(st)
                    record.update(ok=False, reason=f"step {k} infeasible: {plan.infeasible}")
                    break
                if not execute:
                    record["steps"].append({**st, "ok": True, "executed": False})
                    continue
                res = ep.execute(plan, action)
                st.update(ok=res["ok"], held=res["held"], missed=res["missed"], slipped=res["slipped"],
                          sim_s=res["sim_s"], wall_s=res["wall_s"], layering=res.get("layering"),
                          segments=[s["name"] for s in res["plan"]["segments"]])
                record["steps"].append(st)
                if not res["ok"]:
                    record.update(ok=False, reason=f"step {k} did not run to its end")
                    break
        finally:
            w.close()
    stats = ep.stats
    record.update(finite=stats["finite"], exploded=stats["exploded"], peak_stretch=stats["peak_stretch"],
                  max_speed_m_s=stats["max_speed_m_s"], sim_time_s=float(sc.data.time),
                  wall_s=time.perf_counter() - t0, frames=len(positions))
    np.savez_compressed(out.parent / f"{out.name}-cloth.npz", positions=np.stack(positions),
                        triangles=np.asarray(mesh.triangles, np.int32))
    return record


def main(argv: list[str] | None = None) -> int:
    from training.cloth import fold_rate as fr
    from training.cloth import sweep
    from training.executor import motion as MO
    from training.executor import run as xrun

    ap_ = argparse.ArgumentParser(prog="python -m real.loop.stream")
    ap_.add_argument("--candidates", required=True, help="comma-separated training seeds, in the pre-registered order")
    ap_.add_argument("--slug", default="e4-stream")
    ap_.add_argument("--max-tries", type=int, default=5)
    ap_.add_argument("--supersedes", default=None, help="run_id of the run this one corrects (experiments/README.md)")
    a = ap_.parse_args(argv)
    seeds = xrun.check_seeds([int(s) for s in a.candidates.split(",")])
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + f"-E-{a.slug}"
    raw = fr._raw_root()
    root = (raw / "runs" / run_id) if raw is not None else REPO_ROOT / "runs" / run_id
    root.mkdir(parents=True, exist_ok=False)
    rec0 = fr.record_fields()
    power = {"start": sweep.power_state()}
    t0 = time.perf_counter()
    kin = MO.Kinematics()
    tried = []
    chosen = None
    for s in seeds[: a.max_tries]:
        r = episode_stream(s, root / f"recording-{s}", kin=kin)
        tried.append(r)
        (root / f"episode-{s}.json").write_text(json.dumps(r, indent=1, default=float) + "\n")
        print(json.dumps({"seed": s, "ok": r["ok"], "reason": r["reason"], "steps": len(r["steps"]),
                          "done": r.get("done"), "wall_s": round(r.get("wall_s", 0), 1)}), flush=True)
        if r["ok"] and r.get("done") and len(r["steps"]) >= 1:
            chosen = s
            break
    wall = time.perf_counter() - t0
    power["end"] = sweep.power_state()
    summary = {"run_id": run_id, "chosen_seed": chosen, "tried": [{"seed": r["seed"], "ok": r["ok"], "reason": r["reason"],
                                                                   "steps": len(r["steps"]), "done": r.get("done")}
                                                                  for r in tried],
               "recording": f"recording-{chosen}" if chosen is not None else None, "wall_s": wall, "power": power}
    (root / "summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    cfg = {"stage": "e4-stream", "cloth": xrun.CLOTH, "candidates": seeds, "max_tries": a.max_tries,
           "policy": StandInPolicy().config(), "grasp_noise": "off", "renderer": "real.stereo_render (decision 034)",
           "pipeline": "real.camera.processor.Processor (decision 034's frozen SGBM)", "mask": "recorded (render)",
           "frame_interval_s": FRAME_INTERVAL_S, "scene": xrun.scene_record(sweep.candidate(xrun.CLOTH)[0].timestep)}
    from training.expert import run as xr

    line = {"run_id": run_id, "date": now.isoformat(timespec="seconds"), "kind": "study", "phase": "E", "gate": None,
            **rec0, "config_hash": xr.config_hash(cfg), "config": cfg, "seeds": xr.registry_seeds([r["seed"] for r in tried]),
            "wall_time_s": round(wall, 1), "power": power,
            "metrics": {"chosen_seed": chosen, "tried": summary["tried"],
                        "chosen": next(({k: r[k] for k in ("steps", "observations", "finite", "exploded", "peak_stretch",
                                                           "max_speed_m_s", "sim_time_s", "wall_s", "frames", "tier1")}
                                        for r in tried if r["seed"] == chosen), None)},
            "logs": [f"../bimanual-fold-raw/runs/{run_id}/summary.json"], "media": [],
            **({"supersedes": a.supersedes} if a.supersedes else {}),
            "notes": "Decision 046: the readiness gate's replayed stream (rendered stereo frames of a full-arm episode "
                     "driven by the plumbing stand-in, as a camera-service recording). No robot-sim code runs here; "
                     "robot_sim_commit is the lock's."}
    fr._append_registry(line)
    print(json.dumps({"run_id": run_id, "chosen_seed": chosen, "root": str(root)}), flush=True)
    return 0 if chosen is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
