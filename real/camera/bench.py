"""The camera service's registered latency run: decision 034's rendered pairs replayed through the service on loopback.

    .agent/bin/heavylock python -m real.camera.bench [--repeats 4] [--no-record]

Protocol (written before the run). Source: the evaluation run's five rendered HD2K pairs of seed 20600 (decision 034,
run 20261204-095418-E-depth-eval, the figure seed; read from its stored arrays, nothing re-rendered), as a recording in
../bimanual-fold-raw/recordings/e1-eval-20600 (made once by `from_e1_figures`, reused after). The service replays it in
step mode, looping, on an ephemeral loopback port; one synchronous client on the same machine pairs and asks for each
frame `repeats` times per request kind, after one warm-up request:

- "grid": the policy's observation, the (2, 136, 168) grid;
- "grid+preview": the grid plus the rectified left image at 1/4 scale as JPEG (an overlay for the trial protocol).

Measured per request: the client's round trip (send to the last byte decoded), and the service's own timings (grab =
reading and decoding the recording's PNG, which a live camera does not do; the pipeline's rectify, match and grid; the
mask; encoding). Overhead = round trip - grab - process, where process is the service's whole processing (rectify_view,
mask and the pipeline's rectify, match and grid); encoding, framing, transport and the client's decoding are overhead.
Bars (from spec 9 E1's 1 s per frame for a learned matcher, used here as the service's per-frame budget): median round
trip of "grid" under 1 s; median overhead under 0.15 s.
Parity: every "grid" reply equals the evaluation run's stored grid for that capture, cell for cell.

One process; OpenCV's default threads; the Mac's power state recorded. Writes runs/<run_id>/ (summary.json,
requests.jsonl), copies it to ../bimanual-fold-raw/runs/<run_id>/, and appends one registry line.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import platform
import shutil
import time
from pathlib import Path

import numpy as np

from real.camera import service as svc
from real.camera.client import CameraClient
from real.camera.masks import RecordedMask
from real.camera.processor import Processor
from real.camera.recording import E1_EVAL_RUN, Recording, from_e1_figures
from real.camera.sources import ReplaySource

REPO_ROOT = Path(__file__).resolve().parents[2]
SEED = 20600
FRAME_BAR_S = 1.0
OVERHEAD_BAR_S = 0.15
KINDS = {"grid": {"include": ["grid"]},
         "grid+preview": {"include": ["grid", "left"], "scale": 4, "image_encoding": "jpeg"}}


def _q(x, q):
    return float(np.percentile(np.asarray(x, float), q))


def _stats(x) -> dict:
    return {"median_s": _q(x, 50), "p90_s": _q(x, 90), "max_s": float(np.max(x)), "min_s": float(np.min(x)), "n": len(x)}


def main(argv: list[str] | None = None) -> int:
    from real.depth.e1_sim import power_state
    from real.stereo_render.cloth_logs import raw_runs_root
    from tools.robot_sim import _main_checkout_root, run_record_fields

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repeats", type=int, default=4)
    ap.add_argument("--no-record", action="store_true")
    args = ap.parse_args(argv)
    if not 1 <= args.repeats <= 20:
        raise SystemExit("--repeats is 1..20")
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + "-E-camera-latency"
    rec_fields = run_record_fields(REPO_ROOT)
    rec_fields["robot_sim_checkout_head"] = rec_fields["robot_sim_commit"]
    rec_fields["robot_sim_commit"] = json.loads((REPO_ROOT / "robot_sim.lock.json").read_text())["commit"]
    raw_root = raw_runs_root().parent
    rec_dir = raw_root / "recordings" / f"e1-eval-{SEED}"
    if not (rec_dir / "recording.json").exists():
        from_e1_figures(raw_runs_root() / E1_EVAL_RUN, SEED, rec_dir)
    rec = Recording(rec_dir)
    out = REPO_ROOT / "runs" / run_id
    out.mkdir(parents=True, exist_ok=True)
    power = {"start": power_state()}
    token = "bench-" + hashlib.sha256(run_id.encode()).hexdigest()[:16]  # a throwaway code for this process only
    proc = Processor(rec.calibration(), rec.pose(), RecordedMask())
    service = svc.CameraService(ReplaySource(rec, loop=True), proc, calibration_text=rec.calibration_text,
                                pairing_token=token, log=lambda s: None)
    rows: list[dict] = []
    parity = {"frames": 0, "mask_equal": 0, "height_equal": 0, "max_abs_height_diff_m": 0.0}
    t_run = time.perf_counter()
    with svc.ServiceThread(service) as st, CameraClient(st.url, token, timeout_s=60) as cam:
        cam.observe(["grid"])  # warm-up
        for kind, kw in KINDS.items():
            cam.request("replay_seek", index=0)
            for rep in range(args.repeats):
                for k in range(len(rec)):
                    o = cam.observe(**kw)
                    t = o.header["timings_s"]
                    pipeline = sum(t.get(x, 0.0) for x in ("rectify", "match", "grid"))
                    rows.append({"kind": kind, "rep": rep, "frame": o.header["frame"]["index"], "round_trip_s": o.round_trip_s,
                                 "grab_s": t["grab"], "pipeline_s": pipeline, "process_s": t["process"],
                                 "encode_s": t["encode"], "overhead_s": o.round_trip_s - t["grab"] - t["process"],
                                 "bytes": int(sum(e["nbytes"] for e in o.header["blobs"]))})
                    if kind == "grid":
                        ref = rec.grid(o.header["frame"]["index"])
                        g = o.arrays["grid"]
                        parity["frames"] += 1
                        parity["mask_equal"] += int(np.array_equal(g[0], ref["mask"]))
                        parity["height_equal"] += int(np.array_equal(g[1], ref["height"]))
                        parity["max_abs_height_diff_m"] = max(parity["max_abs_height_diff_m"],
                                                              float(np.abs(g[1] - ref["height"]).max()))
    wall = time.perf_counter() - t_run
    power["end"] = power_state()
    metrics: dict = {"kinds": {}, "parity": parity}
    for kind in KINDS:
        r = [x for x in rows if x["kind"] == kind]
        metrics["kinds"][kind] = {k: _stats([x[f"{k}_s"] for x in r]) for k in ("round_trip", "grab", "pipeline", "encode",
                                                                                 "overhead")}
        metrics["kinds"][kind]["bytes"] = int(np.median([x["bytes"] for x in r]))
    g = metrics["kinds"]["grid"]
    metrics["bars"] = {"frame_s": FRAME_BAR_S, "overhead_s": OVERHEAD_BAR_S,
                       "frame_pass": g["round_trip"]["median_s"] < FRAME_BAR_S,
                       "overhead_pass": g["overhead"]["median_s"] < OVERHEAD_BAR_S,
                       "parity_pass": parity["mask_equal"] == parity["height_equal"] == parity["frames"]}
    config = {"source": f"{E1_EVAL_RUN} figure arrays, seed {SEED} (decision 034's rendered pairs)",
              "recording": f"../bimanual-fold-raw/recordings/e1-eval-{SEED}", "repeats": args.repeats,
              "kinds": KINDS, "service": svc.CameraService.identity(), "transport": "loopback WebSocket, one client",
              "pipeline": proc.describe()["pipeline"], "machine": platform.platform()}
    with (out / "requests.jsonl").open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    (out / "summary.json").write_text(json.dumps({"run_id": run_id, "config": config, "metrics": metrics, "wall_s": wall,
                                                  "power": power}, indent=1) + "\n")
    print(json.dumps(metrics, indent=1))
    main_root = _main_checkout_root(REPO_ROOT) or REPO_ROOT
    raw = main_root.parent / "bimanual-fold-raw" / "runs" / run_id
    if raw.parent.exists():
        shutil.copytree(out, raw, dirs_exist_ok=True)
    if args.no_record:
        return 0
    line = {"run_id": run_id, "date": now.isoformat(timespec="seconds"), "kind": "bench", "phase": "E", "gate": None,
            **rec_fields, "config_hash": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
            "config": config, "seeds": [SEED], "wall_time_s": round(wall, 1), "power": power, "metrics": metrics,
            "logs": [f"../bimanual-fold-raw/runs/{run_id}/summary.json", f"../bimanual-fold-raw/runs/{run_id}/requests.jsonl"],
            "media": [],
            "notes": "E1 camera service latency on loopback (decision 034 addendum): decision 034's rendered HD2K pairs "
                     "replayed through the service; not a gate. No robot-sim code runs; robot_sim_commit is the lock's."}
    with (REPO_ROOT / "experiments" / "registry.jsonl").open("a") as fh:
        fh.write(json.dumps(line, separators=(",", ":"), default=float) + "\n")
    print(f"wrote runs/{run_id}/ and registry line {run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
