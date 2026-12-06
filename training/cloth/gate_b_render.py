"""Gate B clips (spec 10; decision 029): native renders of one Gate B episode, re-run from its seed.

    MUJOCO_GL=cgl python -m training.cloth.gate_b_render --source-run RUN_ID --seed 20004 --clip-name gate-b-fold \
        --what "Gate B fold episode"

Re-runs the Gate B episode of `--seed` (training/cloth/gate_b.py: its kind, material, garment, Tier-1 start, grasp
noise and actions all come from the seed) with a frame recorder, checks that the re-run reproduces the source run's
record of that seed (the recorder only captures frames), and renders it from the top and a 3/4 view through
training/cloth/render.py's writer: raw PNG frames and MP4s to ../bimanual-fold-raw/runs/<run_id>/, curated 640 x 480
MP4s and final stills to media/clips/ with manifest rows, and one registry line (kind "study"; not a gate check).
These are native MuJoCo renders with floating grippers, not Simulo: robot-sim has no flex cloth at the pin.
`--cloth emp256_m0.5_2k_mu_mem256` renders an episode of Gate B's re-run on the training cloth (decision 037); the
default cloth's renders are as they were.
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

from training.cloth import gate_b, render, sweep  # noqa: E402
from training.cloth.scene import build_scene, config_hash  # noqa: E402
from training.cloth.scripted_fold import EpisodeRecorder, seeded_garment  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
KIND_TEXT = {"fold": "three-step fold", "pick_place": "random pick-and-place", "drop": "drop"}
COMPARED = ("rest_stretch_worst", "peak_stretch", "physics_steps")


def source_record(run_id: str, seed: int) -> dict | None:
    """The seed's line in the source run's episodes.jsonl (runs/ or ../bimanual-fold-raw/runs/), if any."""
    for root in (REPO_ROOT / "runs", (sweep._raw_root() or REPO_ROOT) / "runs"):
        p = root / run_id / "episodes.jsonl"
        if p.exists():
            for line in p.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    if int(r["seed"]) == seed:
                        return r
    return None


def reproduces(new: dict, old: dict | None) -> dict:
    """Field-by-field comparison of the re-run with the source record: equal floats, equal per-step layering."""
    if old is None:
        return {"compared": False}
    diffs = {}
    for k in COMPARED:
        a, b = new.get(k), old.get(k)
        if a != b and not (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b)):
            diffs[k] = [a, b]
    la = [s.get("layering", {}).get("fraction") for s in new.get("steps", [])]
    lb = [s.get("layering", {}).get("fraction") for s in old.get("steps", [])]
    if la != lb:
        diffs["layering_per_step"] = [la, lb]
    return {"compared": True, "identical": not diffs, "diffs": diffs}


def verdict(r: dict) -> str:
    kind = r["kind"]
    lay = [s.get("layering", {}).get("fraction") for s in r["steps"]]
    rest = f"worst stretch at rest {r['rest_stretch_worst']:.3f}x"
    if kind == "fold":
        m = r["metric"]
        return (f"seed {r['seed']}: {'success' if m['success'] else 'fail'} under spec 1's metric (IoU {m['iou']:.2f}), "
                "inside another layer after folds 1/2/3: " + " / ".join("-" if v is None else f"{100 * v:.2f}%" for v in lay)
                + f", {rest}")
    if kind == "drop":
        st = r["steps"][0] if r["steps"] else {}
        return f"seed {r['seed']}: dropped from {100 * st.get('tip_height_m', float('nan')):.0f} cm, {rest}"
    n_bi = sum(1 for s in r["steps"] if len(s.get("pick", {})) == 2)
    return f"seed {r['seed']}: {len(r['steps'])} pick-and-place primitives ({n_bi} with both grippers), {rest}"


def main(argv: list[str] | None = None) -> int:
    from tools.robot_sim import run_record_fields

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source-run", required=True, help="the Gate B run (fold or stress) the seed belongs to")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--cloth", choices=gate_b.CLOTHS, default=gate_b.GATE_CONFIG,
                    help="the cloth the source run ran (default: decision 029's Gate B cloth)")
    ap.add_argument("--clip-name", required=True)
    ap.add_argument("--what", required=True, help="what the clip shows, for captions")
    ap.add_argument("--every", type=int, default=6, help="record every N physics steps")
    ap.add_argument("--no-record", action="store_true")
    ap.add_argument("--supersedes", default=None)
    args = ap.parse_args(argv)
    seed, name = args.seed, args.cloth
    decision = "decision 029" if name == gate_b.GATE_CONFIG else "decision 037"
    if not gate_b.STAGES["fold"][0] <= seed < gate_b.STAGES["stress"][0] + gate_b.STAGES["stress"][1]:
        raise SystemExit(f"seed {seed} is not a Gate B seed")
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + "-B-gate-render"
    rec_fields = run_record_fields(REPO_ROOT)
    raw = (sweep._raw_root() or REPO_ROOT) / "runs" / run_id
    power = {"start": sweep.power_state()}
    recorder = EpisodeRecorder(every=args.every)
    t0 = time.perf_counter()
    r = gate_b.run_gate_episode(seed, recorder=recorder, name=name)
    sim_wall = time.perf_counter() - t0
    check = reproduces(r, source_record(args.source_run, seed))
    cfg, _, _ = gate_b.gate_scene(seed, name)
    scene = build_scene(seeded_garment(seed, mesh_config=sweep.candidate_mesh(name)), cfg)
    fps = 1.0 / (args.every * cfg.timestep)
    title = f"MuJoCo 3.7.0 flex shirt ({name}), floating grippers, Gate B {KIND_TEXT[r['kind']]}"
    text = verdict(r)
    clips = REPO_ROOT / "media" / "clips"
    media = []
    for view in render.VIEWS:
        n = render.write_view(scene, recorder.frames, view, title, fps, None if args.no_record else raw,
                              None if args.no_record else clips, name=args.clip_name)
        if not args.no_record:
            cap = render.CAPTION[view]
            media += [(f"../bimanual-fold-raw/runs/{run_id}/{args.clip_name}-{view}.mp4", view,
                       f"{cap}: {args.what}, {text} (raw 1280x960, {fps:.1f} fps, real time)"),
                      (f"../bimanual-fold-raw/runs/{run_id}/frames/{view}/", view, f"{cap}: raw PNG frames of the {args.what} ({n} frames)"),
                      (f"media/clips/{args.clip_name}-{view}.mp4", view, f"{cap}: {args.what}, {text} (640x480, {fps:.1f} fps, real time)"),
                      (f"media/clips/{args.clip_name}-{view}-final.png", view, f"{cap}: final state of the {args.what}, {text} (640x480 still)")]
    wall = time.perf_counter() - t0
    power["end"] = sweep.power_state()
    print(json.dumps({"verdict": text, "reproduces": check}, default=float))
    if args.no_record:
        return 0
    r.pop("grasp_log", None)
    (raw / "episode.json").write_text(json.dumps({"seed": seed, "config": name, "result": r}, indent=1, default=float) + "\n")
    with (REPO_ROOT / "media" / "manifest.csv").open("a", newline="") as f:
        w = csv.writer(f)
        for path, view, caption in media:
            cam = "native top (perspective)" if view == "top" else "native 3/4 perspective"
            w.writerow([path, now.date().isoformat(), run_id, rec_fields["bimanual_fold_commit"], rec_fields["robot_sim_commit"],
                        f"Gate B {KIND_TEXT[r['kind']]}, flex {name} ({decision})", cam, caption])
    conf = {"seed": seed, "kind": r["kind"], "candidate": name, "source_run": args.source_run, "every": args.every, "fps": fps,
            "clip_name": args.clip_name, "what": args.what, "scene_hash": cfg.hash()}
    line = {
        "run_id": run_id, "date": now.isoformat(timespec="seconds"), "kind": "study", "phase": "B", "gate": None, **rec_fields,
        "config_hash": config_hash(conf), "config": conf, "seeds": [seed], "wall_time_s": round(wall, 1), "power": power,
        "metrics": {"verdict": text, "reproduces_source": check, "metric": r["metric"], "rest_stretch_worst": r["rest_stretch_worst"],
                    "layering_per_step": [s.get("layering", {}).get("fraction") for s in r["steps"]],
                    "episode_wall_s": sim_wall, "frames": len(recorder.frames)},
        "logs": [f"../bimanual-fold-raw/runs/{run_id}/episode.json"],
        "media": [p for p, *_ in media],
        **({"supersedes": args.supersedes} if args.supersedes else {}),
        "notes": f"Gate B clip ({decision}): native renders of {args.what} (seed {seed} of {args.source_run}), re-run from its seed.",
    }
    with (REPO_ROOT / "experiments" / "registry.jsonl").open("a") as f:
        f.write(json.dumps(line, separators=(",", ":"), default=float) + "\n")
    print(f"wrote {raw}, media/clips/{args.clip_name}-*, registry line {run_id}: {text}; reproduces: {check}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
