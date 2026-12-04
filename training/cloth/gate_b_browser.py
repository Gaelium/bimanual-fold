"""Gate B, Browser: an upper bound for flex, which Simulo does not have (decision 029).

    ROBOT_SIM_DIR=<robot-sim at the pin, with node_modules> python -m training.cloth.gate_b_browser [--episodes 5]

Spec 6's Browser check asks for "the two-arm fold scene at >= 0.5x real time in Chrome". Simulo at the pin has no flex
cloth, so the check cannot run on flex; this run measures an upper bound instead (decision 029, Connor's answers round):

1. **Native, one process.** The real-time factor of whole Gate B fold episodes (the first `--episodes` fold seeds,
   20000 on: decision 028's floating-gripper fold scene with flex `emp256_m0.5_2k`, the seed's garment, start and
   material), one after the other in this one process, with no other heavy job running (the run takes the heavy lock).
   The machine need not be idle otherwise: the run records the load average and the power state at its start and end.
   Run 20261203-164259-B-gate-browser started on battery at load averages 2.83 / 9.55 / 13.29, just after the depth
   run. Simulated time over the wall time of the stepping (the episodes' own `rtf`, which leaves out the scene build).
   No arms: no full-arm cloth scene exists; arms would add bodies and contacts to every step.
2. **WASM, the same model and states.** The first episode's compiled model is exported (`MjSpec.to_xml` plus the
   repaired `flex_bending`, which the XML cannot carry) and, from `--states` states captured along that episode (its
   qpos, qvel, warm start and gripper poses; the attachments released), `--reps` x `--steps` mj_step calls are timed
   per state, each repetition from the state itself so both engines step through the same contacts, on
   the npm @mujoco/mujoco engine that Simulo's worker runs (robot-sim's node_modules, single-threaded build) under Node
   (training/cloth/wasm_step_bench.mjs), and on native MuJoCo with the same XML, for the ratio.

Chrome runs the same single-threaded WASM step plus rendering, so if both factors are below 0.5x the browser bar is out
of reach for this cloth, and the registry line decides B-browser (a FAIL). A bound at or above 0.5x cannot pass the bar,
so its line decides nothing: gate None, "decides": "nothing" (`browser_gate`). Writes runs/<run_id>/summary.json,
model.xml and the inputs, copies them to ../bimanual-fold-raw/runs/<run_id>/, one registry line. One process (plus
Node); arrays sized by the model.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from training.cloth import gate_b, sweep
from training.cloth import scripted_fold as sf
from training.cloth.scene import build_scene, config_hash

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_JS = Path(__file__).with_name("wasm_step_bench.mjs")
BROWSER_BAR = 0.5  # spec 6: >= 0.5x real time in Chrome
FIRST_SEED = gate_b.STAGES["fold"][0]
MAX_STATES = 64  # bound on the captured states (memory: MAX_STATES x the model's state size)


@dataclass
class StateRecorder(sf.EpisodeRecorder):
    """Captures the full state every `every` physics steps (recording changes nothing: tests/test_gate_b.py)."""

    limit: int = MAX_STATES

    def capture(self, scene, phase: str) -> None:
        if len(self.frames) >= self.limit:
            return
        d = scene.data
        self.frames.append({"time": float(d.time), "phase": phase, "qpos": d.qpos.copy(), "qvel": d.qvel.copy(),
                            "qacc_warmstart": d.qacc_warmstart.copy(), "mocap_pos": d.mocap_pos.copy(),
                            "mocap_quat": d.mocap_quat.copy()})


def state_rows(frames: list[dict]) -> np.ndarray:
    """One float64 row per state, as wasm_step_bench.mjs reads it: time, qpos, qvel, qacc_warmstart, mocap_pos, mocap_quat."""
    return np.stack([np.concatenate([[f["time"]], f["qpos"], f["qvel"], f["qacc_warmstart"], f["mocap_pos"].ravel(),
                                     f["mocap_quat"].ravel()]) for f in frames]).astype("<f8")


def set_state(model: mujoco.MjModel, data: mujoco.MjData, row: np.ndarray) -> None:
    nq, nv, nm = model.nq, model.nv, model.nmocap
    o = 0
    data.time = float(row[o]); o += 1
    data.qpos[:] = row[o:o + nq]; o += nq
    data.qvel[:] = row[o:o + nv]; o += nv
    data.qacc_warmstart[:] = row[o:o + nv]; o += nv
    data.mocap_pos[:] = row[o:o + 3 * nm].reshape(nm, 3); o += 3 * nm
    data.mocap_quat[:] = row[o:o + 4 * nm].reshape(nm, 4)
    data.eq_active[:] = 0  # the attachments released (the WASM side does the same)
    mujoco.mj_forward(model, data)


def time_states(model: mujoco.MjModel, rows: np.ndarray, steps: int, reps: int) -> list[dict]:
    """Native mj_step time per state, as the WASM bench times it: `reps` times, each from the state itself, `steps` steps
    (short, so the two engines step through the same contacts; `ncon_first` is the first step's contact count)."""
    data = mujoco.MjData(model)
    out = []
    for row in rows:
        ms, first, iters = 0.0, -1, 0
        for r in range(reps):
            set_state(model, data, row)
            t0 = time.perf_counter()
            for i in range(steps):
                mujoco.mj_step(model, data)
                if r == 0 and i == 0:
                    first, iters = int(data.ncon), int(data.solver_niter[0])
            ms += (time.perf_counter() - t0) * 1000.0
        out.append({"ms_per_step": ms / (reps * steps), "ncon_first": first, "solver_niter_first": iters,
                    "ncon_end": int(data.ncon), "finite": bool(np.isfinite(data.qpos).all())})
    return out


def rtf_of(states: list[dict], timestep: float) -> float:
    """Real-time factor over the timed states: simulated time over wall time of all their steps."""
    ms = [s["ms_per_step"] for s in states]
    return timestep * 1000.0 / float(np.mean(ms)) if ms else float("nan")


def export_model(seed: int, out: Path) -> tuple[mujoco.MjModel, dict]:
    """The seed's Gate B fold scene: its XML (MjSpec.to_xml) and its repaired flex_bending, written to `out`, and the XML
    compiled back natively with that flex_bending (checked against the built model's sizes)."""
    cfg, _, _ = gate_b.gate_scene(seed)
    mesh = sf.seeded_garment(seed, mesh_config=sweep.candidate_mesh(gate_b.GATE_CONFIG))
    specs: list = []
    scene = build_scene(mesh, cfg, spec_out=specs)
    xml = specs[0].to_xml()
    (out / "model.xml").write_text(xml)
    np.asarray(scene.model.flex_bending, dtype="<f8").tofile(out / "flex_bending.f64")
    m2 = mujoco.MjModel.from_xml_string(xml)
    m2.flex_bending[:] = scene.model.flex_bending
    m2.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_AUTORESET
    sizes = {k: int(getattr(scene.model, k)) for k in ("nq", "nv", "nbody", "ngeom", "nflex", "neq", "nflexedge", "nmocap")}
    if any(int(getattr(m2, k)) != v for k, v in sizes.items()):
        raise RuntimeError(f"XML round trip changed the model: {sizes} vs {[int(getattr(m2, k)) for k in sizes]}")
    return m2, {"sizes": sizes, "xml_chars": len(xml), "timestep": float(m2.opt.timestep)}


def mujoco_wasm_dir(robot_sim: Path) -> Path:
    d = robot_sim / "node_modules" / "@mujoco" / "mujoco"
    if not (d / "mujoco.js").exists():
        raise FileNotFoundError(f"{d}: run `pnpm install --frozen-lockfile` in the robot-sim checkout")
    return d


def run_wasm(job: dict, out: Path, node: str) -> dict:
    (out / "wasm_job.json").write_text(json.dumps(job))
    p = subprocess.run([node, str(BENCH_JS), str(out / "wasm_job.json")], capture_output=True, text=True, timeout=3600)
    (out / "wasm_stderr.txt").write_text(p.stderr[-20000:])
    if p.returncode != 0:
        raise RuntimeError(f"wasm bench exit {p.returncode}: {p.stderr[-2000:]}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def load_average() -> list[float] | None:
    try:
        return [round(x, 2) for x in os.getloadavg()]
    except OSError:
        return None


def browser_gate(out_of_reach: bool, dirty: bool) -> tuple[str | None, str]:
    """(gate, decides) of a bound's registry line. An upper bound can rule the 0.5x bar out, never pass it (PR #17's
    fourth review): below the bar it decides B-browser, a FAIL; at or above it, or on a dirty tree, it decides nothing."""
    if out_of_reach and not dirty:
        return "B-browser", "B-browser: FAIL, out of reach (both factors below 0.5x; a bound can only rule the bar out)"
    return None, "nothing"


def main(argv: list[str] | None = None) -> int:
    from tools.robot_sim import find_robot_sim, run_record_fields

    ap = argparse.ArgumentParser(description="Gate B browser bound for flex (decision 029).")
    ap.add_argument("--episodes", type=int, default=5, help="Gate B fold episodes timed natively in this one process")
    ap.add_argument("--every", type=int, default=100, help="physics steps between captured states")
    ap.add_argument("--steps", type=int, default=5, help="mj_step calls per repetition")
    ap.add_argument("--reps", type=int, default=10, help="repetitions per state, each from the state itself")
    ap.add_argument("--node", default=shutil.which("node") or "node")
    ap.add_argument("--no-record", action="store_true")
    ap.add_argument("--supersedes", default=None)
    args = ap.parse_args(argv)
    if not 1 <= args.episodes <= gate_b.STAGES["fold"][1]:
        ap.error("--episodes must be 1 to 1000")
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + "-B-gate-browser"
    rec = run_record_fields(REPO_ROOT)
    rs_dir = find_robot_sim(REPO_ROOT)
    wasm_dir = mujoco_wasm_dir(rs_dir)
    out = REPO_ROOT / "runs" / run_id
    out.mkdir(parents=True, exist_ok=True)
    power = {"start": sweep.power_state()}
    load = {"start": load_average()}
    t_all = time.perf_counter()
    # 1. native, one process: whole fold episodes
    seeds = list(range(FIRST_SEED, FIRST_SEED + args.episodes))
    eps = []
    for s in seeds:
        r = gate_b.run_gate_episode(s)
        eps.append({"seed": s, "sim_time_s": r["sim_time_s"], "wall_s": r["wall_s"], "build_s": r["build_s"], "rtf": r["rtf"],
                    "stable": gate_b.stable(r), "physics_steps": r["physics_steps"]})
        print(f"native seed {s}: rtf {r['rtf']:.3f} ({r['sim_time_s']:.2f} s simulated in {r['wall_s']:.1f} s)", flush=True)
    load["after_native"] = load_average()
    sim = sum(e["sim_time_s"] for e in eps)
    wall = sum(e["wall_s"] for e in eps)
    native = {"episodes": eps, "sim_time_s": sim, "wall_s": wall, "rtf": sim / wall,
              "rtf_per_episode": {"min": min(e["rtf"] for e in eps), "max": max(e["rtf"] for e in eps)}}
    # 2. the same model and states: native vs WASM
    rec_states = StateRecorder(every=args.every)
    gate_b.run_gate_episode(FIRST_SEED, recorder=rec_states)  # untimed; recording changes nothing
    rows = state_rows(rec_states.frames)
    rows.tofile(out / "states.f64")
    model, info = export_model(FIRST_SEED, out)
    if rows.shape[1] != 1 + model.nq + 2 * model.nv + 7 * model.nmocap:
        raise RuntimeError("state rows do not match the exported model")
    nat = time_states(model, rows, args.steps, args.reps)
    job = {"mujoco_dir": str(wasm_dir), "xml": str(out / "model.xml"), "flex_bending": str(out / "flex_bending.f64"),
           "states": str(out / "states.f64"), "n_states": int(rows.shape[0]), "steps": args.steps, "reps": args.reps,
           "disable_autoreset": True}
    wasm = run_wasm(job, out, args.node)
    load["end"] = load_average()
    power["end"] = sweep.power_state()
    dt_s = info["timestep"]
    wasm_states = wasm["states"]
    ratio = [w["ms_per_step"] / n["ms_per_step"] for w, n in zip(wasm_states, nat)]
    same = {"native_rtf": rtf_of(nat, dt_s), "wasm_rtf": rtf_of(wasm_states, dt_s),
            "wasm_over_native_time": {"mean": float(np.mean(ratio)), "min": float(np.min(ratio)), "max": float(np.max(ratio))},
            "states": len(nat), "steps_per_rep": args.steps, "reps": args.reps, "phases": [f["phase"] for f in rec_states.frames],
            "ncon_first_equal": sum(1 for w, n in zip(wasm_states, nat) if w["ncon_first"] == n["ncon_first"]),
            "native": nat, "wasm": wasm_states, "wasm_finite": all(w["finite"] for w in wasm_states),
            "ncon_end": {"native_max": max(n["ncon_end"] for n in nat), "wasm_max": max(w["ncon_end"] for w in wasm_states)}}
    summary = {
        "native_one_process": native, "same_states": same, "model": info,
        "wasm_engine": {k: wasm.get(k) for k in ("package", "package_version", "node", "compile_ms", "aborted", "sizes")},
        "browser_bar": BROWSER_BAR,
        "bound_rtf": max(native["rtf"], same["wasm_rtf"]),
        "browser_bar_out_of_reach": bool(native["rtf"] < BROWSER_BAR and same["wasm_rtf"] < BROWSER_BAR),
        "load_average": load, "arms": "not measured: no full-arm cloth scene exists",
    }
    wall_all = time.perf_counter() - t_all
    cfg = {"candidate": gate_b.GATE_CONFIG, "episodes": args.episodes, "seeds": [seeds[0], seeds[-1] + 1], "every": args.every,
           "steps": args.steps, "reps": args.reps, "state_seed": FIRST_SEED, "wasm_package": wasm.get("package_version"), "node": wasm.get("node"),
           "mujoco_native": mujoco.__version__, "bar": BROWSER_BAR,
           "method": "decision 029: native one-process RTF of whole fold episodes; native vs WASM mj_step on the same "
                     "exported model and states (attachments released)"}
    (out / "summary.json").write_text(json.dumps({"run_id": run_id, "config": cfg, "summary": summary, "wall_s": wall_all,
                                                  "power": power}, indent=1, default=float) + "\n")
    print(json.dumps({k: summary[k] for k in ("bound_rtf", "browser_bar_out_of_reach", "load_average")}, default=float))
    print(json.dumps({"native_rtf": native["rtf"], "same_states": {k: same[k] for k in ("native_rtf", "wasm_rtf", "wasm_over_native_time")}}, default=float))
    gate, decides = browser_gate(summary["browser_bar_out_of_reach"], rec["dirty"])
    print(json.dumps({"gate": gate, "decides": decides}))
    if args.no_record:
        return 0
    line = {
        "run_id": run_id, "date": now.isoformat(timespec="seconds"), "kind": "bench", "phase": "B",
        "gate": gate, "decides": decides, **rec, "config_hash": config_hash(cfg), "config": cfg,
        "seeds": {"range": [seeds[0], seeds[-1] + 1]}, "wall_time_s": round(wall_all, 1), "power": power, "metrics": summary,
        "logs": [f"runs/{run_id}/summary.json", f"runs/{run_id}/model.xml", f"../bimanual-fold-raw/runs/{run_id}/"],
        "media": [],
        **({"supersedes": args.supersedes} if args.supersedes else {}),
        "notes": ("Gate B browser bound for flex (decision 029): Simulo has no flex cloth, so this is an upper bound, not the "
                  "check. Native one-process real-time factor of whole floating-gripper fold episodes, and mj_step of the "
                  "same exported model on the same states on native MuJoCo and on the npm @mujoco/mujoco WASM engine "
                  "Simulo's worker runs, under Node"
                  + ("; the bound is below 0.5x, so the bar is out of reach." if gate else
                     "; decides nothing (" + ("dirty tree" if rec["dirty"] else "a bound at or above 0.5x cannot pass the "
                                              "bar; only the check in Chrome can") + ").")),
    }
    with (REPO_ROOT / "experiments" / "registry.jsonl").open("a") as f:
        f.write(json.dumps(line, separators=(",", ":"), default=float) + "\n")
    raw = sweep._raw_root()
    if raw is not None:
        shutil.copytree(out, raw / "runs" / run_id)
    print(f"wrote runs/{run_id}/, registry line {run_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
