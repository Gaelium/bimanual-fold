"""Figure: how the rig arms followed their commands in Gate A's native-replay run (decision 022, report open items).

Reads the WASM recording of `*-A-native-replay-rig` (runs/<run_id>/package/ctrl_trace.json and robots.json) and the
run's registry line; writes docs/studies/gate-a/tracking.png. One panel per arm: |q - ctrl| over time for the shoulder
pan, shoulder lift and elbow (the largest of the three), the wrist flex and wrist yaw (the larger), the wrist roll and
the gripper. robot-sim's recorder composes the rig without its scene options (no contact excludes, pyramidal cone), so
the wrist boxes touch and the wrist roll falls far behind; the native replay of this same recording matches it to the
registry line's max |dqpos|.

    python figures/gate_a_tracking.py [--run RUN_ID] [--out PATH]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from training.studies.gate_a import common as C  # noqa: E402

OUT = REPO_ROOT / "docs" / "studies" / "gate-a" / "tracking.png"
TEXT, TEXT2, GRID = "#191919", "#666666", "#d9d9d9"
# Categorical slots 1-4 in fixed order (validated: CVD and normal-vision separation pass; three sit below 3:1 on
# white, so every line is also labelled directly).
GROUPS = (
    ("shoulder pan, lift, elbow", ("shoulder_pan", "shoulder_lift", "elbow_flex"), "#257de0"),
    ("wrist flex, wrist yaw", ("wrist_flex", "wrist_yaw_joint"), "#f47230"),
    ("wrist roll", ("wrist_roll",), "#00b894"),
    ("gripper", ("gripper",), "#f2a600"),
)
FLOOR = 1e-4  # rad; the log axis starts here


def registry_line(run: str | None) -> dict:
    lines = [json.loads(s) for s in C.REGISTRY.read_text().splitlines() if s.strip()]
    hits = [d for d in lines if d["run_id"].endswith("-A-native-replay-rig") and (run is None or d["run_id"] == run)]
    if not hits:
        raise SystemExit(f"no native-replay-rig registry line{' ' + run if run else ''}")
    return hits[-1]


def package_dir(run: str) -> Path:
    for base in (REPO_ROOT / "runs", C.raw_root() / "runs"):
        if (base / run / "package" / "ctrl_trace.json").exists():
            return base / run / "package"
    raise SystemExit(f"raw output of {run} not found (runs/ or ../bimanual-fold-raw/runs/)")


def errors(pkg: Path) -> tuple[np.ndarray, dict[str, dict[str, np.ndarray]]]:
    """Simulated time (s) and, per robot and group, the largest |q - ctrl| over the group's joints at each recorded tick.

    Each tick advances the physics and the trajectory runners by stepsPerTick x timestep (8 x 2 ms = 16 ms at the pin;
    robot-sim training/cloth-headless/src/rigidMulti.ts), not 1 / tickHz, and row k is the state after tick k, so the
    last row's time is the recorder's sim_time_s."""
    trace = json.loads((pkg / "ctrl_trace.json").read_text())
    robots = json.loads((pkg / "robots.json").read_text())["robots"]
    q, u = np.asarray(trace["qpos"], float), np.asarray(trace["ctrl"], float)
    t = (np.arange(len(q)) + 1) * trace["stepsPerTick"] * trace["timestep"]
    out = {}
    for r in robots:
        if r["joints"][1:] != r["actuatorJoints"] or not r["joints"][0].endswith("_simulo_floating_base"):
            raise SystemExit(f"{r['id']}: unexpected joint layout")
        q0, c0, n = r["qposRange"][0] + 7, r["ctrlRange"][0], len(r["actuators"])
        err = np.abs(q[:, q0:q0 + n] - u[:, c0:c0 + n])
        names = [j.split("_", 1)[1] for j in r["actuatorJoints"]]  # "left_shoulder_pan" -> "shoulder_pan"
        out[r["id"]] = {label: err[:, [names.index(j) for j in joints]].max(axis=1) for label, joints, _ in GROUPS}
    return t, out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", help="a *-A-native-replay-rig run (default: the latest registry line)")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    line = registry_line(args.run)
    run = line["run_id"]
    t, err = errors(package_dir(run))
    g = line["metrics"]["gate_a_native_replay"]

    plt.rcParams.update({"font.size": 9, "text.color": TEXT, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
                         "ytick.color": TEXT2, "axes.edgecolor": GRID})
    fig, axes = plt.subplots(1, len(err), figsize=(13, 4.4), sharey=True)
    fig.subplots_adjust(left=0.06, right=0.83, bottom=0.21, top=0.80, wspace=0.62)  # room for the direct labels
    for ax, (rid, groups) in zip(np.atleast_1d(axes), err.items()):
        for label, _, color in GROUPS:
            y = np.maximum(groups[label], FLOOR)
            ax.plot(t, y, color=color, lw=1.5, label=label)
            ax.annotate(f"{label} (max {groups[label].max():.3f})", (t[-1], y[-1]), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=8, color=TEXT)
        ax.set_yscale("log")
        ax.set_ylim(FLOOR, 10)
        ax.set_xlim(0, t[-1])
        ax.grid(True, which="major", color=GRID, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(f"{rid} arm", loc="left", fontsize=10, color=TEXT)
        ax.set_xlabel("simulated time (s)")
    np.atleast_1d(axes)[0].set_ylabel("|joint − command| (rad)")
    fig.legend(*np.atleast_1d(axes)[0].get_legend_handles_labels(), loc="lower center", ncol=len(GROUPS), frameon=False,
               fontsize=8)
    fig.suptitle(
        f"Rig arms in robot-sim's recorder scene (no contact excludes, pyramidal cone): largest |joint − command| per "
        f"joint group, WASM recording\nNative replay of this recording: max |Δqpos| {g['max_abs_dqpos_rad']:.3e} rad "
        f"at tick {g['max_tick']} (tolerance 1e-6), {g['verdict']}. Run {run}",
        fontsize=10, color=TEXT, x=0.06, y=0.97, ha="left")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
