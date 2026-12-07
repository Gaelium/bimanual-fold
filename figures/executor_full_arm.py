"""Figure of the full-arm executor study (docs/studies/executor-full-arm.md; decision 045).

    python figures/executor_full_arm.py --audit RUN_ID --exercise RUN_ID

Reads raw logs only (runs/<run_id>/ in the checkout, else ../bimanual-fold-raw/runs/<run_id>/): the audit's arms.jsonl
(`python -m training.executor.run audit`) and the exercise run's episodes.jsonl (`... sim --exercise`).

Writes docs/studies/executor-full-arm/feasibility.png:
- (a) every arm part of expert v1's steps in the floating-gripper runs, by fold and role: planned by the full-arm
  executor, or the first stage that has no IK solution;
- (b) the same parts by the pick's and the place's distance from the arm's base, with decision 007's top-down ring
  (0.34 m) and the arm's stretched reach (0.517 m) for scale;
- (c) the exercise run's servo loads: the largest torque at any control step as a fraction of stall, per joint and arm,
  against spec S3's 0.60.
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
OUT = REPO_ROOT / "docs" / "studies" / "executor-full-arm"
STAGES = ("planned", "pick", "place", "carry", "rise", "table")
COLORS = {"planned": "#257de0", "pick": "#f47230", "place": "#00b894", "carry": "#f2a600", "rise": "#ee7fac",
          "table": "#008a17"}
TOP_DOWN_RING_M = 0.34  # decision 007 (decision 006's top-down ring, 0.12-0.34 m)
STRETCH_M = 0.517  # decision 007: the TCP up to 0.517 m from the shoulder-lift joint


def _read(run_id: str, name: str) -> list[dict]:
    from training.cloth import fold_rate as fr

    for base in (REPO_ROOT / "runs" / run_id, fr.raw_runs() / run_id):
        p = base / name
        if p.exists():
            return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    raise FileNotFoundError(f"{name} of run {run_id}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", required=True)
    ap.add_argument("--exercise", default=None)
    args = ap.parse_args(argv)
    rows = _read(args.audit, "arms.jsonl")
    OUT.mkdir(parents=True, exist_ok=True)
    groups: dict[str, dict[str, int]] = {}
    for r in rows:
        k = f"{r['label'].split(':')[0]}: {r['arm']} arm, {r['role']}"
        g = groups.setdefault(k, {s: 0 for s in STAGES})
        g["planned" if r["ok"] else r["stage"]] += 1
    keys = sorted(groups, key=lambda k: (-sum(groups[k].values()), k))
    ncol = 3 if args.exercise else 2
    fig, axes = plt.subplots(1, ncol, figsize=(6.2 * ncol, 5.2), gridspec_kw={"width_ratios": [1.5, 1, 1][:ncol]})
    ax = axes[0]
    y = np.arange(len(keys))
    left = np.zeros(len(keys))
    for s in STAGES:
        v = np.array([groups[k][s] for k in keys], float)
        if v.any():
            ax.barh(y, v, left=left, color=COLORS[s], edgecolor="white", linewidth=2, height=0.6,
                    label="planned" if s == "planned" else f"no IK: {s}")
        left += v
    for yi, k in zip(y, keys):
        n = sum(groups[k].values())
        ax.text(n + 0.5, yi, f"{groups[k]['planned']}/{n}", va="center", fontsize=9, color="#333333")
    ax.set_yticks(y, keys, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("arm parts of expert v1's steps (floating-gripper runs)")
    ax.set_title("(a) Can the arm do its part of v1's step?", fontsize=11, loc="left")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    ax = axes[1]
    for ok, lab, col, mk in ((True, "planned", COLORS["planned"], "o"), (False, "no IK solution", COLORS["pick"], "x")):
        sel = [r for r in rows if bool(r["ok"]) == ok]
        if sel:
            ax.scatter([r["pick_from_base_m"] for r in sel], [r["place_from_base_m"] for r in sel], s=24, c=col,
                       marker=mk, label=f"{lab} ({len(sel)})", linewidths=1.5)
    for v, name in ((TOP_DOWN_RING_M, "top-down ring 0.34 m"), (STRETCH_M, "stretched reach 0.517 m")):
        ax.axvline(v, color="#999999", lw=1, ls="--")
        ax.axhline(v, color="#999999", lw=1, ls="--")
        ax.text(v + 0.005, 0.07, name, rotation=90, fontsize=8, color="#666666", va="bottom")
    ax.set_xlabel("pick, distance from the arm's base (m)")
    ax.set_ylabel("place, distance from the arm's base (m)")
    ax.set_xlim(0.05, 0.8)
    ax.set_ylim(0.05, 0.8)
    ax.set_title("(b) Where the parts are", fontsize=11, loc="left")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    if args.exercise:
        eps = _read(args.exercise, "episodes.jsonl")
        joints = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw_joint", "wrist_roll", "gripper")
        ax = axes[2]
        x = np.arange(len(joints))
        for i, (side, col) in enumerate((("left", "#257de0"), ("right", "#f47230"))):
            mx = [max((e.get("servo_load") or {}).get(side, {}).get("joints", {}).get(j, {}).get("max_frac_stall", 0.0)
                      for e in eps) for j in joints]
            ax.bar(x + (i - 0.5) * 0.38, mx, width=0.36, color=col, label=f"{side} arm", edgecolor="white", linewidth=2)
        ax.axhline(0.60, color="#333333", lw=1, ls="--")
        ax.text(len(joints) - 0.5, 0.61, "0.60 of stall (spec S3)", ha="right", va="bottom", fontsize=8)
        ax.set_xticks(x, [j.replace("_joint", "").replace("_", " ") for j in joints], rotation=35, ha="right", fontsize=9)
        ax.set_ylabel("largest torque at any control step / stall")
        ax.set_ylim(0, 0.7)
        ax.set_title(f"(c) Servo loads, executor exercise ({len(eps)} episodes)", fontsize=11, loc="left")
        ax.legend(fontsize=8, frameon=False, loc="upper left")
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = OUT / "feasibility.png"
    fig.savefig(path, dpi=130)
    print(f"wrote {path.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
