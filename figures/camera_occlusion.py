"""Figure: region cells the parked arms hide from the camera, old park poses against the new ones (decision 008).

Reads runs/<run_id>/coverage.npz and result.json of the camera study, models/rig/placement.json
(the placement study's park poses) and models/rig/park_poses.json; writes
docs/studies/camera/occlusion.png. Top view, zone frame, the chosen camera at its nominal pose:
orange cells are hidden from the left or the right optical centre by an arm (ray casting on the
CAD meshes); hatched, each pose's arms in plan view (box colliders).

    python figures/camera_occlusion.py [--run RUN_ID | --run-dir DIR]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figures._camera_common import OUT_DIR, arm_plan_hulls, base_hulls, camera, load, parks, placement, run_dir  # noqa: E402
from figures._placement_common import GRID, ORANGE, TEXT, TEXT2  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--run-dir")
    ap.add_argument("--out", default="occlusion.png")
    args = ap.parse_args(argv)
    res, arr = load(run_dir(args.run, args.run_dir))
    pl, cam, pk = placement(), camera(), parks()
    pts = arr["region_pts"]
    cases = [
        ("Placement study's park poses (placement.json)", {s: a["park_q_rad"] for s, a in pl["arms"].items()},
         arr["region_occluded_left_old"] | arr["region_occluded_right_old"]),
        ("Camera study's park poses (park_poses.json)", {s: a["q_rad"] for s, a in pk["arms"].items()},
         arr["region_occluded_left"] | arr["region_occluded_right"]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), constrained_layout=True)
    for ax, (title, qs, occ) in zip(axes, cases):
        ax.scatter(pts[~occ, 0], pts[~occ, 1], s=1.0, marker="s", color="#cfd8e3", lw=0)
        if occ.any():
            ax.scatter(pts[occ, 0], pts[occ, 1], s=6, marker="s", color=ORANGE, lw=0, label=f"hidden by an arm: {occ.sum()} cells")
        else:
            ax.plot([], [], marker="s", ls="", color=ORANGE, label="hidden by an arm: 0 cells")
        ax.add_patch(plt.Polygon(np.array(pl["shirt"]["nominal_outline"]), closed=True, fill=False, ec=TEXT, lw=1.0))
        for h in base_hulls(pl):
            ax.add_patch(plt.Polygon(h, closed=True, fc="#bdbdbd", ec=TEXT2, lw=0.6))
        for i, h in enumerate(arm_plan_hulls(pl, qs)):
            ax.add_patch(plt.Polygon(h, closed=True, fill=False, ec=TEXT2, lw=0.5, hatch="////",
                                     label="arm (box colliders, plan)" if i == 0 else None))
        ax.set_title(title, fontsize=10, color=TEXT)
        ax.set_aspect("equal")
        ax.set_xlim(-0.6, 0.6)
        ax.set_ylim(-0.45, 0.45)
        ax.legend(loc="lower center", fontsize=8, frameon=False)
        ax.tick_params(labelsize=7, colors=TEXT2)
        for sp in ax.spines.values():
            sp.set_color(GRID)
        ax.set_xlabel("x (m)", fontsize=8, color=TEXT2)
    axes[0].set_ylabel("y (m), zone frame", fontsize=8, color=TEXT2)
    c = cam["pose"]["centre_m"]
    fig.suptitle(f"Region cells hidden from the ZED Mini ({cam['capture']['resolution']}, {c[2]:.2f} m up, nominal pose) "
                 f"by the parked arms: ray casting on the CAD meshes, both optical centres", fontsize=11, color=TEXT)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / args.out
    fig.savefig(out, dpi=110)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
