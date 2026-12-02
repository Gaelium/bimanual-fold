"""Figure: what the chosen ZED Mini sees of the table with both arms parked (camera study, decision 008).

Reads models/rig/camera.json, models/rig/park_poses.json, models/rig/placement.json and
runs/<run_id>/coverage.npz of the camera study; writes docs/studies/camera/coverage.png.
Top view, zone frame. Region cells (5 mm; the placement zone plus 20 mm): blue where depth
is available (both images, SGBM's valid region, clear view from both optical centres past
the parked arms' CAD meshes and the platform), orange where it is not. Solid black: the
nominal shirt; dashed grey: the placement zone's hull; grey: arm bases; hatched: the parked
arms' box colliders in plan view; aqua: the left image's and SGBM's valid region's outlines
on the table; yellow: the platform footprint, post and boom.

    python figures/camera_coverage.py [--run RUN_ID | --run-dir DIR]
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figures._camera_common import (OUT_DIR, YELLOW, arm_plan_hulls, base_hulls, camera, image_footprint, load, parks,  # noqa: E402
                                    placement, run_dir)
from figures._placement_common import AQUA, BLUE, GRID, ORANGE, TEXT, TEXT2  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--run-dir")
    ap.add_argument("--out", default="coverage.png")
    args = ap.parse_args(argv)
    res, arr = load(run_dir(args.run, args.run_dir))
    pl, cam, pk = placement(), camera(), parks()
    fig, ax = plt.subplots(figsize=(9.5, 8.2), constrained_layout=True)
    pts, ok = arr["region_pts"], arr["region_depth_ok"].astype(bool)
    ax.scatter(pts[ok, 0], pts[ok, 1], s=1.2, marker="s", color=BLUE, lw=0, alpha=0.35,
               label=f"depth available ({ok.mean() * 100:.2f}% of {len(ok)} region cells)")
    if (~ok).any():
        ax.scatter(pts[~ok, 0], pts[~ok, 1], s=4, marker="s", color=ORANGE, lw=0, label=f"no depth ({(~ok).sum()} cells)")
    ax.add_patch(plt.Polygon(np.array(pl["zone"]["footprint_hull"]), closed=True, fill=False, ls="--", ec=TEXT2, lw=0.8,
                             label="placement zone (hull)"))
    ax.add_patch(plt.Polygon(np.array(pl["shirt"]["nominal_outline"]), closed=True, fill=False, ec=TEXT, lw=1.0, label="nominal shirt"))
    for h in base_hulls(pl):
        ax.add_patch(plt.Polygon(h, closed=True, fc="#bdbdbd", ec=TEXT2, lw=0.6))
    for i, h in enumerate(arm_plan_hulls(pl, {s: a["q_rad"] for s, a in pk["arms"].items()})):
        ax.add_patch(plt.Polygon(h, closed=True, fill=False, ec=TEXT2, lw=0.5, hatch="////",
                                 label="parked arms (box colliders, plan)" if i == 0 else None))
    fl = image_footprint(cam, "left")
    fr = image_footprint(cam, "left", roi=True)
    ax.plot(*np.vstack([fl, fl[:1]]).T, color=AQUA, lw=1.2, label="left image on the table")
    ax.plot(*np.vstack([fr, fr[:1]]).T, color=AQUA, lw=1.0, ls=":", label="SGBM valid region")
    k = cam["platform_keepout"]
    fp = np.array(k["table_footprint"])
    ax.add_patch(plt.Polygon(fp, closed=True, fill=False, ec=YELLOW, lw=1.2, hatch="\\\\\\\\", label="platform footprint"))
    post = k["post_xy_m"]
    c = cam["pose"]["centre_m"]
    ax.plot([post[0], c[0]], [post[1], c[1]], color=YELLOW, lw=2.0, ls="--", label=f"boom ({k['overhang_m'] * 100:.0f} cm overhang)")
    ax.plot(*post, marker="s", ms=7, color=YELLOW, mec=TEXT, mew=0.6)
    ax.plot(c[0], c[1], marker="o", ms=8, color="white", mec=TEXT, mew=1.0)
    pitch = res["chosen"]["pitch_deg"]
    view = "looking straight down" if pitch == 0 else f"pitched {pitch:g}° toward -y"
    ax.annotate(f"ZED Mini, {c[2]:.2f} m up\n{view}", (c[0], c[1]), xytext=(0.12, 0.45), textcoords="data",
                fontsize=8, color=TEXT, arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.6))
    for s, a in pl["arms"].items():
        x = a["base_xy"][0] + math.copysign(0.16, a["base_xy"][0])
        ax.text(x, a["base_xy"][1] - 0.17, f"{s} base", ha="center", fontsize=8, color=TEXT2)
    g = res["gate_a_camera_coverage"]
    ch = res["chosen"]
    ax.set_title(f"Gate A camera coverage: {g['verdict']} — placement zone {g['depth_fraction'] * 100:.2f}% of {g['cells']} cells "
                 f"with depth, both arms parked\n{ch['mode']} ({cam['capture']['width']}×{cam['capture']['height']}), "
                 f"optical centres {c[2]:.2f} m above the table; {ch['max_mm_per_px']:.2f} mm per pixel at worst",
                 fontsize=10, color=TEXT)
    ax.set_aspect("equal")
    ax.set_xlim(-0.75, 0.75)
    ax.set_ylim(-0.55, 0.95)
    ax.legend(loc="lower left", fontsize=7, frameon=False, ncol=2)
    ax.tick_params(labelsize=7, colors=TEXT2)
    for sp in ax.spines.values():
        sp.set_color(GRID)
    ax.set_xlabel("x (m), zone frame", fontsize=8, color=TEXT2)
    ax.set_ylabel("y (m), collar toward +y", fontsize=8, color=TEXT2)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / args.out
    fig.savefig(out, dpi=110)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
