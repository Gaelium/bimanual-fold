"""Figure: which fold targets the chosen placement reaches, per grasp policy (placement study, decisions 007 and 020).

Reads models/rig/placement.json and runs/<run_id>/verify_raw.json (the exact-IK
verification of the chosen placement on all 375 samples of placement.json's
Tier-1 zone); writes docs/studies/placement/<out>. Each dot is one pick target
(fold keypoint or pick candidate) of one zone sample: blue if at least one arm
reaches it, orange if neither does. Dashed: the Tier-1 zone; solid: the nominal
shirt; grey: arm bases. final-coverage.png (the default --out) is the final
placement (report section 4); coverage.png is the provisional placement of run
20261201-233049-A-arm-placement (section 3.3), whose placement.json is the one
published on main at 85f6354:

    python figures/placement_coverage.py [--run RUN_ID] [--placement PATH] [--out NAME.png]
    git show 85f6354:models/rig/placement.json > DIR/placement-233049.json
    python figures/placement_coverage.py --placement DIR/placement-233049.json --out coverage.png

runs/<run_id>/ is looked up in the checkout first, then in ../bimanual-fold-raw/runs/ (figures/_placement_common.run_dir).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figures._placement_common import BLUE, ORANGE, OUT_DIR, TEXT, TEXT2, placement, run_dir  # noqa: E402
from training.garment import flat_shirt as fs  # noqa: E402
from training.garment.tier1 import Tier1Config  # noqa: E402
from training.studies.placement import geometry as geo  # noqa: E402

TITLES = {"top_down": "Top-down grasps only (spec 5's words)", "from_above": "Top-down or pinch tilted 45–75° (Gate A, decision 020)",
          "with_scoop": "…or a 30° scoop for picks"}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--placement", help="a placement.json (default: models/rig/placement.json)")
    # The default is the final placement's figure: a plain run must not overwrite coverage.png (report 3.3's history).
    ap.add_argument("--out", default="final-coverage.png")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    pl = json.loads(Path(args.placement).read_text()) if args.placement else placement()
    raw = json.loads((run_dir(args.run or pl["run_id"]) / "verify_raw.json").read_text())["chosen"]
    params = fs.ShirtParams(**pl["shirt"]["params_m"])
    pr, yr = pl["zone"]["position_range_m"], pl["zone"]["yaw_range_deg"]
    cfg = Tier1Config(nominal_yaw=math.radians(pl["shirt"]["nominal_pose"]["yaw_deg"]), pos_range=pr, yaw_range=math.radians(yr))
    samples = geo.zone_samples(pr, yr)
    targets = geo.targets_zone(params, samples, cfg)
    names = geo.target_names()
    picks = [i for i, n in enumerate(names) if not n.endswith("@place")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6), constrained_layout=True)
    for ax, pol in zip(axes, TITLES):
        res = raw[pol]
        ok = np.array([[r["arms"]["left_"][t]["ok"] or r["arms"]["right_"][t]["ok"] for t in range(len(names))] for r in res])
        pts = targets[:, picks].reshape(-1, 2)
        o = ok[:, picks].ravel()
        ax.scatter(pts[o, 0], pts[o, 1], s=3, color=BLUE, lw=0, label=f"reached ({o.mean() * 100:.0f}%)")
        ax.scatter(pts[~o, 0], pts[~o, 1], s=5, color=ORANGE, marker="x", lw=0.6, label=f"not reached ({(~o).mean() * 100:.0f}%)")
        z = np.array(pl["zone"]["footprint_hull"])
        ax.add_patch(plt.Polygon(z, closed=True, fill=False, ls="--", ec=TEXT2, lw=0.8))
        ax.add_patch(plt.Polygon(np.array(pl["shirt"]["nominal_outline"]), closed=True, fill=False, ec=TEXT, lw=1.0))
        hull = np.array(pl["base_footprint"]["plan_hull"])
        for side, a in pl["arms"].items():
            th = math.radians(a["base_yaw_deg"])
            c, s = math.cos(th), math.sin(th)
            h = hull @ np.array([[c, -s], [s, c]]).T + np.array(a["base_xy"])
            ax.add_patch(plt.Polygon(h, closed=True, fc="#bdbdbd", ec=TEXT2, lw=0.6))
            ax.text(a["base_xy"][0], a["base_xy"][1] - 0.11, side, ha="center", fontsize=8, color=TEXT2)
        s = pl["reachability"][pol]
        hem = s["item_fraction"]["hem2"]
        ax.set_title(f"{TITLES[pol]}\nworst keypoint {s['keypoints_worst_item'][3:]} {s['keypoints_worst_fraction'] * 100:.0f}%; "
                     f"hem fold with both arms {hem * 100:.0f}%", fontsize=9, color=TEXT)
        ax.set_aspect("equal")
        ax.legend(loc="upper right", fontsize=7, frameon=False)
        ax.tick_params(labelsize=7, colors=TEXT2)
        for sp in ax.spines.values():
            sp.set_color("#d9d9d9")
        ax.set_xlabel("x (m)", fontsize=8, color=TEXT2)
    axes[0].set_ylabel("y (m), canonical frame (placement.json)", fontsize=8, color=TEXT2)
    fig.suptitle(f"Pick targets over 375 Tier-1 samples (±{pr * 100:g} cm, ±{yr:g}°) at the study's placement "
                 f"({pl['shirt']['size_candidate']}); exact IK + collision checks", fontsize=11, color=TEXT)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / args.out
    fig.savefig(out, dpi=110)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
