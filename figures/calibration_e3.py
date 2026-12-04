"""Figure: the E3 calibration study (decision 035) in six panels.

Reads runs/<run_id>/study.json of the latest `*-E-calib-study` registry line (or --run / --run-dir); writes
docs/studies/calibration/e3-study.png. Distributions are drawn as median (dot), 95th percentile (bar end) and
maximum (tick).
(a) Grid: the worst cross's tip error as zeroed (random zeroing errors, PRIOR +-3 deg) and after the offset
    fit, per arm, against the 5 mm bar; and the leftover tip error over the zone with the fit always applied
    (decision 035's rule) and with it applied only when a cross is over 5 mm as zeroed (spec E3 read literally).
(b) What 9 touches determine: each parameter's tip uncertainty at the touches, with the printed headings and
    with every cross touched at one heading (log scale); shoulder pan is a null direction in both.
(c) Shared touches: relative yaw of the two bases from touch noise alone (1 sigma), printed crosses 160 x 200 mm
    against the board's outermost corners 81 x 135 mm.
(d) Camera: error at the zone's corners, one board placement against five (synthetic corners, 0.2 px PRIOR),
    and the rendered board's values (noise-free renders: R0 alone, and all five).
(e) Whole chain: the two parts of the cross-check (RMS over the 8 touches at R0, and over the 8 touches away
    from it at R1..R4) with the fitted camera and with deliberately bad ones (one placement with 0.2 px corners;
    the fitted camera tilted 3 deg or turned 1 deg about R0's centre), against the 3 mm bar.
(f) Servos: tracking-error mismatch between the simulated and the "real" servo per joint, Simulo's model
    before the fit and after it, for a servo of the model's form and one with an acceleration ramp.

    python figures/calibration_e3.py [--run RUN_ID | --run-dir DIR]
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from figures._camera_common import YELLOW  # noqa: E402
from figures._placement_common import AQUA, BLUE, GRID, ORANGE, TEXT, TEXT2  # noqa: E402
from training.studies.gate_a.common import raw_root  # noqa: E402

OUT = ROOT / "docs" / "studies" / "calibration" / "e3-study.png"
SIDES = {"left": BLUE, "right": ORANGE}


def find_run(run: str | None) -> Path:
    if run is None:
        lines = [json.loads(x) for x in (ROOT / "experiments" / "registry.jsonl").read_text().splitlines() if x.strip()]
        run = [x["run_id"] for x in lines if x["run_id"].endswith("-E-calib-study")][-1]
    for base in (ROOT / "runs", raw_root() / "runs"):
        if (base / run / "study.json").exists():
            return base / run
    raise SystemExit(f"study.json of {run} not found")


def dist(ax, y, s: dict, color, label=None, horizontal=False):
    if horizontal:
        ax.plot([s["p50"], s["p95"]], [y, y], color=color, lw=2.2, solid_capstyle="butt")
        ax.plot(s["p50"], y, "o", color=color, ms=6, label=label)
        ax.plot(s["max"], y, "|", color=color, ms=10, mew=1.5)
    else:
        ax.plot([y, y], [s["p50"], s["p95"]], color=color, lw=2.2, solid_capstyle="butt")
        ax.plot(y, s["p50"], "o", color=color, ms=6, label=label)
        ax.plot(y, s["max"], "_", color=color, ms=12, mew=1.5)


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=10.5, color=TEXT)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=TEXT2, labelsize=8.5)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--run-dir")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    run = Path(a.run_dir) if a.run_dir else find_run(a.run)
    d = json.loads((run / "study.json").read_text())
    r = d["results"]
    fig, axs = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)

    ax = axs[0, 0]
    for k, (side, col) in enumerate(SIDES.items()):
        g = r["grid"][side]
        dist(ax, k * 4 + 0, g["as_zeroed_max_mm"], col, f"{side} arm")
        dist(ax, k * 4 + 1, g["fitted_max_mm"], col)
        by_rule = g["zone_tip_error_max_mm_by_rule"]
        dist(ax, k * 4 + 2, by_rule["always"], col)
        dist(ax, k * 4 + 3, by_rule["over_bar"], col)
    ax.axhline(5.0, color=TEXT, lw=1, ls="--")
    ax.text(-0.3, 5.4, "5 mm bar", color=TEXT, fontsize=8.5)
    ax.set_xticks(range(8), ["as zeroed", "after fit", "zone,\nalways", "zone, if\nover 5 mm"] * 2, fontsize=8)
    ax.set_ylabel("worst tip error (mm)", color=TEXT)
    ax.set_yscale("log")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    style(ax, f"(a) Grid: {r['grid']['left']['trials']} trials per arm")

    ax = axs[0, 1]
    ident = r["grid"]["left"]["identifiability"]["parameters"]
    one = r["grid"]["left"]["identifiability_one_heading"]["tip_uncertainty_mm"]
    names = [n for n in ident if n != "shoulder_pan"]
    x = np.arange(len(names))
    ax.bar(x - 0.2, [ident[n]["tip_uncertainty_mm"] for n in names], 0.4, color=BLUE, label="printed headings (Latin square)")
    ax.bar(x + 0.2, [one[n] for n in names], 0.4, color=YELLOW, label="one heading, one tilt")
    ax.axhline(1.0, color=TEXT2, lw=0.8, ls=":")
    ax.axhline(3.0, color=TEXT2, lw=0.8, ls=":")
    ax.text(len(names) - 0.6, 1.1, "determined", fontsize=8, color=TEXT2, ha="right")
    ax.text(len(names) - 0.6, 3.3, "weak", fontsize=8, color=TEXT2, ha="right")
    ax.set_yscale("log")
    ax.set_xticks(x, [n.replace("_joint", "").replace("_", " ") for n in names], rotation=30, ha="right", fontsize=8.5)
    ax.set_ylabel("tip uncertainty at the touches (mm), left arm", color=TEXT)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    style(ax, "(b) What 9 touches determine (shoulder pan: never)")

    ax = axs[0, 2]
    sh = r["shared"]
    labels = {"printed_crosses_160x200mm": "crosses 160 x 200 mm", "board_corners_81x135mm": "board corners 81 x 135 mm"}
    for k, (key, lab) in enumerate(labels.items()):
        ax.bar(k, sh[key]["relative_yaw_deg_std"], 0.55, color=[AQUA, TEXT2][k])
        ax.text(k, sh[key]["relative_yaw_deg_std"] + 0.01, f"{sh[key]['relative_yaw_deg_std']:.2f}°", ha="center", fontsize=9, color=TEXT)
    ax.set_xticks(range(2), list(labels.values()), fontsize=9)
    ax.set_ylabel("relative base yaw, 1σ (deg)", color=TEXT)
    style(ax, f"(c) Shared touches: {sh['printed_crosses_160x200mm']['trials']} trials, 1 mm noise PRIOR")

    ax = axs[1, 0]
    cs = r["camera_synthetic"]["zone_corner_error_max_mm"]
    dist(ax, 0, cs["one_placement"], TEXT2, "synthetic corners, 0.2 px")
    dist(ax, 1, cs["five_placements"], AQUA)
    cr = r["camera_rendered"]["zone_corner_error_max_mm"]
    ax.plot([0, 1], [cr["one_placement"], cr["five_placements"]], "D", color=ORANGE, ms=6, label="rendered board (noise-free renders)")
    ax.axhline(3.0, color=TEXT, lw=1, ls="--")
    ax.set_yscale("log")
    ax.set_xticks([0, 1], ["one placement", "five placements"], fontsize=9)
    ax.set_ylabel("worst error at the zone's corners (mm)", color=TEXT)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    style(ax, "(d) Camera extrinsics on the table plane")

    ax = axs[1, 1]
    pc = r["pipeline"]["cameras"]
    cams = [("five_placements", "fitted\n(5 placements)"), ("one_placement_0p2px", "1 placement,\n0.2 px"),
            ("tilted_3deg_about_R0", "fitted, tilted\n3° about R0"), ("yawed_1deg_about_R0", "fitted, turned\n1° about R0")]
    for k, (key, _) in enumerate(cams):
        dist(ax, 3 * k, pc[key]["r0_rms_mm"], TEXT2, "at R0 (C1–C4, both arms)" if k == 0 else None)
        dist(ax, 3 * k + 1, pc[key]["far_rms_mm"], AQUA, "away from R0 (R1–R4, nearer arm)" if k == 0 else None)
    ax.axhline(3.0, color=TEXT, lw=1, ls="--")
    ax.text(10.4, 3.15, "3 mm bar", ha="right", fontsize=8.5, color=TEXT)
    ax.set_xticks([3 * k + 0.5 for k in range(len(cams))], [lab for _, lab in cams], fontsize=8.5)
    ax.set_ylabel("cross-check RMS over 8 touches (mm)", color=TEXT)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    style(ax, f"(e) Whole chain, {r['pipeline']['trials']} trials: the far touches catch a bad camera")

    ax = axs[1, 2]
    k = 0
    ticks = []
    for side, col in SIDES.items():
        sv = r["servo"][side]
        for j, v in sv["model_servo"]["joints"].items():
            w = sv["servo_with_accel_ramp"]["joints"][j]
            ax.plot([k, k], [v["match_prior"] * 100, v["match_fit"] * 100], color=col, lw=1, alpha=0.6)
            ax.plot(k, v["match_prior"] * 100, "o", mfc="none", color=col, ms=5)
            ax.plot(k, v["match_fit"] * 100, "o", color=col, ms=5)
            ax.plot(k, w["match_fit"] * 100, "^", color=col, ms=6)
            ticks.append(j.split("_", 1)[1].replace("_joint", "").replace("_", " "))
            k += 1
    ax.axhline(20, color=TEXT, lw=1, ls="--")
    ax.text(k - 0.5, 21, "20% bar", ha="right", fontsize=8.5, color=TEXT)
    ax.set_xticks(range(k), ticks, rotation=60, ha="right", fontsize=7.5)
    ax.set_ylabel("|tracking error sim - real| / real (%)", color=TEXT)
    ax.plot([], [], "o", mfc="none", color=TEXT2, label="Simulo's model before the fit")
    ax.plot([], [], "o", color=TEXT2, label="after the fit")
    ax.plot([], [], "^", color=TEXT2, label="after the fit, servo with an accel ramp")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    style(ax, "(f) Servo response (left: blue, right: orange)")

    fig.suptitle(f"E3 calibration on synthetic and rendered data, run {d['run_id']}", x=0.01, ha="left", fontsize=12, color=TEXT)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110, metadata={"Software": None})
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
