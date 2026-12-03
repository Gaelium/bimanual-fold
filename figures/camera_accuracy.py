"""Figure: expected height error against camera height per resolution, and SGBM on rendered pairs (decision 008).

Reads runs/<run_id>/result.json of the camera study; writes docs/studies/camera/accuracy.png.
Left: the worst height error over the region (sigma_z = z^2 sigma_d / (f B), straight-down
camera) against the optical centres' height, per resolution, at the 0.1 px disparity prior
(solid) and the 0.2 px prior (dashed); the 2 mm line is E1's plane-residual bar; dots mark each
resolution's lowest height that covers the region at every corner of the mounting tolerance;
the grey band is where the camera would be inside the arms' reach (envelope height bound plus
the margin). Middle and right: OpenCV SGBM on noise-free rendered pairs at the chosen camera's
working distance, per resolution, over one pixel of table disparity (the camera raised in
eight steps; SGBM's sub-pixel error depends on the fractional disparity), and, at the right
end of each line, the chosen pose turned by the mounting tolerance (1 deg): the plane
residual (middle; E1 bar 2 mm RMS) and the 10 mm step's error (right; E1 band +-2 mm).

    python figures/camera_accuracy.py [--run RUN_ID | --run-dir DIR]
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
from figures._camera_common import OUT_DIR, YELLOW, load, run_dir  # noqa: E402
from figures._placement_common import AQUA, BLUE, GRID, ORANGE, TEXT, TEXT2  # noqa: E402

COLORS = {"HD2K": BLUE, "HD1080": ORANGE, "HD720": AQUA, "WVGA": YELLOW}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--run-dir")
    ap.add_argument("--out", default="accuracy.png")
    args = ap.parse_args(argv)
    res, _ = load(run_dir(args.run, args.run_dir))
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(16, 5.4), constrained_layout=True, gridspec_kw={"width_ratios": [1.35, 1, 1]})
    rows = [r for r in res["sweep"] if r["pitch_deg"] == 0]
    for mode, col in COLORS.items():
        rr = sorted((r for r in rows if r["mode"] == mode), key=lambda r: r["h_m"])
        h = np.array([r["h_m"] for r in rr])
        ax.plot(h, [r["sigma_height_max_mm"]["nominal"] for r in rr], color=col, lw=2, label=f"{mode}")
        ax.plot(h, [r["sigma_height_max_mm"]["pessimistic"] for r in rr], color=col, lw=1.2, ls="--")
        low = res["lowest_covering_height"].get(f"{mode}|0")
        if low:
            ax.plot(low["h_m"], low["sigma_height_max_mm"]["nominal"], "o", ms=7, color=col, mec="white", mew=1.5)
    env = res["envelope"]["height_bound_m"] + res["platform_margin_m"]
    ax.axvspan(0.6, env, color="#d9d9d9", alpha=0.5, lw=0)
    ax.text(env - 0.005, 0.1, "camera box\ninside the\narms' reach", ha="right", va="bottom", fontsize=7, color=TEXT2)
    ax.axhline(2.0, color=TEXT, lw=0.8)
    ax.text(1.19, 2.05, "E1: plane residual ≤ 2 mm RMS", ha="right", va="bottom", fontsize=7, color=TEXT)
    ch = res["chosen"]
    ax.annotate(f"chosen: {ch['mode']}, {ch['h_m']:.2f} m", (ch["h_m"], ch["sigma_height_max_mm"]["nominal"]),
                xytext=(ch["h_m"] + 0.04, 0.35), fontsize=8, color=TEXT, arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.6))
    ax.plot([], [], color=TEXT2, lw=2, label="σd = 0.1 px (prior)")
    ax.plot([], [], color=TEXT2, lw=1.2, ls="--", label="σd = 0.2 px (prior)")
    ax.plot([], [], "o", color=TEXT2, mec="white", label="lowest height covering the region (tolerance)")
    ax.set_xlim(0.69, 1.21)
    ax.set_ylim(0, 4.8)
    ax.set_xlabel("optical centres' height above the table (m)", fontsize=8, color=TEXT2)
    ax.set_ylabel("worst height error over the region, σ (mm)", fontsize=8, color=TEXT2)
    ax.set_title("Expected depth noise, straight-down camera", fontsize=10, color=TEXT)
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(0.09, 1.0))
    sg = res["sgbm_sim"]
    tilt_x = 1.08
    for key, a, title, bar in (("plane_residual_rms_mm", bx, "plane residual on the empty table (RMS, mm)", 2.0),
                               ("step_error_mm", cx, "10 mm step: measured minus 10 mm (mm)", 2.0)):
        if key == "step_error_mm":
            a.axhspan(-bar, bar, color="#d9d9d9", alpha=0.5, lw=0)
            a.axhline(0, color=GRID, lw=0.8)
        else:
            a.axhline(bar, color=TEXT, lw=0.8)
        for mode, col in COLORS.items():
            sw = sg["disparity_sweep"][mode]
            frac = np.array([r["table_disparity_px"] % 1.0 for r in sw])
            o = np.argsort(frac)
            a.plot(frac[o], np.array([r[key] for r in sw])[o], "-o", color=col, lw=1.8, ms=4, label=mode)
            a.plot(tilt_x, sg["tilted"][mode][key], "D", color=col, ms=6, mec="white", mew=1.0)
        a.set_xticks([0, 0.25, 0.5, 0.75, tilt_x], ["0", "0.25", "0.5", "0.75", "tilted\n1°"])
        a.set_xlabel("fractional part of the table's disparity (px)", fontsize=8, color=TEXT2)
        a.set_ylabel(title, fontsize=8, color=TEXT2)
    bx.text(0.0, 2.05, "E1: ≤ 2 mm RMS", ha="left", va="bottom", fontsize=7, color=TEXT)
    cx.text(0.0, 1.9, "E1: within ±2 mm", ha="left", va="top", fontsize=7, color=TEXT)
    bx.set_title("OpenCV SGBM on noise-free rendered pairs", fontsize=10, color=TEXT)
    cx.set_title(f"same, 10 mm step (camera at {res['chosen']['h_m']:.2f} m)", fontsize=10, color=TEXT)
    bx.legend(fontsize=7, frameon=False, loc="upper right")
    for a in (ax, bx, cx):
        a.tick_params(labelsize=7, colors=TEXT2)
        for sp in a.spines.values():
            sp.set_color(GRID)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / args.out
    fig.savefig(out, dpi=110)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
