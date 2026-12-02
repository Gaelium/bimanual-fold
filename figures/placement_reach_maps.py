"""Figure: one arm's reach maps in its base frame, per grasp family (placement study, decision 007).

Reads runs/<run_id>/reach_maps.npz; writes docs/studies/placement/reach-maps.png.
Colour = how many of the 24 commanded yaws (15 deg apart) the IK solves with the
table and self-collision checks; white = none. The arm points along -y at q = 0.

    python figures/placement_reach_maps.py [--run RUN_ID]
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
from figures._placement_common import OUT_DIR, TEXT, TEXT2, run_dir  # noqa: E402
from training.studies.placement import reach_map as rm  # noqa: E402

TITLES = {
    "td_pick": "Top-down pick (TCP 16.5 mm)",
    "td_place": "Top-down place (TCP 30 mm)",
    "tilt75": "Pinch tilted 75°",
    "tilt60": "Pinch tilted 60°",
    "tilt45": "Pinch tilted 45°",
    "scoop30": "Scoop 30° (fin 1 mm into table)",
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    args = ap.parse_args(argv)
    maps, _ = rm.load(run_dir(args.run) / "reach_maps.npz")
    r = np.array(rm.R_GRID_M)
    phi = np.radians(rm.PHI_GRID_DEG)
    dr, dphi = r[1] - r[0], phi[1] - phi[0]
    fig, axes = plt.subplots(2, 3, figsize=(12, 8.4), constrained_layout=True)
    cmap = matplotlib.colormaps["Blues"].copy()
    cmap.set_under("white")
    for ax, (name, title) in zip(axes.ravel(), TITLES.items()):
        n = maps[name].ok.sum(axis=2)
        for i in range(len(r)):
            for j in range(len(phi)):
                if n[i, j] == 0:
                    continue
                a0, a1 = phi[j] - dphi / 2, phi[j] + dphi / 2
                r0, r1 = r[i] - dr / 2, r[i] + dr / 2
                th = np.linspace(a0, a1, 4)
                xs = np.r_[r0 * np.cos(th), r1 * np.cos(th[::-1])]
                ys = np.r_[r0 * np.sin(th), r1 * np.sin(th[::-1])]
                ax.fill(xs, ys, color=cmap(0.25 + 0.75 * n[i, j] / 24), lw=0.4)
        for rr in (0.1, 0.2, 0.3, 0.4, 0.5):
            t = np.linspace(0, 2 * math.pi, 200)
            ax.plot(rr * np.cos(t), rr * np.sin(t), color="#d9d9d9", lw=0.5, zorder=0)
            ax.text(rr * math.cos(math.radians(60)), rr * math.sin(math.radians(60)), f"{rr:.1f}", fontsize=7, color=TEXT2)
        ax.add_patch(plt.Rectangle((-0.069, -0.045), 0.139, 0.126, fc="#bdbdbd", ec="none"))
        ax.annotate("", xy=(0, -0.12), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=TEXT, lw=1))
        rows = np.flatnonzero(n.any(axis=1))
        rng = f"{r[rows[0]]:.2f}–{r[rows[-1]]:.2f} m" if len(rows) else "none"
        ax.set_title(f"{title}\nreach {rng}", fontsize=10, color=TEXT)
        ax.set_aspect("equal")
        ax.set_xlim(-0.58, 0.58)
        ax.set_ylim(-0.58, 0.58)
        ax.tick_params(labelsize=7, colors=TEXT2)
        for s in ax.spines.values():
            s.set_color("#d9d9d9")
    sm = matplotlib.cm.ScalarMappable(cmap=matplotlib.colors.ListedColormap([cmap(0.25 + 0.75 * k / 24) for k in range(1, 25)]),
                                      norm=matplotlib.colors.Normalize(0.5, 24.5))
    cb = fig.colorbar(sm, ax=axes, shrink=0.6, label="yaws solved (of 24)")
    cb.ax.tick_params(labelsize=8)
    fig.suptitle("One AM-ARM200's reach on the table, base frame (m); grey = base, arrow = arm direction at q = 0", fontsize=11, color=TEXT)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "reach-maps.png"
    fig.savefig(out, dpi=110)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
