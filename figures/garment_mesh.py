"""Figure: the sewn T-shirt mesh, its seams, openings and keypoints, and one perturbed start (decision 027).

Reads runs/<run_id>/meshes/nominal_x1.0.json and seed_<k>.json of the garment
mesh study (default: the latest *-B-garment-mesh line in
experiments/registry.jsonl; --run to pick one; --seed for the perturbed panel,
default the first saved seed with a tuck); writes
docs/studies/garment/garment-mesh.png.

Panels: (a) front panel, top view: triangles, the eight seams, the front edges
of the four openings, the fold keypoints; (b) back panel, top view, with the
band between the two necklines and the back-only keypoints; (c) a randomized
start (size, proportions, wrinkles, tuck), top view coloured by height;
(d) cross-sections across the body (z stretched) of the flat shirt and of that
start, showing the two layers, the seam vertices between them and the table.

    python figures/garment_mesh.py [--run RUN_ID] [--seed K]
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
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figures._placement_common import AQUA, BLUE, GRID, ORANGE, TEXT, TEXT2  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = REPO_ROOT / "docs" / "studies" / "garment" / "garment-mesh.png"
FRONT, BACK, SEAM = 0, 1, 2
SHORT = {
    "shoulder_left": "shoulder L", "shoulder_right": "shoulder R", "sleeve_tip_left": "sleeve tip L",
    "sleeve_tip_right": "sleeve tip R", "armpit_left": "armpit L", "armpit_right": "armpit R",
    "hem_left": "hem L", "hem_right": "hem R", "collar_front": "collar front", "collar_back": "collar back",
}


def latest_run() -> str:
    lines = [json.loads(s) for s in (REPO_ROOT / "experiments" / "registry.jsonl").read_text().splitlines() if s.strip()]
    ids = [x["run_id"] for x in lines if x["run_id"].endswith("-B-garment-mesh")]
    if not ids:
        raise SystemExit("no *-B-garment-mesh run in the registry; run python -m training.garment.mesh_study")
    return ids[-1]


def load(run: str, name: str) -> dict:
    from training.garment.mesh_study import RAW_ROOT

    for root in (REPO_ROOT / "runs" / run, RAW_ROOT / "runs" / run):
        p = root / "meshes" / name
        if p.exists():
            return json.loads(p.read_text())
    raise SystemExit(f"meshes/{name} of run {run} not found under runs/ or ../bimanual-fold-raw/runs/")


def _panel(ax, d: dict, panel: int, color: str) -> None:
    v = np.array(d["vertices"]) * 100
    t = np.array(d["triangles"])[np.array(d["triangle_panel"]) == panel]
    ax.add_collection(PolyCollection(v[t][:, :, :2], facecolors=color, alpha=0.10, edgecolors=color, linewidths=0.35))
    segs = [v[c][:, :2] for c in d["seams"].values()]
    ax.add_collection(LineCollection(segs, colors=AQUA, linewidths=2.2, zorder=3))
    all_t = np.array(d["triangles"])
    tri_panel = np.array(d["triangle_panel"])
    edge_panel = {}
    for f, tri in enumerate(all_t):
        for x0, x1 in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            edge_panel.setdefault((min(x0, x1), max(x0, x1)), []).append(int(tri_panel[f]))
    chain = [v[[a, b], :2] for loop in d["openings"].values() for a, b in zip(loop, loop[1:] + loop[:1])
             if edge_panel[(min(a, b), max(a, b))] == [panel]]
    ax.add_collection(LineCollection(chain, colors=TEXT, linewidths=1.4, linestyles=(0, (3, 2)), zorder=3))
    ax.set_aspect("equal")
    ax.autoscale_view()


def _keypoints(ax, d: dict, side: str, names) -> None:
    v = np.array(d["vertices"]) * 100
    for n in names:
        i = d["keypoints"][n][side]
        if i is None:
            continue
        x, y = v[i, :2]
        ax.plot(x, y, "o", ms=5, mfc="white", mec=TEXT, mew=1.2, zorder=5)
        dx = -1.0 if x < 0 else 1.0
        ax.annotate(SHORT.get(n, n), (x, y), xytext=(6 * dx, 4), textcoords="offset points", fontsize=7, color=TEXT,
                    ha="left" if dx > 0 else "right", zorder=6)


def _section(ax, d: dict, pos: np.ndarray, y0: float, color_by_panel: bool, label: str, dz: float) -> None:
    """Triangles cut by the plane y = y0: one segment each, (x, z) in cm and mm."""
    t = np.array(d["triangles"])
    tp = np.array(d["triangle_panel"])
    segs, cols = [], []
    for f, tri in enumerate(t):
        pts = []
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            ya, yb = pos[a, 1], pos[b, 1]
            if (ya - y0) * (yb - y0) < 0:
                s = (y0 - ya) / (yb - ya)
                p = pos[a] + s * (pos[b] - pos[a])
                pts.append((p[0] * 100, p[2] * 1000 + dz))
        if len(pts) == 2:
            segs.append(pts)
            cols.append(BLUE if tp[f] == FRONT else ORANGE)
    ax.add_collection(LineCollection(segs, colors=cols if color_by_panel else TEXT2, linewidths=1.3))
    ax.text(50 * (pos[:, 0].min() + pos[:, 0].max()), dz + 8.5, label, fontsize=7.5, color=TEXT2, va="bottom", ha="center")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--seed", type=int)
    args = ap.parse_args(argv)
    run = args.run or latest_run()
    nom = load(run, "nominal_x1.0.json")
    if args.seed is None:
        seed = next(k for k in range(8) if load(run, f"seed_{k}.json")["meta"]["tuck"] is not None)
    else:
        seed = args.seed
    pert = load(run, f"seed_{seed}.json")
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
                         "ytick.color": TEXT2, "axes.titlecolor": TEXT, "axes.titlesize": 9})
    fig, axes = plt.subplots(2, 2, figsize=(13, 10.2), constrained_layout=True)
    (a, b), (c, e) = axes
    n = len(nom["vertices"])
    vp = np.array(nom["vertex_panel"])
    _panel(a, nom, FRONT, BLUE)
    _keypoints(a, nom, "front", [k for k in SHORT if k != "collar_back"])
    a.set_title(f"(a) Front panel, top view: {int((vp == FRONT).sum())} front + {int((vp == SEAM).sum())} seam vertices")
    _panel(b, nom, BACK, ORANGE)
    v = np.array(nom["vertices"]) * 100
    top = v[:, 1].max()
    fneck = [i for i in nom["openings"]["collar"] if vp[i] == FRONT]
    b.plot(v[fneck, 0], v[fneck, 1], color=ORANGE, lw=1.0, ls=":", zorder=4)
    b.annotate("band between the necklines\n(meshed on its own)", (0, top - 2.2), xytext=(0, top + 3.5), fontsize=7, color=TEXT2,
               ha="center", arrowprops={"arrowstyle": "-", "color": TEXT2, "lw": 0.6})
    _keypoints(b, nom, "back", ["collar_back", "collar_front", "sleeve_tip_left", "sleeve_tip_right"])
    b.set_title(f"(b) Back panel, top view: {int((vp == BACK).sum())} back vertices")
    for ax in (a, b):
        ax.set_xlabel("x (cm, shirt frame)")
        ax.set_ylabel("y (cm)")
        ax.set_ylim(v[:, 1].min() - 3, top + 7)
    a.legend(handles=[Line2D([], [], color=BLUE, lw=4, alpha=0.35, label="front triangles"),
                      Line2D([], [], color=ORANGE, lw=4, alpha=0.35, label="back triangles"),
                      Line2D([], [], color=AQUA, lw=2.2, label="seams (shared vertices)"),
                      Line2D([], [], color=TEXT, lw=1.4, ls=(0, (3, 2)), label="openings: hem, sleeves, collar"),
                      Line2D([], [], marker="o", ls="", mfc="white", mec=TEXT, label="fold keypoints")],
             loc="center", bbox_to_anchor=(0.5, 0.36), fontsize=7.5, framealpha=0.94, facecolor="white", edgecolor=GRID)
    # (c) a randomized start, coloured by height
    p0 = np.array(pert["initial_positions"])
    tp = np.array(pert["triangles"])
    order = np.argsort(p0[tp].mean(axis=1)[:, 2])  # draw low triangles first
    z_mm = p0[tp].mean(axis=1)[:, 2] * 1000
    pc = PolyCollection(p0[tp][order][:, :, :2] * 100, array=z_mm[order], cmap="Blues", edgecolors="none")
    pc.set_clim(0, max(20.0, float(z_mm.max())))
    c.add_collection(pc)
    c.set_aspect("equal")
    c.autoscale_view()
    cb = fig.colorbar(pc, ax=c, shrink=0.8)
    cb.set_label("triangle height above the table (mm)", color=TEXT2)
    meta = pert["meta"]
    tuck = meta["tuck"]["target"].replace("_", " ") if meta["tuck"] else "none"
    c.set_title(f"(c) Training seed {meta['seed']}: size x{meta['size_scale']:.3f}, {len(meta['wrinkles'])} wrinkle ridge(s),"
                f" tuck: {tuck}")
    c.set_xlabel("x (cm, shirt frame)")
    c.set_ylabel("y (cm)")
    # (d) sections across the body
    y_nom = 0.0
    _section(e, nom, np.array(nom["vertices"]), y_nom, True, "flat, nominal x1.0, y = 0", 0.0)
    ys = meta["tuck"]["point"][1] if meta["tuck"] else 0.0  # through the tuck, if any
    _section(e, pert, p0, ys, True, f"seed {meta['seed']}, y = {ys * 100:.1f} cm (drawn 25 mm higher)", 25.0)
    e.axhline(0, color=TEXT2, lw=0.8)
    e.text(0, -1.2, "table", fontsize=7, color=TEXT2, ha="center", va="top")
    e.autoscale_view()
    e.set_xlabel("x (cm)")
    e.set_ylabel("z (mm; heights not to scale with x)")
    cfg = nom["config"]
    e.set_title(f"(d) Sections: back {cfg['back_height'] * 1000:.0f} mm up, front {cfg['layer_gap'] * 1000:.0f} mm above it, seams halfway")
    e.legend(handles=[Line2D([], [], color=BLUE, lw=1.3, label="front triangles"), Line2D([], [], color=ORANGE, lw=1.3, label="back triangles")],
             loc="upper right", fontsize=7, frameon=False)
    st = nom["stats"]["edge_length_m"]
    fig.suptitle(f"Sewn T-shirt mesh, youth XS (decision 027): {n} vertices, {len(nom['triangles'])} triangles, edges "
                 f"{st['min'] * 100:.2f} / {st['mean'] * 100:.2f} / {st['max'] * 100:.2f} cm (min / mean / max). Run {run}",
                 color=TEXT, fontsize=10)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=110, facecolor="white", metadata={"Software": None})
    print(f"wrote {OUT.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
