"""Figure and clip: E1 in simulation, rendered ZED Mini pairs through the frozen depth pipeline (decision 034).

Reads runs/<run_id>/ of an E1 evaluation run (default: the latest `*-E-depth-eval` registry line): summary.json and the
figure arrays of its first seed (figure_<seed>_<phase>.npz, one per logged fold phase). Writes

- docs/studies/depth/e1-depth.png (default): top two rows, the flat shirt (start_settle) and the folded shirt
  (final_settle) of that seed: the left and right images over the grid's crop, the SGBM height above the table per
  pixel, the observation grid's height channel (cells off the cloth mask blank), and the grid's error against the grid
  built the same way from the rendered ground-truth depth (maps of the clipped heights; the MAE printed is the run's own,
  on unclipped heights). Bottom row, over every evaluation seed: the cloth-cell height
  error by the mesh's layer count (interior cells, frozen pipeline against decision 008's matcher), the texture
  ablation (the same flat and folded captures with a solid shirt and with the most textured one), and the empty-table
  plane residual per capture by table texture against E1's 2 mm bar.
- with --clip: media/clips/e1-depth-phases.mp4 and e1-depth-phases-final.png (the five fold phases of that seed, 1.5 s
  each: left image, SGBM height, grid height, grid error), and the same frames as PNGs in the raw run directory.

    python figures/depth_e1.py [--run RUN_ID | --run-dir DIR] [--clip]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figures._placement_common import BLUE, GRID, ORANGE, RAW_ROOT, REPO_ROOT, TEXT, TEXT2  # noqa: E402

OUT_DIR = REPO_ROOT / "docs" / "studies" / "depth"
CLIPS = REPO_ROOT / "media" / "clips"
PHASES = ("start_settle", "left_side", "right_side", "hem_up", "final_settle")
PHASE_LABEL = {"start_settle": "flat (start)", "left_side": "after the left side fold",
               "right_side": "after the right side fold", "hem_up": "after the hem fold", "final_settle": "folded (settled)"}
# Dataviz reference ramps: sequential blue (step 100 -> 700) for height, diverging blue <-> red through gray for error;
# an ordinal blue ramp (from step 250) for the texture levels.
HEIGHT_CMAP = LinearSegmentedColormap.from_list("height", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
ERROR_CMAP = LinearSegmentedColormap.from_list("error", ["#1757ac", "#84b9f3", "#efefef", "#f29595", "#ec4647"])
TEXTURE_RAMP = ("#84b9f3", "#338ced", "#0f4a96")
H_MAX_MM = 60.0
E_MAX_MM = 10.0


def find_run(run_id: str | None, path: str | None) -> Path:
    if path:
        return Path(path)
    if not run_id:
        reg = REPO_ROOT / "experiments" / "registry.jsonl"
        ids = [json.loads(line)["run_id"] for line in reg.read_text().splitlines() if line.strip()]
        ids = [i for i in ids if i.endswith("-E-depth-eval")]
        if not ids:
            raise SystemExit("no *-E-depth-eval registry line: run python -m real.depth.e1_sim eval")
        run_id = ids[-1]
    for d in (REPO_ROOT / "runs" / run_id, RAW_ROOT / "runs" / run_id):
        if d.exists():
            return d
    raise SystemExit(f"run {run_id} not found under runs/ or {RAW_ROOT / 'runs'}")


def load_phase(run: Path, seed: int, phase: str) -> dict:
    from real.depth.geometry import CameraPose, backproject

    z = dict(np.load(run / f"figure_{seed}_{phase}.npz"))
    u0, v0, u1, v1 = (int(x) for x in z["roi"])
    pose = CameraPose(z["R"], z["t"])
    d = z["depth"]
    P = backproject(np.where(np.isfinite(d), d, np.float32(1.0)), z["K"], pose, (u0, v0))
    h = np.where(np.isfinite(d), P[..., 2], np.nan) * 1000.0
    gm = z["grid_mask"] > 0
    err = np.where(gm, (z["grid_height"] - z["gt_grid_height"]) * 1000.0, np.nan)
    return {"left": z["left"][v0:v1, u0:u1], "right": z["right"][v0:v1, u0:u1], "height_px_mm": h,
            "grid_mm": np.where(gm, z["grid_height"] * 1000.0, np.nan), "grid_err_mm": err, "roi": (u0, v0, u1, v1),
            "grid_mask": gm, "gt_grid_mask": z["gt_grid_height"] > 0}


def _img(ax, a, title=None, **kw):
    im = ax.imshow(a, interpolation="nearest", **kw)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=9, color=TEXT, loc="left")
    return im


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def capture_mae(run: Path, seed: int) -> dict[str, float]:
    """The run's own cloth-cell MAE per phase (frozen; unclipped heights on cells both grids mark as cloth)."""
    out = {}
    for line in (run / "frames.jsonl").read_text().splitlines():
        f = json.loads(line)
        if f["seed"] == seed and f["config"] == "frozen" and f["kind"] == "cloth" and f.get("ablation_texture") is None:
            out[f["phase"]] = f["cell_mae_mm"]
    return out


def figure(run: Path, out: Path) -> Path:
    S = json.loads((run / "summary.json").read_text())
    seed = int(S["figures"][0].split("_")[1])
    cfg = S["summary"]["configs"]
    fro, base = cfg["frozen"], cfg["baseline"]
    mae = capture_mae(run, seed)
    fig = plt.figure(figsize=(17, 11))
    outer = fig.add_gridspec(3, 1, height_ratios=[1, 1, 1.0], hspace=0.42, top=0.95, bottom=0.06, left=0.04, right=0.98)
    row_axes = []
    for r, ph in enumerate(("start_settle", "final_settle")):
        d = load_phase(run, seed, ph)
        g = outer[r].subgridspec(1, 5, wspace=0.06, width_ratios=[1, 1, 1, 0.82, 0.82])
        axs = [fig.add_subplot(g[0, i]) for i in range(5)]
        row_axes.append(axs)
        lbl = "Flat" if ph == "start_settle" else "Folded"
        _img(axs[0], d["left"], f"{lbl}: left image (rectified crop)")
        _img(axs[1], d["right"], "right image")
        im_h = _img(axs[2], d["height_px_mm"], "SGBM height above the table (per pixel)", cmap=HEIGHT_CMAP, vmin=0, vmax=H_MAX_MM)
        _img(axs[3], d["grid_mm"], "grid height on the mask (5 mm cells)", cmap=HEIGHT_CMAP, vmin=0, vmax=H_MAX_MM)
        im_e = _img(axs[4], d["grid_err_mm"], "grid minus ground-truth grid", cmap=ERROR_CMAP, vmin=-E_MAX_MM, vmax=E_MAX_MM)
        for a in axs[3:]:
            a.set_facecolor("#f6f6f6")
        axs[4].text(0.02, 0.02, f"cloth-cell MAE {mae[ph]:.1f} mm (run metric)", transform=axs[4].transAxes,
                    fontsize=7.5, color=TEXT, va="bottom")
    cb = fig.colorbar(im_h, ax=[row_axes[0][2], row_axes[1][2], row_axes[0][3], row_axes[1][3]], location="bottom",
                      fraction=0.035, pad=0.03, aspect=50)
    cb.set_label("height above the table (mm)", fontsize=8, color=TEXT2)
    cb.ax.tick_params(labelsize=7, colors=TEXT2)
    cb2 = fig.colorbar(im_e, ax=[row_axes[0][4], row_axes[1][4]], location="bottom", fraction=0.035, pad=0.03, aspect=25)
    cb2.set_ticks([-10, -5, 0, 5, 10])
    cb2.set_label("SGBM grid minus ground-truth grid (mm)", fontsize=8, color=TEXT2)
    cb2.ax.tick_params(labelsize=7, colors=TEXT2)

    g = outer[2].subgridspec(1, 3, wspace=0.28, width_ratios=[1.6, 1.0, 1.0])
    ax, bx, cx = (fig.add_subplot(g[0, i]) for i in range(3))
    keys = list(fro["cloth_cells"]["all"]["by_layers"])
    x = np.arange(len(keys))
    w = 0.38
    for off, s, col, name in ((-w / 2, fro, BLUE, "frozen (decision 034)"), (w / 2, base, ORANGE, "decision 008's matcher")):
        bl = s["cloth_cells"]["all"]["by_layers"]
        y = [bl[k].get("mae_mm", np.nan) for k in keys]
        ax.bar(x + off, y, w * 0.92, color=col, label=name, zorder=2)
    n = [fro["cloth_cells"]["all"]["by_layers"][k]["cells"] for k in keys]
    ax.set_xticks(x, [f"{k}\n{c:,}" for k, c in zip(keys, n)])
    ax.set_xlabel("layers under the cell centre (mesh)  /  interior cells scored", fontsize=8, color=TEXT2)
    ax.set_ylabel("cloth-cell height MAE (mm)", fontsize=8, color=TEXT2)
    ax.set_title("Height error by layer count, every phase, all evaluation seeds", fontsize=9, color=TEXT, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _style(ax)

    ab = fro.get("texture_ablation", {})
    groups = (("start_settle", "flat", "flat"), ("final_settle", "folded", "folded"))
    levels = [("0", "solid shirt (texture 0)")]
    levels += [("sampled", "as sampled")]
    levels += [(k, f"texture {k}") for k in sorted(ab) if k != "0"]
    w = 0.8 / len(levels)
    for i, (k, name) in enumerate(levels):
        y = []
        for ph, grp, _ in groups:
            y.append(fro["cloth_cells"][grp]["mae_mm"] if k == "sampled" else ab.get(k, {}).get(ph, {}).get("mae_mm", np.nan))
        bx.bar(np.arange(2) + (i - (len(levels) - 1) / 2) * w, y, w * 0.92, color=TEXTURE_RAMP[min(i, 2)], label=name, zorder=2)
    bx.set_xticks(np.arange(2), [g[2] for g in groups])
    bx.set_ylabel("cloth-cell height MAE (mm)", fontsize=8, color=TEXT2)
    bx.set_title("Shirt texture (frozen pipeline)", fontsize=9, color=TEXT, loc="left")
    bx.legend(frameon=False, fontsize=7.5, loc="upper left")
    _style(bx)

    frames = [json.loads(line) for line in (run / "frames.jsonl").read_text().splitlines()]
    kinds = ("speckle", "grain", "plain")
    rng = np.random.default_rng(0)
    for i, k in enumerate(kinds):
        # Every point is the frozen pipeline (blue, as in the layer panel); the marker tells the two table regions apart.
        for key, off, filled in (("plane_rms_mm", -0.15, False), ("plane_region_rms_mm", 0.15, True)):
            v = [f[key] for f in frames if f["config"] == "frozen" and f["kind"] == "empty" and f["table_kind"] == k
                 and f.get(key) is not None]
            if v:
                cx.scatter(i + off + rng.uniform(-0.08, 0.08, len(v)), v, s=16, marker="o" if not filled else "D",
                           facecolor=BLUE if filled else "white", edgecolor=BLUE, linewidth=1.0, zorder=3)
    cx.scatter([], [], s=16, marker="o", facecolor="white", edgecolor=BLUE, label="table pixels in the grid's rectangle")
    if any("plane_region_rms_mm" in f for f in frames):
        cx.scatter([], [], s=16, marker="D", color=BLUE, label="table pixels in the fold region (decision 008)")
    cx.axhline(2.0, color=TEXT, lw=0.8, zorder=1)
    cx.text(-0.45, 2.1, "E1 bar 2 mm", fontsize=7, color=TEXT, ha="left", va="bottom")
    cx.set_xticks(range(3), [f"{k}\n{sum(f['config'] == 'frozen' and f['kind'] == 'empty' and f['table_kind'] == k for f in frames)} captures" for k in kinds])
    cx.set_xlabel("table texture", fontsize=8, color=TEXT2)
    cx.set_ylabel("empty-table plane residual (mm RMS)", fontsize=8, color=TEXT2)
    cx.set_yscale("log")
    cx.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    cx.set_title("Empty table, frozen pipeline", fontsize=9, color=TEXT, loc="left")
    cx.legend(frameon=False, fontsize=7, loc="upper left")
    cx.set_ylim(0.1, 40)
    _style(cx)
    fig.suptitle(f"E1 in simulation: rendered ZED Mini pairs (HD2K, 0.94 m) through the frozen SGBM pipeline. "
                 f"Images: evaluation seed {seed}. Run {S['run_id']}", fontsize=10.5, color=TEXT, x=0.01, ha="left", y=0.99)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def _panel(a: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    import cv2

    return cv2.resize(a, size, interpolation=cv2.INTER_AREA if a.shape[1] > size[0] else cv2.INTER_NEAREST)


def _colour(v: np.ndarray, cmap, lo: float, hi: float) -> np.ndarray:
    rgba = cmap(np.clip((np.nan_to_num(v, nan=lo) - lo) / (hi - lo), 0, 1))
    rgb = (rgba[..., :3] * 255).astype(np.uint8)
    rgb[~np.isfinite(v)] = (246, 246, 246)
    return rgb


def clip(run: Path) -> list[Path]:
    """Five phases, 1.5 s each at 10 fps, 1600 x 450: left | SGBM height | grid height | grid error."""
    import cv2

    S = json.loads((run / "summary.json").read_text())
    seed = int(S["figures"][0].split("_")[1])
    mae = capture_mae(run, seed)
    W, H, top = 400, 400, 50
    raw = RAW_ROOT / "runs" / S["run_id"]
    frames_dir = (raw if raw.exists() else run) / "clip_frames"  # raw frames live outside the repo
    frames_dir.mkdir(exist_ok=True)
    CLIPS.mkdir(parents=True, exist_ok=True)
    mp4 = CLIPS / "e1-depth-phases.mp4"
    vw = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"avc1"), 10.0, (4 * W, H + top))
    if not vw.isOpened():
        raise RuntimeError("OpenCV could not open an H.264 writer")
    last = None
    written = []
    try:
        for i, ph in enumerate(PHASES):
            d = load_phase(run, seed, ph)
            h, w = d["left"].shape[:2]
            size_img = (W, int(round(W * h / w))) if w / h >= W / H else (int(round(H * w / h)), H)
            gh, gw = d["grid_mm"].shape
            size_grid = (W, int(round(W * gh / gw)))
            tiles = [_panel(d["left"], size_img), _panel(_colour(d["height_px_mm"], HEIGHT_CMAP, 0, H_MAX_MM), size_img),
                     _panel(_colour(d["grid_mm"], HEIGHT_CMAP, 0, H_MAX_MM), size_grid),
                     _panel(_colour(d["grid_err_mm"], ERROR_CMAP, -E_MAX_MM, E_MAX_MM), size_grid)]
            canvas = np.full((H + top, 4 * W, 3), 255, np.uint8)
            for j, t in enumerate(tiles):
                y0 = top + (H - t.shape[0]) // 2
                x0 = j * W + (W - t.shape[1]) // 2
                canvas[y0:y0 + t.shape[0], x0:x0 + t.shape[1]] = t
            heads = ("left image", f"SGBM height, 0-{H_MAX_MM:.0f} mm", "grid height (5 mm cells)",
                     f"grid error, +-{E_MAX_MM:.0f} mm (cell MAE {mae[ph]:.1f} mm)")
            bgr = np.ascontiguousarray(canvas[:, :, ::-1])
            cv2.putText(bgr, f"E1 sim, seed {seed}: {PHASE_LABEL[ph]} ({i + 1}/5)", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (25, 25, 25), 1, cv2.LINE_AA)
            for j, s in enumerate(heads):
                cv2.putText(bgr, s, (j * W + 8, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (102, 102, 102), 1, cv2.LINE_AA)
            p = frames_dir / f"{i}_{ph}.png"
            cv2.imwrite(str(p), bgr)
            written.append(p)
            for _ in range(15):
                vw.write(bgr)
            last = bgr
    finally:
        vw.release()
    still = CLIPS / "e1-depth-phases-final.png"
    cv2.imwrite(str(still), last)
    return [mp4, still, frames_dir]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--run-dir")
    ap.add_argument("--out", default=str(OUT_DIR / "e1-depth.png"))
    ap.add_argument("--clip", action="store_true")
    args = ap.parse_args(argv)
    run = find_run(args.run, args.run_dir)
    print(figure(run, Path(args.out)))
    if args.clip:
        for p in clip(run):
            print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
