"""Gate B figure: layering after each fold and worst edge stretch at rest over the Gate B episodes (decision 029).

    python figures/gate_b.py --fold RUN_ID --stress RUN_ID [--depth RUN_ID] [--score RUN_ID]
    python figures/gate_b.py --fold CHUNK ... --stress CHUNK ... --score RUN_ID --depth RUN_ID --out docs/studies/gate-b-friction

Reads each run's episodes.jsonl (runs/<run_id>/ or ../bimanual-fold-raw/runs/<run_id>/) and, with --depth, the depth run's
figure_<seed>.npz and summary.json, and writes:
- docs/studies/gate-b/gate-b.png: (left) the share of vertices inside another layer after each fold over the fold
  episodes, as a cumulative distribution on a log axis with Gate B's 1% and each fold's mean marked; (right) each
  episode's worst edge stretch at rest by episode kind (fold, pick-and-place, drop) with Gate B's 1.3x marked. With
  --score (a `gate_b score` run), the stable counts and the throughput are that run's: decision 029's readings under
  Connor's answers (a shirt that fell off the table is stable and counted apart; the throughput run's measured rate);
- docs/studies/gate-b/depth-layers.png (with --depth): the depth render of the figure episode's folded shirt, the layer
  count from the mesh (E), the count read from depth (D), where they agree, and the agreement per E over every scored
  episode;
- docs/studies/gate-b/depth-order.png (with --depth, from a depth run with decision 029's reading): the figure episode's
  scored pixels by whether their height is closest to their own count's median (the order of heights, the reading made
  in Connor's place on his answer 3), and over every scored episode, the rendered height per mesh count (10th, 50th
  and 90th percentiles) with the share of pixels that match;
- the markdown summary table on stdout.

The training cloth's re-run (decision 037) runs in chunks: `--fold` and `--stress` take every chunk run, `--out` puts
the figures in their own directory, and a `--score` run with Connor's 5 Dec layering reading draws its bars per fold
(1% after each side fold, 2% after the hem fold) and no throughput line (decision 036, amendment 1). With one fold run
and one stress run and no `--out`, the figures are as they were.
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

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from training.cloth.gate_b import (FOLDS, GATE_B_EPISODES_PER_HOUR, GATE_B_LAYERING, GATE_B_STRETCH_AT_REST,  # noqa: E402
                                   fold_layering, rest_worst, stable)

OUT = REPO_ROOT / "docs" / "studies" / "gate-b"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
FOLD_COLORS = ("#9ec5f0", "#257de0", "#0b3d78")  # folds 1, 2, 3 (one hue, light to dark: the order of the folds)
KIND_COLORS = {"fold": "#257de0", "pick_place": "#f47230", "drop": "#00b894"}  # categorical slots 1-3, fixed order
KIND_NAMES = {"fold": "fold (three folds)", "pick_place": "pick-and-place", "drop": "drop"}
RED = "#d1453b"
LOG_FLOOR = 1e-4  # a fraction of 0 is drawn at the left edge of the log axis
AGREE, DISAGREE, OFF = "#b4b4b4", "#d1453b", "#ffffff"
MIN_BAR_PIXELS = 10000  # the depth figure's bars: counts E with at least this many scored pixels


def run_dir(run_id: str) -> Path:
    d = REPO_ROOT / "runs" / run_id
    if d.exists():
        return d
    from tools.robot_sim import _main_checkout_root

    main = _main_checkout_root(REPO_ROOT) or REPO_ROOT
    return main.parent / "bimanual-fold-raw" / "runs" / run_id


def load(run_id: str) -> list[dict]:
    return [json.loads(x) for x in (run_dir(run_id) / "episodes.jsonl").read_text().splitlines() if x.strip()]


def _style(ax) -> None:
    ax.tick_params(labelsize=7.5, colors=MUTED)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(MUTED)


def stretch_label(kind: str, episodes: list[dict], v_max: float, readings: dict | None = None) -> str:
    """The legend entry of one episode kind: its stable count under the protocol's definition, or under decision 029's
    readings when a score run's summary is given (a shirt that fell off the table is stable and counted apart)."""
    n = sum(1 for r in episodes if r.get("kind") == kind)
    rk = (readings or {}).get("by_kind", {}).get(kind)
    if rk is None:
        return f"{KIND_NAMES[kind]}: {sum(stable(r) for r in episodes if r.get('kind') == kind)}/{n} stable, max {v_max:.3f}x"
    fell = len(rk.get("fell_stopped_by_runner") or [])
    extra = f" ({fell} fell off the table)" if fell else ""
    return f"{KIND_NAMES[kind]}: {rk['stable']}/{n} stable{extra}, max {v_max:.3f}x"


def throughput_note(throughput: float | None, readings: dict | None = None) -> str:
    """The stretch panel's throughput line: the throughput run's measured rate when a score run gives one."""
    tp = (readings or {}).get("throughput")
    if tp and tp.get("episodes_per_hour_measured") is not None:
        return (f"\n(throughput run: {tp['episodes_per_hour_measured']:,.0f} episodes/h on {tp['processes']} processes; "
                f"bar {GATE_B_EPISODES_PER_HOUR})")
    if throughput is not None:
        return f"\n(fold run: {throughput:,.0f} episodes/h on 10 processes; bar {GATE_B_EPISODES_PER_HOUR})"
    return ""


def layering_bars(readings: dict | None) -> dict[str, float] | None:
    """The bars per fold of a score run's reading when they are not one 1% bar (Connor's 5 Dec ruling), else None."""
    bars = (readings or {}).get("layering_bars")
    if not bars or all(float(v) == GATE_B_LAYERING for v in bars.values()):
        return None
    return {f: float(bars[f]) for f in FOLDS}


def figure(episodes: list[dict], path: Path, throughput: float | None = None, readings: dict | None = None) -> None:
    fold = [r for r in episodes if r.get("kind") == "fold"]
    bars = layering_bars(readings)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for i, f in enumerate(FOLDS):
        v = np.array([fold_layering(r, i) for r in fold])
        v = np.sort(v[np.isfinite(v)])
        if not v.size:
            continue
        y = np.arange(1, v.size + 1) / v.size
        ax1.step(np.maximum(100 * v, 100 * LOG_FLOOR), 100 * y, where="post", color=FOLD_COLORS[i], lw=2,
                 label=f"after fold {i + 1} ({f.replace('_', ' ')}): mean {100 * v.mean():.2f}%")
        ax1.plot([100 * max(v.mean(), LOG_FLOOR)], [100 * np.mean(v < v.mean())], "o", color=FOLD_COLORS[i], ms=8,
                 mec="white", mew=1.5)
    if bars is None:
        ax1.axvline(100 * GATE_B_LAYERING, color=RED, lw=1.2, ls="--")
        ax1.text(100 * GATE_B_LAYERING * 1.08, 4, "Gate B: < 1%", color=RED, fontsize=7.5)
    else:  # Connor's 5 Dec ruling: the side folds' bar and the hem fold's, each on the mean
        side, hem = bars["left_side"], bars["hem_up"]
        ax1.axvline(100 * side, color=RED, lw=1.2, ls="--")
        ax1.text(100 * side * 0.93, 4, f"side folds: mean < {100 * side:g}%", color=RED, fontsize=7.5, ha="right")
        ax1.axvline(100 * hem, color=RED, lw=1.2, ls=":")
        ax1.text(100 * hem * 1.08, 4, f"hem fold: mean < {100 * hem:g}%", color=RED, fontsize=7.5)
    ax1.set_xscale("log")
    ax1.set_xlabel("vertices inside another layer (%, log scale; 0 drawn at the left edge)", fontsize=8, color=TEXT)
    ax1.set_ylabel("% of fold episodes at or below", fontsize=8, color=TEXT)
    ax1.set_title(f"Layering after each fold, {len(fold)} fold episodes\n(dots: the means)", fontsize=9, color=TEXT, loc="left")
    ax1.legend(fontsize=7, frameon=False, loc="upper left")
    ax1.grid(color=GRID, lw=0.8)
    for kind in ("fold", "pick_place", "drop"):
        v = np.array([rest_worst(r) for r in episodes if r.get("kind") == kind])
        v = np.sort(v[np.isfinite(v)])
        if not v.size:
            continue
        ax2.step(v, 100 * np.arange(1, v.size + 1) / v.size, where="post", color=KIND_COLORS[kind], lw=2,
                 label=stretch_label(kind, episodes, float(v.max()), readings))
    ax2.axvline(GATE_B_STRETCH_AT_REST, color=RED, lw=1.2, ls="--")
    ax2.text(GATE_B_STRETCH_AT_REST - 0.005, 103, "Gate B: < 1.3x", color=RED, fontsize=7.5, ha="right", va="bottom")
    ax2.set_xlabel("worst edge stretch at rest in the episode (x rest length)", fontsize=8, color=TEXT)
    ax2.set_ylabel("% of episodes at or below", fontsize=8, color=TEXT)
    title = f"Worst stretch at rest, {len(episodes)} episodes" + throughput_note(throughput, readings)
    ax2.set_title(title, fontsize=9, color=TEXT, loc="left")
    ax2.legend(fontsize=7, frameon=False, loc="center right")
    ax2.grid(color=GRID, lw=0.8)
    for ax in (ax1, ax2):
        _style(ax)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _crop(*masks: np.ndarray, pad: int = 40) -> tuple[slice, slice]:
    m = np.zeros_like(masks[0], dtype=bool)
    for k in masks:
        m |= k
    jj, ii = np.nonzero(m)
    if not jj.size:
        return slice(None), slice(None)
    return (slice(max(jj.min() - pad, 0), jj.max() + pad), slice(max(ii.min() - pad, 0), ii.max() + pad))


def depth_figure(npz: Path, summary: dict, path: Path) -> None:
    z = np.load(npz)
    E, D, inner = z["E"], z["D"], z["interior"]
    cam_h = float(z["cam_height"])
    h = (cam_h - z["depth"].astype(float)) * 1000
    sl = _crop(E >= 1)
    vmax = int(max(int(E[sl].max()), int(D[sl].max()), 1))
    fig = plt.figure(figsize=(11.5, 6.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.82])
    seed = summary.get("figure_seed")
    for k, (img, title, cmap, vmin, vm) in enumerate((
            (np.where(E >= 1, h, np.nan)[sl], f"Seed {seed}, ZED Mini left (HD2K):\nheight above the table (mm)", "viridis", 0, None),
            (np.where(E >= 1, E, np.nan)[sl].astype(float), "Layers the camera ray crosses,\nfrom the mesh (E)", "Blues", 0, vmax),
            (np.where(E >= 1, D, np.nan)[sl].astype(float), "Layers read from the depth render (D),\nsame colour scale", "Blues", 0, vmax))):
        ax = fig.add_subplot(gs[0, k])
        im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vm, interpolation="nearest")
        ax.set_title(title, fontsize=7.5, color=TEXT, loc="left", wrap=True)
        ax.set_xticks([])
        ax.set_yticks([])
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        cb.ax.tick_params(labelsize=6.5, colors=MUTED)
    ax = fig.add_subplot(gs[1, 0])
    rgb = np.ones(E.shape + (3,))
    agree = (D == E) & inner
    wrong = (D != E) & inner
    edge = (E >= 1) & ~inner
    for m, col in ((agree, AGREE), (wrong, DISAGREE), (edge, "#efefef")):
        rgb[m] = matplotlib.colors.to_rgb(col)
    ax.imshow(rgb[sl], interpolation="nearest")
    share = agree.sum() / max(inner.sum(), 1)
    ax.set_title(f"Scored pixels: D = E (grey) {100 * share:.1f}%, D != E (red);\nnear a change in E, not scored: pale", fontsize=7.5,
                 color=TEXT, loc="left")
    ax.set_xticks([])
    ax.set_yticks([])
    ax2 = fig.add_subplot(gs[1, 1:])
    per = summary.get("per_E", {})
    per = {str(k): v for k, v in per.items()}
    es = sorted(int(e) for e in per if per[e]["pixels"] >= MIN_BAR_PIXELS)
    pix = np.array([per[str(e)]["pixels"] if str(e) in per else per[e]["pixels"] for e in es], float)
    eq = np.array([per[str(e)]["equal"] if str(e) in per else per[e]["equal"] for e in es], float)
    ax2.bar(es, 100 * eq / np.maximum(pix, 1), color="#257de0", width=0.6)
    exc = [(per[str(e)] if str(e) in per else per[e]).get("excess_median_mm") for e in es]
    for e, p, q, x in zip(es, pix, eq, exc):
        label = f"{p / 1000:.0f}k px" + ("" if x is None else f"\n{x:+.1f} mm")
        ax2.text(e, 100 * q / max(p, 1) + 1.5, label, ha="center", fontsize=6.5, color=MUTED)
    ax2.axhline(100 * summary.get("pass_share", 0.9), color=RED, lw=1.2, ls="--")
    tot = summary.get("interior", {})
    ax2.set_title(f"D = E by mesh count E, {summary.get('scored')} episodes' scored pixels (E with at least {MIN_BAR_PIXELS:,} pixels):\n"
                  f"pooled over all of them {100 * tot.get('share_equal', float('nan')):.1f}% (bar {100 * summary.get('pass_share', 0.9):.0f}%), "
                  f"within one layer {100 * (tot.get('share_within_1') or float('nan')):.1f}%", fontsize=7.5, color=TEXT, loc="left")
    ax2.set_xlabel("layers from the mesh (E); under each count: scored pixels and the median height above E resting layers",
                   fontsize=8, color=TEXT)
    ax2.set_ylabel("% of scored pixels with D = E", fontsize=8, color=TEXT)
    ax2.set_ylim(0, 108)
    ax2.set_xticks(es)
    ax2.grid(axis="y", color=GRID, lw=0.8)
    _style(ax2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def order_figure(npz: Path, summary: dict, path: Path) -> None:
    """Decision 029's depth reading: which scored pixels of the figure shirt match, and the heights per mesh count."""
    from training.cloth.gate_b_depth import order_score

    z = np.load(npz)
    E, inner = z["E"], z["interior"]
    cam_h = float(z["cam_height"])
    h = cam_h - z["depth"].astype(float)
    o = order_score(h, E, inner)
    med = {g["E"]: g["median_mm"] / 1000.0 for g in o["groups"]}
    es = np.array(sorted(med))
    mv = np.array([med[e] for e in es])
    near = np.zeros_like(E, dtype=np.int64)
    if es.size:
        near[inner] = es[np.argmin(np.abs(h[inner][:, None] - mv[None, :]), axis=1)]
    sl = _crop(E >= 1)
    fig = plt.figure(figsize=(11.5, 4.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.35])
    ax = fig.add_subplot(gs[0, 0])
    rgb = np.ones(E.shape + (3,))
    for m, col in ((inner & (near == E), AGREE), (inner & (near != E), DISAGREE), ((E >= 1) & ~inner, "#efefef")):
        rgb[m] = matplotlib.colors.to_rgb(col)
    ax.imshow(rgb[sl], interpolation="nearest")
    ax.set_title(f"Seed {summary.get('figure_seed')}: scored pixels closest to their own count's\nmedian height (grey) "
                 f"{100 * o['match'] / max(o['pixels'], 1):.1f}%, to another count's (red);\nmedians rise with the count: "
                 f"{'yes' if o['medians_increase'] else 'no'}; near a change in E, not scored: pale", fontsize=7.5, color=TEXT, loc="left")
    ax.set_xticks([])
    ax.set_yticks([])
    ax2 = fig.add_subplot(gs[0, 1])
    order = summary.get("order", {})
    per = {int(k): v for k, v in (order.get("per_E") or {}).items()}
    ks = [k for k in sorted(per) if per[k]["pixels"] >= MIN_BAR_PIXELS and per[k].get("height_mm")]
    for k in ks:
        hm = per[k]["height_mm"]
        ax2.plot([k, k], [hm["p10"], hm["p90"]], color="#9ec5f0", lw=6, solid_capstyle="butt")
        ax2.plot([k], [hm["median"]], "o", color="#0b3d78", ms=5)
        ax2.text(k, hm["p90"] + 1.5, f"{100 * (per[k]['share_match'] or 0):.0f}%\n{per[k]['pixels'] / 1000:.0f}k px", ha="center",
                 fontsize=6.5, color=MUTED)
    ax2.set_title(f"Rendered height by mesh count E over {order.get('shirts')} shirts' scored pixels (10th-90th percentile, "
                  f"median;\ncounts with at least {MIN_BAR_PIXELS:,} pixels). Above each: the share closest to its own count's "
                  f"median.\nPooled {100 * (order.get('share_match') or float('nan')):.1f}% (bar {100 * order.get('pass_share', 0.9):.0f}%); "
                  f"medians rise in {order.get('shirts_medians_increase')} of {order.get('shirts')} shirts", fontsize=7.5, color=TEXT, loc="left")
    if ks:
        ax2.set_ylim(0, max(per[k]["height_mm"]["p90"] for k in ks) + 12)
    ax2.set_xlabel("layers from the mesh (E)", fontsize=8, color=TEXT)
    ax2.set_ylabel("height above the table (mm)", fontsize=8, color=TEXT)
    ax2.set_xticks(ks)
    ax2.grid(axis="y", color=GRID, lw=0.8)
    _style(ax2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def table(episodes: list[dict], fold_summary: dict | None = None) -> str:
    rows = ["| Kind | Episodes | Stable | Worst rest stretch (max) | NaN / explosion / warning / error | Inside another layer after folds 1 / 2 / 3 (mean) | Episodes >= 1% after folds 1 / 2 / 3 |",
            "| --- | --- | --- | --- | --- | --- | --- |"]
    for kind in ("fold", "pick_place", "drop"):
        k = [r for r in episodes if r.get("kind") == kind]
        if not k:
            continue
        rw = [rest_worst(r) for r in k]
        rw = [v for v in rw if math.isfinite(v)]
        bad = (sum(1 for r in k if r.get("finite") is False), sum(1 for r in k if r.get("exploded")),
               sum(1 for r in k if any((r.get("warnings") or {}).values())), sum(1 for r in k if r.get("error")))
        lay, over = "—", "—"
        if kind == "fold":
            means, ov = [], []
            for i in range(3):
                v = np.array([fold_layering(r, i) for r in k])
                v = v[np.isfinite(v)]
                means.append(f"{100 * v.mean():.2f}%")
                ov.append(f"{int((v >= GATE_B_LAYERING).sum())}")
            lay, over = " / ".join(means), " / ".join(ov)
        rows.append(f"| {KIND_NAMES[kind]} | {len(k)} | {sum(stable(r) for r in k)} | {max(rw):.3f}x | {' / '.join(map(str, bad))} | {lay} | {over} |")
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fold", required=True, nargs="+", help="the fold run, or every fold chunk")
    ap.add_argument("--stress", required=True, nargs="+", help="the stress run, or every stress chunk")
    ap.add_argument("--depth", default=None)
    ap.add_argument("--score", default=None, help="a `gate_b score` run: decision 029's readings for the stretch panel")
    ap.add_argument("--out", default=None, help="output directory (default docs/studies/gate-b)")
    args = ap.parse_args(argv)
    out = Path(args.out).resolve() if args.out else OUT
    eps = [r for rid in [*args.fold, *args.stress] for r in load(rid)]
    readings = json.loads((run_dir(args.score) / "summary.json").read_text())["summary"] if args.score else None
    throughput = None
    if len(args.fold) == 1 and layering_bars(readings) is None:  # one whole fold run: its measured rate, as before
        throughput = json.loads((run_dir(args.fold[0]) / "summary.json").read_text())["summary"].get("episodes_per_hour_measured")
    figure(eps, out / "gate-b.png", throughput, readings)
    if args.depth:
        d = run_dir(args.depth)
        s = json.loads((d / "summary.json").read_text())["summary"]
        depth_figure(d / f"figure_{s['figure_seed']}.npz", s, out / "depth-layers.png")
        if s.get("order"):
            order_figure(d / f"figure_{s['figure_seed']}.npz", s, out / "depth-order.png")
    print(table(eps))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
