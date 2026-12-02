"""Figures for docs/studies/flex-feasibility.md, from the flex sweep runs' episode logs (decision 028).

    python figures/flex_feasibility.py --screen RUN_ID[,RUN_ID...] --full RUN_ID [--final RUN_ID] [--grid RUN_ID[,RUN_ID...]]

Reads runs/<run_id>/episodes.jsonl, or ../bimanual-fold-raw/runs/<run_id>/episodes.jsonl
next to the main checkout, and writes:
- docs/studies/flex-feasibility/screen.png: every screened candidate (success, IoU, layering, stretch, speed);
- docs/studies/flex-feasibility/full.png: the >= 50-seed candidates (success with 95% Wilson intervals,
  layering after each fold, worst edge stretch, real-time factor per process);
- docs/studies/flex-feasibility/grid.png (with --grid): the same panels for every candidate on the full
  run's 50 seeds, from the grid runs plus the full run's candidates the grid runs left out.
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

from training.cloth.sweep import GATE_B_LAYERING, GATE_B_STRETCH_AT_REST, PROCESSES, wilson  # noqa: E402

OUT = REPO_ROOT / "docs" / "studies" / "flex-feasibility"
STRETCH_AXIS_MAX = 6.0  # stretch panel's right end; an exploded candidate's stretch is drawn there as ">" with its value
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"


def find_run(run_id: str) -> Path:
    from tools.robot_sim import _main_checkout_root

    for root in (REPO_ROOT / "runs", (_main_checkout_root(REPO_ROOT) or REPO_ROOT).parent / "bimanual-fold-raw" / "runs"):
        p = root / run_id / "episodes.jsonl"
        if p.exists():
            return p
    raise SystemExit(f"no episodes.jsonl for {run_id} in runs/ or ../bimanual-fold-raw/runs/")


def load(run_id: str) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for line in find_run(run_id).read_text().splitlines():
        r = json.loads(line)
        out.setdefault(r["config"], []).append(r)
    return out


def _style(ax, title: str) -> None:
    ax.set_title(title, fontsize=9, color=TEXT, loc="left")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=7.5)


def _lay(r: dict, i: int) -> float:
    st = r.get("steps", [])
    if len(st) > i and st[i].get("layering"):
        return float(st[i]["layering"]["fraction"])
    return math.nan


def screen_figure(data: dict[str, list[dict]], order: list[str], path: Path) -> None:
    names = [n for n in order if n in data]
    y = np.arange(len(names))[::-1]
    fig, axes = plt.subplots(1, 5, figsize=(14, 0.26 * len(names) + 1.6), sharey=True)
    cols = [
        ("Fold success (k of n)", lambda rs: (sum(r["metric"].get("success", False) for r in rs), len(rs)), "frac"),
        ("Footprint IoU\n(median, range)", lambda rs: [r["metric"].get("iou", math.nan) for r in rs], "range"),
        ("Inside another layer,\nafter the hem fold (max)", lambda rs: [_lay(r, 2) for r in rs], "max"),
        ("Peak edge stretch\n(max)", lambda rs: [r.get("peak_stretch") or math.nan for r in rs], "max"),
        ("Real-time factor\nper process (mean)", lambda rs: [r.get("rtf", math.nan) if r.get("ok") else math.nan for r in rs], "mean"),
    ]
    for ax, (title, fn, kind) in zip(axes, cols):
        for yi, n in zip(y, names):
            rs = data[n]
            c = ORANGE if n.startswith("base") else BLUE
            v = fn(rs)
            if kind == "frac":
                k, m = v
                ax.plot([k / m], [yi], "o", color=c, ms=5)
                ax.text(1.04, yi, f"{k}/{m}", va="center", fontsize=6.5, color=MUTED, transform=ax.get_yaxis_transform())
            else:
                v = np.array(v, dtype=float)
                v = v[np.isfinite(v)]
                if not len(v):
                    ax.text(0.02, yi, "no data", va="center", fontsize=6.5, color=MUTED, transform=ax.get_yaxis_transform())
                    continue
                if kind == "range":
                    ax.plot([v.min(), v.max()], [yi, yi], color=c, lw=1.5, alpha=0.5)
                    ax.plot([np.median(v)], [yi], "o", color=c, ms=5)
                else:
                    ax.plot([v.max() if kind == "max" else v.mean()], [yi], "o", color=c, ms=5)
        _style(ax, title)
    axes[0].set_yticks(y, names, fontsize=7.5, color=TEXT)
    axes[0].set_xlim(-0.05, 1.05)
    axes[1].axvline(0.70, color=MUTED, lw=0.8, ls="--")
    axes[2].axvline(GATE_B_LAYERING, color=MUTED, lw=0.8, ls="--")
    axes[2].set_xscale("symlog", linthresh=0.01)
    axes[2].set_xlim(0.0, 1.0)
    axes[3].axvline(GATE_B_STRETCH_AT_REST, color=MUTED, lw=0.8, ls="--")
    fig.suptitle("Flex candidates, screening (dashed: spec 1 IoU bar; Gate B layering 1% and stretch 1.3x bars; orange: base)",
                 fontsize=9, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _folded_rest(r: dict) -> float:
    """Worst edge stretch after the folds' settles and the final settle (runs from c07973f on; NaN before)."""
    v = [st.get("rest_stretch") for st in r.get("steps", [])] + [r.get("final_rest_stretch")]
    v = [float(x) for x in v if isinstance(x, (int, float)) and math.isfinite(float(x))]
    return max(v) if v else math.nan


def full_figure(data: dict[str, list[dict]], order: list[str], path: Path, row_h: float = 0.5, title: str | None = None) -> None:
    names = [n for n in order if n in data]
    fig, axes = plt.subplots(1, 4, figsize=(13, row_h * len(names) + 1.8), sharey=True)
    y = np.arange(len(names))[::-1]
    for yi, n in zip(y, names):
        rs = data[n]
        c = ORANGE if n == "base" else BLUE
        k = sum(r["metric"].get("success", False) for r in rs)
        lo, hi = wilson(k, len(rs))
        axes[0].plot([lo, hi], [yi, yi], color=c, lw=2, alpha=0.6)
        axes[0].plot([k / len(rs)], [yi], "o", color=c, ms=6)
        axes[0].text(1.02, yi, f"{k}/{len(rs)}", va="center", fontsize=7, color=MUTED, transform=axes[0].get_yaxis_transform())
        for i, off in enumerate((0.22, 0.0, -0.22)):
            v = np.array([_lay(r, i) for r in rs], dtype=float)
            v = v[np.isfinite(v)]
            if len(v):
                axes[1].plot(np.percentile(v, [25, 75]), [yi + off] * 2, color=c, lw=2, alpha=0.5)
                axes[1].plot([np.median(v)], [yi + off], "o", color=c, ms=3.5)
        rest = np.array([r.get("rest_stretch", math.nan) for r in rs], dtype=float)
        peak = np.array([r.get("peak_stretch", math.nan) for r in rs], dtype=float)
        folded = np.array([_folded_rest(r) for r in rs], dtype=float)
        for v, dy, mk, mfc in ((rest, 0.15, "s", c), (folded, 0.0, "^", c), (peak, -0.15, "o", "white")):
            if np.isfinite(v).any():
                x = float(np.nanmax(v))
                axes[2].plot([min(x, STRETCH_AXIS_MAX)], [yi + dy], mk if x <= STRETCH_AXIS_MAX else ">", color=c, ms=5, mfc=mfc)
                if x > STRETCH_AXIS_MAX:  # an exploded episode: mark it at the axis end with its value
                    axes[2].text(STRETCH_AXIS_MAX * 0.97, yi + dy, f"{x:.0e}", ha="right", va="center", fontsize=6, color=MUTED)
        rtf = np.array([r.get("rtf", math.nan) for r in rs if r.get("ok")], dtype=float)
        if np.isfinite(rtf).any():
            axes[3].plot([np.nanmean(rtf)], [yi], "o", color=c, ms=6)
    _style(axes[0], "Fold success,\n95% Wilson interval")
    _style(axes[1], "Inside another layer after folds\n1, 2, 3, top to bottom (median, IQR)")
    _style(axes[2], "Worst edge stretch (max): at rest after the start\nsettle (square), after the folds (triangle), peak (ring)")
    _style(axes[3], "Real-time factor\nper process (mean)")
    axes[0].set_xlim(-0.02, 1.02)
    axes[1].axvline(GATE_B_LAYERING, color=MUTED, lw=0.8, ls="--")
    axes[1].set_xscale("symlog", linthresh=0.01)
    axes[1].set_xlim(0.0, 1.0)
    axes[2].axvline(GATE_B_STRETCH_AT_REST, color=MUTED, lw=0.8, ls="--")
    axes[2].set_xlim(0.9, STRETCH_AXIS_MAX * 1.02)
    axes[0].set_yticks(y, names, fontsize=8, color=TEXT)
    n_eps = {len(v) for v in data.values()}
    fig.suptitle(title or (f"Flex candidates on {', '.join(str(n) for n in sorted(n_eps))} randomized Tier-1 starts each "
                           "(dashed: Gate B layering 1% and stretch 1.3x bars)"), fontsize=9, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _pct(v: float) -> str:
    return f"{100 * v:.1f}%"


def grid_table(grid: dict[str, list[dict]], order: list[str], source: dict[str, str]) -> str:
    """Markdown table of every candidate on the paired seeds, with fold differences against base seed by seed."""
    base = {r["seed"]: bool(r["metric"].get("success")) for r in grid.get("base", [])}
    head = ("| Candidate | Run | Folds (95% Wilson) | Untucked / tucked | vs `base`: + / − | IoU median | Inside another layer after folds "
            "1 / 2 / 3 (mean) | Rest stretch max: start / after folds | Peak stretch max | NaN / expl. / warn. / refused | RTF | Est. episodes/h |")
    lines = [head, "| " + " | ".join(["---"] * 12) + " |"]
    for n in [n for n in order if n in grid]:
        rs = grid[n]
        k = sum(bool(r["metric"].get("success")) for r in rs)
        lo, hi = wilson(k, len(rs))
        unt = [r for r in rs if not r.get("tuck")]
        tck = [r for r in rs if r.get("tuck")]
        ku, kt = (sum(bool(r["metric"].get("success")) for r in x) for x in (unt, tck))
        gain = sum(1 for r in rs if r["seed"] in base and bool(r["metric"].get("success")) and not base[r["seed"]])
        loss = sum(1 for r in rs if r["seed"] in base and not bool(r["metric"].get("success")) and base[r["seed"]])
        iou = [r["metric"]["iou"] for r in rs if "iou" in r.get("metric", {})]
        lay = []
        for i in range(3):
            v = np.array([_lay(r, i) for r in rs], dtype=float)
            v = v[np.isfinite(v)]
            lay.append(_pct(float(v.mean())) if len(v) else "—")
        rest = np.array([r.get("rest_stretch", math.nan) for r in rs], dtype=float)
        folded = np.array([_folded_rest(r) for r in rs], dtype=float)
        peak = np.array([r.get("peak_stretch", math.nan) for r in rs], dtype=float)
        nan = sum(1 for r in rs if r.get("finite") is False and not r.get("error"))
        expl = sum(1 for r in rs if r.get("exploded"))
        warn = sum(1 for r in rs if r.get("warnings"))
        err = sum(1 for r in rs if r.get("error"))
        rtf = np.array([r.get("rtf", math.nan) for r in rs if r.get("ok")], dtype=float)
        wall = np.array([r.get("task_wall_s", math.nan) for r in rs], dtype=float)

        def mx(v: np.ndarray) -> str:
            return f"{np.nanmax(v):.3f}" if np.isfinite(v).any() else "—"

        lines.append(
            f"| `{n}` | {source.get(n, '')} | {k}/{len(rs)} = {100 * k / len(rs):.0f}% ({100 * lo:.0f}–{100 * hi:.0f}%) | {ku}/{len(unt)}, {kt}/{len(tck)} | "
            f"{'—' if n == 'base' else f'+{gain} / −{loss}'} | {f'{np.median(iou):.3f}' if iou else '—'} | {' / '.join(lay)} | "
            f"{mx(rest)} / {mx(folded)} | {mx(peak)} | {nan} / {expl} / {warn} / {err} | "
            f"{f'{np.nanmean(rtf):.3f}' if np.isfinite(rtf).any() else '—'} | {PROCESSES * 3600.0 / np.nanmean(wall):,.0f} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    from training.cloth.sweep import CANDIDATES

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--screen", required=True, help="comma-separated screen run ids; a name screened again is labelled with its run")
    ap.add_argument("--full", required=True)
    ap.add_argument("--final", default=None)
    ap.add_argument("--grid", default=None, help="comma-separated grid run ids (every candidate on the full run's seeds)")
    ap.add_argument("--grid-table", default=None, help="write the grid's Markdown table to this path (with --grid)")
    args = ap.parse_args(argv)
    order = list(CANDIDATES)
    screen: dict[str, list[dict]] = {}
    sorder = list(order)
    for i, rid in enumerate(args.screen.split(",")):
        for k, v in load(rid).items():
            name = k if i == 0 else f"{k} ({rid[9:15]})"
            screen[name] = v
            if name not in sorder:
                sorder.append(name)
    screen_figure(screen, sorder, OUT / "screen.png")
    full = load(args.full)
    if args.grid:
        grid = {k: v for k, v in full.items()}
        source = {k: f"`{args.full[9:15]}`" for k in full}
        for rid in args.grid.split(","):
            g = load(rid)
            grid.update(g)
            source.update({k: f"`{rid[9:15]}`" for k in g})
        if args.grid_table:
            Path(args.grid_table).write_text(grid_table(grid, list(CANDIDATES), source))
            print(f"wrote {args.grid_table}")
        full_figure(grid, list(CANDIDATES), OUT / "grid.png", row_h=0.3,
                    title=f"Every flex candidate on the same {', '.join(str(n) for n in sorted({len(v) for v in grid.values()}))} "
                          "randomized Tier-1 starts (seeds 1000-1049, 23 tucked; dashed: Gate B layering 1% and stretch 1.3x bars; "
                          "orange: base)")
        print(f"wrote {OUT / 'grid.png'}")
    if args.final:
        for k, v in load(args.final).items():
            full[f"{k} (miss/slip)"] = v
            order.append(f"{k} (miss/slip)")
    full_figure(full, order, OUT / "full.png")
    print(f"wrote {OUT / 'screen.png'}, {OUT / 'full.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
