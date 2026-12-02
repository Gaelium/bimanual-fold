"""Figures for docs/studies/flex-feasibility.md, from the flex sweep runs' episode logs (decision 028).

    python figures/flex_feasibility.py --screen RUN_ID[,RUN_ID...] --full RUN_ID [--final RUN_ID]

Reads runs/<run_id>/episodes.jsonl, or ../bimanual-fold-raw/runs/<run_id>/episodes.jsonl
next to the main checkout, and writes:
- docs/studies/flex-feasibility/screen.png: every screened candidate (success, IoU, layering, stretch, speed);
- docs/studies/flex-feasibility/full.png: the >= 50-seed candidates (success with 95% Wilson intervals,
  layering after each fold, worst edge stretch, real-time factor per process).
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

from training.cloth.sweep import GATE_B_LAYERING, GATE_B_STRETCH_AT_REST, wilson  # noqa: E402

OUT = REPO_ROOT / "docs" / "studies" / "flex-feasibility"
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


def full_figure(data: dict[str, list[dict]], order: list[str], path: Path) -> None:
    names = [n for n in order if n in data]
    fig, axes = plt.subplots(1, 4, figsize=(13, 0.5 * len(names) + 1.8), sharey=True)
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
        axes[2].plot([np.nanmax(rest)], [yi + 0.15], "s", color=c, ms=5)
        axes[2].plot([np.nanmax(peak)], [yi - 0.15], "o", color=c, ms=5, mfc="white")
        rtf = np.array([r.get("rtf", math.nan) for r in rs], dtype=float)
        axes[3].plot([np.nanmean(rtf)], [yi], "o", color=c, ms=6)
    _style(axes[0], "Fold success,\n95% Wilson interval")
    _style(axes[1], "Inside another layer after folds\n1, 2, 3, top to bottom (median, IQR)")
    _style(axes[2], "Worst edge stretch: at rest\n(square), peak (ring)")
    _style(axes[3], "Real-time factor\nper process (mean)")
    axes[0].set_xlim(-0.02, 1.02)
    axes[1].axvline(GATE_B_LAYERING, color=MUTED, lw=0.8, ls="--")
    axes[1].set_xscale("symlog", linthresh=0.01)
    axes[1].set_xlim(0.0, 1.0)
    axes[2].axvline(GATE_B_STRETCH_AT_REST, color=MUTED, lw=0.8, ls="--")
    axes[0].set_yticks(y, names, fontsize=8, color=TEXT)
    n_eps = {len(v) for v in data.values()}
    fig.suptitle(f"Flex candidates on {', '.join(str(n) for n in sorted(n_eps))} randomized Tier-1 starts each "
                 "(dashed: Gate B layering 1% and stretch 1.3x bars)", fontsize=9, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    from training.cloth.sweep import CANDIDATES

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--screen", required=True, help="comma-separated screen run ids; a name screened again is labelled with its run")
    ap.add_argument("--full", required=True)
    ap.add_argument("--final", default=None)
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
    if args.final:
        for k, v in load(args.final).items():
            full[f"{k} (miss/slip)"] = v
            order.append(f"{k} (miss/slip)")
    full_figure(full, order, OUT / "full.png")
    print(f"wrote {OUT / 'screen.png'}, {OUT / 'full.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
