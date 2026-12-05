"""Figure and tables for Gate B parity on the flex training cloth (docs/studies/flex-parity.md; decision 040).

    python figures/flex_parity.py --run GATE_RUN_ID [--training TRAINING_RUN_ID] [--table PATH]

Reads each run's episodes.jsonl and summary.json (runs/<run_id>/ or ../bimanual-fold-raw/runs/<run_id>/, written by
training/eval/flex_parity.py) and writes docs/studies/flex-parity/parity.png:
- per run, the agreement table: native success against Simulo success (spec 1's metric on each side's final vertices);
- per episode, the largest and the mean vertex distance between the two final states, marked by whether the outcomes
  agree;
- per step boundary, the largest vertex distance between the two sides (every episode and the median): where the
  trajectories split.
The markdown tables of the study go to stdout (and to --table PATH).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

OUT = REPO_ROOT / "docs" / "studies" / "flex-parity"
PHASES = ("start_settle", "left_side", "right_side", "hem_up", "final_settle")
TEXT, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
AGREE, DISAGREE = "#257de0", "#f47230"  # categorical slots 1 and 2 (validated pair)


def run_dir(run_id: str) -> Path:
    for d in (REPO_ROOT / "runs" / run_id, REPO_ROOT.parent / "bimanual-fold-raw" / "runs" / run_id):
        if (d / "episodes.jsonl").exists():
            return d
    from tools.robot_sim import _main_checkout_root

    main = _main_checkout_root(REPO_ROOT)
    if main is not None:
        d = main.parent / "bimanual-fold-raw" / "runs" / run_id
        if (d / "episodes.jsonl").exists():
            return d
    raise SystemExit(f"run {run_id} not found under runs/ or ../bimanual-fold-raw/runs/")


def load(run_id: str) -> tuple[list[dict], dict]:
    d = run_dir(run_id)
    rows = [json.loads(x) for x in (d / "episodes.jsonl").read_text().splitlines() if x.strip()]
    return rows, json.loads((d / "summary.json").read_text())


def contingency(rows: list[dict]) -> np.ndarray:
    """[[both fail, Simulo only], [native only, both succeed]] (rows: native fail/success; columns: Simulo)."""
    m = np.zeros((2, 2), dtype=int)
    for r in rows:
        if r.get("simulo") is None:
            continue
        m[int(r["native"]["success"]), int(r["simulo"]["success"])] += 1
    return m


def _num(v, _pos=None) -> str:
    return f"{v:g}"


def _style(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.yaxis.label.set_color(TEXT)
    ax.xaxis.label.set_color(TEXT)


def draw_table(ax, rows: list[dict], title: str) -> None:
    m = contingency(rows)
    n = int(m.sum())
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 2)
    ax.invert_yaxis()
    for i in range(2):
        for j in range(2):
            agree = i == j
            ax.add_patch(plt.Rectangle((j + 0.03, i + 0.03), 0.94, 0.94, color=AGREE if agree else DISAGREE,
                                       alpha=0.16 if agree else 0.22, lw=0))
            ax.text(j + 0.5, i + 0.5, f"{m[i, j]}", ha="center", va="center", fontsize=15, color=TEXT)
    ax.set_xticks([0.5, 1.5], ["fails", "folds"])
    ax.set_yticks([0.5, 1.5], ["fails", "folds"])
    ax.set_xlabel("Simulo (flex-run, WASM)", fontsize=8)
    ax.set_ylabel("native (MuJoCo 3.7.0)", fontsize=8)
    ax.tick_params(length=0, colors=MUTED, labelsize=8)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"{title}\nagree {m[0, 0] + m[1, 1]} of {n}", fontsize=9, color=TEXT, loc="left")


def draw_final(ax, rows: list[dict], title: str) -> None:
    rs = [r for r in rows if r.get("simulo") is not None]
    x = np.arange(len(rs))
    mx = np.array([r["final_distance"]["max_mm"] for r in rs]) / 10.0
    mean = np.array([r["final_distance"]["mean_mm"] for r in rs]) / 10.0
    ag = np.array([bool(r["agree"]) for r in rs])
    for sel, c, lab in ((ag, AGREE, "outcomes agree"), (~ag, DISAGREE, "outcomes differ")):
        ax.vlines(x[sel], mean[sel], mx[sel], color=c, lw=1.2, alpha=0.6)
        ax.scatter(x[sel], mx[sel], s=22, color=c, edgecolor=SURFACE, linewidth=1.0, zorder=3, label=f"{lab} ({int(sel.sum())})")
        ax.scatter(x[sel], mean[sel], s=10, color=c, marker="_", zorder=3)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(_num))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlim(-1, len(rs))
    ax.set_xticks(x[::5], [str(rs[i]["seed"]) if rs[i]["seed"] < 100000 else f"#{i}" for i in x[::5]], rotation=0)
    ax.set_xlabel("episode (seed, or position in the frozen set)", fontsize=8)
    ax.set_ylabel("final-state distance, cm\n(dot: worst vertex; dash: mean)", fontsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.set_title(title, fontsize=9, color=TEXT, loc="left")
    _style(ax)


def draw_boundaries(ax, rows: list[dict], title: str) -> None:
    rs = [r for r in rows if r.get("simulo") is not None]
    xs = np.arange(len(PHASES))
    for r in rs:
        y = [r["boundary_distance"].get(p, {}).get("max_mm", np.nan) / 10.0 for p in PHASES]
        ax.plot(xs, y, color=AGREE if r["agree"] else DISAGREE, lw=0.6, alpha=0.35)
    med = [np.nanmedian([r["boundary_distance"].get(p, {}).get("max_mm", np.nan) for r in rs]) / 10.0 for p in PHASES]
    ax.plot(xs, med, color=TEXT, lw=2.0, marker="o", ms=4, label="median")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(_num))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks(xs, ["start\nsettle", "left\nside", "right\nside", "hem\nup", "final\nsettle"], fontsize=8)
    ax.set_ylabel("worst-vertex distance, cm", fontsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.set_title(title, fontsize=9, color=TEXT, loc="left")
    _style(ax)


def tables(runs: list[tuple[str, str, list[dict], dict]]) -> str:
    out = ["| Run | Seeds | Episodes | Native folds | Simulo folds | Difference (points) | Agree | Both fold | Native only / Simulo only, exact p | By chance; Cohen's kappa | Bar (45/50) |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for label, run_id, rows, summ in runs:
        s = summ["summary"]
        bar = ("PASS" if s["parity_pass"] else "FAIL") if s["decides"].startswith("B-parity") else "informational"
        pe, k = s.get("agree_by_chance"), s.get("cohen_kappa")
        chance = f"{pe * s['episodes_both_sides']:.1f}; " if pe is not None else "n/a; "
        chance += f"{k:.2f}" if k is not None else "undefined"
        out.append(f"| `{run_id}` | {label} | {s['episodes_both_sides']} | {s['native_successes']} | {s['simulo_successes']} | "
                   f"{s['success_difference_points']:+.0f} | {s['agree']} | {s.get('both_succeed', 'n/a')} | "
                   f"{s['native_only_successes']} / {s['simulo_only_successes']}, p = {s['discordant_exact_p']:.2g} | "
                   f"{chance} | {bar} |")
    out += ["", "| Run | Held counts equal: step 1 / 2 / 3 | Held vertex ids equal: step 1 / 2 / 3 | Worst-vertex distance, median (cm): "
            + " / ".join(p.replace("_", " ") for p in PHASES) + " |", "| --- | --- | --- | --- |"]
    for label, run_id, rows, summ in runs:
        s = summ["summary"]
        hc = " / ".join(str(v) for v in s["held_counts_equal_by_step"])
        hi = " / ".join(str(v) for v in s["held_ids_equal_by_step"])
        bd = " / ".join(f"{(s['boundary_distance_max_mm_median'][p] or float('nan')) / 10:.2f}" for p in PHASES)
        out.append(f"| `{run_id}` | {hc} | {hi} | {bd} |")
    out += ["", "| Run | Actions not replayed exactly | Grasp tool final state differs from flex-run's / missing | Native re-score differs from its record |",
            "| --- | --- | --- | --- |"]
    for label, run_id, rows, summ in runs:
        s = summ["summary"]
        out.append(f"| `{run_id}` | {s.get('actions_not_replayed_exactly', 'n/a')} | {s['grasp_tool_final_mismatches']} / "
                   f"{s['grasp_tool_missing']} | {s['native_rescore_mismatches']} |")
    return "\n".join(out) + "\n"


def pair_table(rows: list[dict], run_id: str, pair_id: str) -> str:
    """The native side against an earlier native run of the same seeds (the fold-rate study's run on emp256_m0.5_2k):
    the same scripted fold through scripted_fold.seeded_episode instead of flex_scene.py's bundle and episode."""
    d = run_dir(pair_id)
    other = {int(r["seed"]): r for r in (json.loads(x) for x in (d / "episodes.jsonl").read_text().splitlines() if x.strip())}
    same_success = same_iou = n = 0
    worst_iou = 0.0
    for r in rows:
        o = other.get(int(r["seed"]))
        if o is None:
            continue
        n += 1
        same_success += bool(o["metric"]["success"]) == bool(r["native"]["success"])
        dv = abs(float(o["metric"]["iou"]) - float(r["native"]["iou"]))
        worst_iou = max(worst_iou, dv)
        same_iou += dv == 0.0
    return ("| This run's native side | Paired run | Seeds in both | Same success | Same IoU, exactly | Largest IoU difference |\n"
            "| --- | --- | --- | --- | --- | --- |\n"
            f"| `{run_id}` | `{pair_id}` | {n} | {same_success} | {same_iou} | {worst_iou:.3g} |\n")



def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="the gate run (gateB_parity)")
    ap.add_argument("--training", default=None, help="the informational run on training seeds 1000-1049")
    ap.add_argument("--out", type=Path, default=OUT / "parity.png")
    ap.add_argument("--table", type=Path, default=None)
    ap.add_argument("--pair", default=None,
                    help="with --training: an earlier native run of the same training seeds to compare the native side with "
                         "(the fold-rate study's 20261204-195549-B-flex-fold-rate on emp256_m0.5_2k)")
    args = ap.parse_args(argv)
    runs = []
    if args.training:
        rows, summ = load(args.training)
        runs.append(("training 1000–1049", args.training, rows, summ))
    rows, summ = load(args.run)
    runs.append(("gateB_parity" if summ["config"]["stage"] == "gate" else "training", args.run, rows, summ))
    fig = plt.figure(figsize=(11, 3.3 * len(runs)), facecolor=SURFACE)
    gs = fig.add_gridspec(len(runs), 3, width_ratios=[1, 2.4, 1.6], wspace=0.45, hspace=0.6)
    for k, (label, run_id, rows, summ) in enumerate(runs):
        draw_table(fig.add_subplot(gs[k, 0]), rows, f"{label}\n{run_id}")
        draw_final(fig.add_subplot(gs[k, 1]), rows, "final state, native against Simulo")
        draw_boundaries(fig.add_subplot(gs[k, 2]), rows, "at each step boundary")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"wrote {args.out.relative_to(REPO_ROOT) if args.out.is_relative_to(REPO_ROOT) else args.out}")
    text = tables(runs)
    if args.pair:
        if not args.training:
            raise SystemExit("--pair compares the training run's native side: give --training too")
        text += "\n" + pair_table(runs[0][2], args.training, args.pair)
    print(text)
    if args.table:
        args.table.write_text(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
