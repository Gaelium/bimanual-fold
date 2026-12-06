"""Figure of decision 037's iteration-cap check (docs/studies/friction-iterations.md; Connor, 5 Dec 2026).

    python figures/friction_iterations.py --run RUN_ID [--ref 20261204-194012-B-flex-fold-rate:emp256_m0.5_2k_mu_mem256]

Reads raw logs only (runs/<run_id>/ in the checkout, else ../bimanual-fold-raw/runs/<run_id>/): the check's
episodes.jsonl (the training cloth at its cap of 100, re-run with per-step solver iteration counts, and the same cloth
at a cap of 200) and the recorded reference run's episodes. Nothing is simulated.

Writes docs/studies/friction-iterations/iterations.png, three panels:
- solver iterations per physics step, the mean, by part of the episode (start settle, each fold, final settle), at
  each cap;
- the share of physics steps that used the whole cap, by the same parts;
- the fraction of vertices inside another layer after the hem fold, per episode: the recorded reference (cap 100)
  against cap 200, with y = x and Connor's 5 Dec bar for the hem fold's mean (2%).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from training.cloth import fold_rate as fr  # noqa: E402
from training.cloth import sweep  # noqa: E402

OUT = REPO_ROOT / "docs" / "studies" / "friction-iterations" / "iterations.png"
IT200 = "emp256_m0.5_2k_mu_mem256_it200"
TEXT, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
CAP100, CAP200 = "#257de0", "#f47230"  # categorical slots 1-2 (as figures/flex_fold_rate.py; validated, light mode)
GROUP_LABEL = {"start_settle": "start\nsettle", "left_side": "left side\nfold", "right_side": "right side\nfold",
               "hem_up": "hem\nfold", "final_settle": "final\nsettle"}


def _style(ax) -> None:
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=7)


def figure(new: list[dict], repro: list[dict], ref: list[dict], path: Path = OUT) -> Path:
    it = {"cap 100": fr.iteration_summary(repro), "cap 200": fr.iteration_summary(new)}
    groups = list(fr.GROUPS)
    x = np.arange(len(groups))
    w = 0.36
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(13, 4.3), gridspec_kw={"width_ratios": [1.15, 1.15, 1]})
    for k, (name, color) in enumerate((("cap 100", CAP100), ("cap 200", CAP200))):
        g = it[name]["groups"]
        mean = [g[x_]["mean"] for x_ in groups]
        share = [100 * g[x_]["at_cap_share"] for x_ in groups]
        off = (k - 0.5) * (w + 0.02)
        a1.bar(x + off, mean, w, color=color, label=f"{name} (all steps: mean {it[name]['all']['mean']:.1f})")
        a2.bar(x + off, share, w, color=color, label=f"{name} (all steps: {100 * it[name]['all']['at_cap_share']:.1f}%)")
        for xx, v in zip(x + off, mean):
            a1.text(xx, v + 2, f"{v:.0f}", ha="center", fontsize=6.5, color=MUTED)
        for xx, v in zip(x + off, share):
            a2.text(xx, v + 1, f"{v:.0f}", ha="center", fontsize=6.5, color=MUTED)
    for ax, title, ylabel in ((a1, "Solver iterations per physics step, mean", "CG iterations per step"),
                              (a2, "Steps that used the whole cap", "% of physics steps at the cap")):
        ax.set_xticks(x)
        ax.set_xticklabels([GROUP_LABEL[g] for g in groups], fontsize=7, color=TEXT)
        ax.set_ylabel(ylabel, fontsize=7.5, color=TEXT)
        ax.set_title(title, fontsize=8.5, color=TEXT, loc="left")
        ax.legend(fontsize=7, frameon=False, loc="upper left")
        _style(ax)
    a1.set_ylim(0, 1.18 * max(max(g["mean"] for g in it[n]["groups"].values()) for n in it))
    a2.set_ylim(0, 1.18 * max(max(100 * g["at_cap_share"] for g in it[n]["groups"].values()) for n in it) + 1)

    lay = fr.layering_paired(new, ref, "hem_up")
    a, b = fr.layering_after(new, "hem_up"), fr.layering_after(ref, "hem_up")
    seeds = sorted(set(a) & set(b))
    xs = 100 * np.array([b[s] for s in seeds])
    ys = 100 * np.array([a[s] for s in seeds])
    top = max(xs.max(), ys.max(), 2.2) * 1.08
    a3.plot([0, top], [0, top], color=MUTED, lw=1.0)
    a3.axhline(100 * fr.RULED_HEM_MEAN, color=GRID, lw=1.0)
    a3.axvline(100 * fr.RULED_HEM_MEAN, color=GRID, lw=1.0)
    a3.scatter(xs, ys, s=22, color=CAP200, edgecolors=SURFACE, linewidths=1.0, zorder=3)
    a3.text(top * 0.97, top * 0.82, "y = x", ha="right", va="top", fontsize=7, color=MUTED)  # just below the line
    a3.text(top * 0.99, 100 * fr.RULED_HEM_MEAN - 0.06, "2%: Connor's bar, on the mean", ha="right", va="top",
            fontsize=6.5, color=MUTED)
    a3.set_xlim(0, top)
    a3.set_ylim(0, top)
    a3.set_aspect("equal")
    a3.set_xlabel("cap 100, recorded run (% of vertices)", fontsize=7.5, color=TEXT)
    a3.set_ylabel("cap 200 (% of vertices)", fontsize=7.5, color=TEXT)
    a3.set_title(f"Inside another layer after the hem fold, per episode\nmean {100 * lay['ref_mean']:.2f}% → "
                 f"{100 * lay['new_mean']:.2f}%: {lay['lower']} lower, {lay['higher']} higher, {lay['equal']} equal\n"
                 f"Wilcoxon signed-rank, two-sided p = {lay['p_wilcoxon']:.2g}", fontsize=8, color=TEXT, loc="left")
    a3.grid(color=GRID, lw=0.6)
    a3.set_axisbelow(True)
    for s in ("top", "right"):
        a3.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        a3.spines[s].set_color(GRID)
    a3.tick_params(colors=MUTED, labelsize=7)
    fig.suptitle("Friction cloth emp256_m0.5_2k_mu_mem256: the solver's iteration cap at 100 and at 200 "
                 "(seeds 1000-1049, nominal material)", fontsize=9, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="the check's run id")
    ap.add_argument("--ref", default=fr.CAP_CHECK_REF, help="run id:config of the recorded reference")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)
    ref_run, ref_cfg = args.ref.split(":")
    new = fr._episodes(args.run, IT200)
    repro = fr._episodes(args.run, sweep.TRAINING_CLOTH)
    ref = fr._episodes(ref_run, ref_cfg)
    print(figure(new, repro, ref, Path(args.out)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
