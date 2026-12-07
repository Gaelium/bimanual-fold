"""Figures and tables of the expert v1 study (docs/studies/expert-v1.md; decision 042).

    python figures/expert_v1.py --runs "band=RUN_ID;mirror=RUN_ID;..." \
        [--baseline "scripted fold=20261204-194012-B-flex-fold-rate:emp256_m0.5_2k_mu_mem256"] \
        [--footprints RUN_ID:SEED,RUN_ID:SEED,...] [--compare RUN_A:RUN_B,...] [--tables-only] [--table PATH]

Reads raw logs only (runs/<run_id>/ in the checkout, else ../bimanual-fold-raw/runs/<run_id>/): the expert runs'
episodes.jsonl and traj/<seed>.npz (`python -m training.expert.run sim`), and the baseline's recorded scripted-fold
episodes. Garments are re-generated from their seeds (deterministic) for triangles, rest shape and start pose.

Writes to docs/studies/expert-v1/:
- success.png: successes per run with the 95% Wilson interval, the baseline's beside them, and the share of starts the
  expert folded before any correction;
- footprints.png: final footprints in the shirt's starting frame against the target rectangle for the chosen
  episodes (cloth inside the target, cloth outside it, target left uncovered), with the expert's steps;
- the study's tables on stdout (and --table PATH): successes, layering, layering against the baseline, and the
  diagnostics (fold steps by attempt, corrections and final-settle drops, successes by tuck and by the drawn grasp
  rates, paired comparisons between runs given by --compare). --tables-only writes no figure.
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from training.cloth import fold_rate as fr  # noqa: E402
from training.cloth import scripted_fold as sf  # noqa: E402
from training.cloth import sweep  # noqa: E402
from training.expert import run as xr  # noqa: E402
from training.garment import flat_shirt as fs  # noqa: E402

OUT = REPO_ROOT / "docs" / "studies" / "expert-v1"
TEXT, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
INSIDE, OUTSIDE, MISSED = "#bdbdbd", "#f47230", "#257de0"  # as figures/flex_fold_rate.py
SERIES, BASE, BAR = "#257de0", "#9c9c9c", "#b3261e"


def run_dir(run_id: str) -> Path:
    local = REPO_ROOT / "runs" / run_id
    return local if local.exists() else fr.raw_runs() / run_id


def load(run_id: str, config: str | None = None) -> list[dict]:
    out = []
    with (run_dir(run_id) / "episodes.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            if config is None or r.get("config", config) == config:
                out.append(r)
    return sorted(out, key=lambda r: int(r["seed"]))


def load_summary(run_id: str) -> dict:
    return json.loads((run_dir(run_id) / "summary.json").read_text())


def _pairs(text: str | None) -> list[tuple[str, str]]:
    if not text:
        return []
    return [tuple(item.split("=", 1)) for item in text.split(";") if item]  # type: ignore[misc]


def success_figure(runs: list[tuple[str, list[dict]]], baseline: tuple[str, list[dict]] | None, path: Path) -> None:
    rows = ([(baseline[0], baseline[1], True)] if baseline else []) + [(lab, rs, False) for lab, rs in runs]
    fig, ax = plt.subplots(figsize=(7.2, 1.4 + 0.42 * len(rows)))
    for i, (lab, rs, is_base) in enumerate(rows):
        y = len(rows) - 1 - i
        n = len(rs)
        k = sum(1 for r in rs if r.get("metric", {}).get("success"))
        lo, hi = sweep.wilson(k, n)
        ax.barh(y, k / n, height=0.5, color=BASE if is_base else SERIES, edgecolor=SURFACE, linewidth=1.0)
        ax.plot([lo, hi], [y, y], color=TEXT, lw=1.0)
        for v in (lo, hi):
            ax.plot([v, v], [y - 0.12, y + 0.12], color=TEXT, lw=1.0)
        pre = [r["metric_after_folds"]["success"] for r in rs if r.get("metric_after_folds")]
        if pre:
            ax.plot([np.mean(pre)], [y], marker="|", markersize=12, color=MUTED, mew=1.5)
        ax.text(1.01, y, f"{k}/{n}  ({lo:.2f}–{hi:.2f})", va="center", fontsize=7, color=MUTED, transform=ax.get_yaxis_transform())
    ax.axvline(0.90, color=BAR, lw=1.0, ls="--")
    ax.text(0.89, len(rows) - 0.45, "spec 8's bar: 90%,\nin full-arm sim, later", fontsize=6.5, color=BAR, ha="right", va="bottom")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([textwrap.fill(lab, 34) for lab, *_ in reversed(rows)], fontsize=7, color=TEXT)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("share of starts folded under spec 1's metric (bar), 95% Wilson interval (whiskers);\n"
                  "grey tick: share folded before any correction", fontsize=7, color=TEXT)
    ax.set_ylim(-0.6, len(rows) - 0.4 + 0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=7)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.subplots_adjust(right=0.80)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def footprint_figure(items: list[tuple[str, int]], path: Path) -> None:
    cfg, _ = sweep.candidate(xr.CLOTH)
    fig, axes = plt.subplots(1, len(items), figsize=(max(2.3 * len(items), 6.0), 3.8), squeeze=False)
    for ax, (run_id, seed) in zip(axes[0], items):
        rec = next(r for r in load(run_id) if int(r["seed"]) == seed)
        z = np.load(run_dir(run_id) / "traj" / f"{seed}.npz", allow_pickle=False)
        final = z["positions"][-1].astype(float)
        mesh = sf.seeded_garment(seed, mesh_config=sweep.candidate_mesh(xr.CLOTH))
        fold, ext = fr.footprint_shirt(mesh, final, cfg)
        rect = fs.target_rect(mesh.params)
        xs = np.linspace(ext[0], ext[1], fold.shape[1], endpoint=False) + (ext[1] - ext[0]) / fold.shape[1] / 2
        ys = np.linspace(ext[2], ext[3], fold.shape[0], endpoint=False) + (ext[3] - ext[2]) / fold.shape[0] / 2
        target = (ys[:, None] >= rect.ymin) & (ys[:, None] <= rect.ymax) & (xs[None, :] >= rect.xmin) & (xs[None, :] <= rect.xmax)
        img = np.ones(fold.shape + (3,))
        for mask, col in ((fold & target, INSIDE), (fold & ~target, OUTSIDE), (~fold & target, MISSED)):
            img[mask] = matplotlib.colors.to_rgb(col)
        ax.imshow(img, origin="lower", extent=ext, interpolation="nearest")
        ax.plot(*np.vstack([rect.polygon(), rect.polygon()[:1]]).T, color=TEXT, lw=0.8)
        w, l = mesh.params.body_width, mesh.params.body_length
        ax.set_xlim(-0.6 * w, 0.6 * w)
        ax.set_ylim(-0.15 * l, 0.72 * l)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(GRID)
        m = rec["metric"]
        tuck = xr._tuck_target(rec) or "untucked"
        labels = [s["step"].replace("_side", "").replace("hem_up", "hem").replace("correct_", "c:") for s in rec.get("steps", [])]
        steps = textwrap.fill(f"{rec.get('steps_taken')} steps: " + ", ".join(labels), 34)
        ax.set_title(f"seed {seed} ({tuck}): IoU {m['iou']:.2f}, {'folded' if m['success'] else 'not folded'}\n{steps}",
                     fontsize=6.5, color=TEXT if m["success"] else BAR, pad=3)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (INSIDE, OUTSIDE, MISSED)]
    fig.legend(handles + [plt.Line2D([0], [0], color=TEXT, lw=0.8)],
               ["cloth inside the target", "cloth outside it", "target left uncovered", "target rectangle"],
               loc="lower center", ncol=2 if len(items) < 4 else 4, fontsize=6.5, frameon=False)
    fig.tight_layout(rect=(0, 0.12 if len(items) < 4 else 0.07, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def comparable(run_id: str) -> bool:
    """The baseline (decision 028's scripted fold) ran with grasp noise off on nominal material: pair only such runs."""
    cfg = load_summary(run_id)["config"]
    return cfg.get("grasp_noise") == "off" and cfg.get("material") == "nominal"


def tables(runs: list[tuple[str, str, list[dict]]], baseline: tuple[str, list[dict]] | None) -> str:
    lines = ["| Run | Label | Folds (Wilson 95%) | Paired with the baseline: gained / lost, exact p | Untucked / tucked | "
             "Folded before corrections | Steps, mean (max) | Done because | Misses / slips | Episodes per hour |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    base = fr.successes(baseline[1]) if baseline else None
    for run_id, lab, rs in runs:
        s = xr.summarize(rs)
        summ = load_summary(run_id)["summary"]
        lo, hi = s["success_wilson95"]
        pair = "—"
        if base is not None and set(fr.successes(rs)) == set(base) and comparable(run_id):
            p = fr.paired(fr.successes(rs), base)
            pair = f"+{p['gained']} / −{p['lost']}, p = {p['p_exact']:.2g}"
        pre = s["success_after_folds_before_corrections"]
        done = ", ".join(f"{k} {v}" for k, v in sorted(s["done_reasons"].items(), key=lambda kv: -kv[1]))
        eph = summ.get("episodes_per_hour_measured")
        lines.append(f"| `{run_id}` | {lab} | {s['success']}/{s['episodes']} ({lo:.2f}–{hi:.2f}) | {pair} | "
                     f"{s['success_untucked'][0]}/{s['success_untucked'][1]} / {s['success_tucked'][0]}/{s['success_tucked'][1]} | "
                     f"{pre[0]}/{pre[1]} | {s['steps_mean']:.2f} ({s['steps_max']}) | {done} | {s['grasp_misses']} / {s['grasp_slips']} | "
                     + (f"{eph:.0f} on {summ.get('processes')} |" if eph else "— |"))
    lines += ["", "| Run | Inside another layer after: sleeves / left / right / hem / end, mean (episodes ≥ 1%; ≥ 2% for hem and end) | "
                  "Within Connor's 5 Dec ruling | Failing conditions | IoU median (min) | Warnings / NaN / explosions | Worst rest stretch |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for run_id, lab, rs in runs:
        s = xr.summarize(rs)
        lay = s["layering"]
        parts = []
        for k in ("sleeves", "left_side", "right_side", "hem_up", "final"):
            if k in lay:
                key = "episodes_at_or_over_2pct" if k in ("hem_up", "final") else "episodes_at_or_over_1pct"
                parts.append(f"{100 * lay[k]['mean']:.2f}% ({lay[k][key]})")
            else:
                parts.append("—")
        within = all(v["within_ruling"] for v in lay.values()) if lay else None
        cond = s["conditions"]["combinations"]
        warn = sum(s["mujoco_warnings"].values())
        lines.append(f"| `{run_id}` | {' / '.join(parts)} | {'yes' if within else 'no'} | "
                     f"{', '.join(f'{k}: {v}' for k, v in cond.items() if k != 'success') or 'none'} | "
                     f"{s['iou_median']:.3f} ({s['iou_min']:.3f}) | {warn} / {s['nan']} / {s['explosions']} | {s['rest_stretch_worst_max']:.3f} |")
    return "\n".join(lines)


def layering_vs_baseline(runs: list[tuple[str, str, list[dict]]], baseline: tuple[str, list[dict]] | None) -> str:
    """Per-seed layering after each fold against the baseline's on the same seeds: mean of each, the seeds lower /
    higher / equal, and the paired Wilcoxon signed-rank two-sided p (scipy, zero differences dropped)."""
    from scipy.stats import wilcoxon

    if baseline is None:
        return ""
    base = {int(r["seed"]): r for r in baseline[1]}
    lines = ["| Run | Fold | Expert mean | Baseline mean | Seeds lower / higher / equal | Wilcoxon p |",
             "| --- | --- | --- | --- | --- | --- |"]
    for run_id, lab, rs in runs:
        if {int(r["seed"]) for r in rs} != set(base) or not comparable(run_id):
            continue
        for k, name in enumerate(("left_side", "right_side", "hem_up")):
            pairs = []
            for r in rs:
                e = r.get("layering_after_fold", {}).get(name)
                b = base[int(r["seed"])]["steps"]
                if e is None or len(b) <= k or "layering" not in b[k]:
                    continue
                pairs.append((e["fraction"], b[k]["layering"]["fraction"]))
            if not pairs:
                continue
            a = np.array(pairs)
            d = a[:, 0] - a[:, 1]
            p = float(wilcoxon(a[:, 0], a[:, 1]).pvalue) if np.any(d != 0) else 1.0
            lines.append(f"| `{run_id}` | {name} | {100 * a[:, 0].mean():.2f}% | {100 * a[:, 1].mean():.2f}% | "
                         f"{int((d < 0).sum())} / {int((d > 0).sum())} / {int((d == 0).sum())} | {p:.2g} |")
    return "\n".join(lines)


FOLD_STEP_NAMES = ("sleeves", "left_side", "right_side", "hem_up")
SETTLE_DROP = 0.02  # IoU lost between the last step's state and the final state (the final settle) worth listing
RATE_BINS = (0.2, 0.35)  # p_miss + p_slip bins for the noise-on runs: under 0.2, 0.2 to under 0.35, 0.35 and over


def _planner_config(run_id: str):
    """The run's own PlannerConfig, from its summary.json (fields it does not give keep their defaults)."""
    import dataclasses

    from training.expert.planner import PlannerConfig

    keys = {f.name for f in dataclasses.fields(PlannerConfig)}
    return PlannerConfig(**{k: v for k, v in (load_summary(run_id)["config"].get("planner") or {}).items() if k in keys})


def _residual_after(run_id: str, pcfg=None) -> "callable":
    """residual(seed, step, fold) -> the fold's residual in the state after the step (traj/<seed>.npz, index step + 1),
    by the run's own planner (pcfg, default `_planner_config(run_id)`; its sequence and the run's material), or None
    when the trajectory has no state for that step (an episode that stopped early). One seed's trajectory and planner
    are kept between calls (fold_step_outcomes asks seed by seed), so memory stays one episode's."""
    from training.expert.planner import Planner, sequence_folds

    pcfg = pcfg if pcfg is not None else _planner_config(run_id)
    material = load_summary(run_id)["config"].get("material") or "nominal"
    held: dict = {}  # the last seed's labels, positions and planner

    def residual(seed: int, step: int, fold: str) -> float | None:
        if held.get("seed") != seed:
            with np.load(run_dir(run_id) / "traj" / f"{seed}.npz", allow_pickle=False) as z:
                held.clear()
                held.update(seed=seed, labels=[str(x) for x in z["labels"]], positions=z["positions"], planner=None)
        labels = held["labels"]
        if step + 1 >= len(labels) or labels[step + 1] != fold:
            return None
        if held["planner"] is None:
            mesh = sf.seeded_garment(seed, mesh_config=sweep.candidate_mesh(xr.CLOTH))
            held["planner"] = Planner(mesh, xr.episode_scene(seed, material)[0], pcfg)
        pl = held["planner"]
        names = {pl.fold_name(n): n for n in sequence_folds(pcfg.sequence)}[fold]
        return float(pl.residual(pl.f.to_shirt(held["positions"][step + 1].astype(float)), names))

    return residual


def fold_step_outcomes(rs: list[dict], redo_fraction: float = 0.02, residual_after=None) -> dict:
    """Did each fold step finish its fold? A step that tries fold f at step s (attempt k, 1 = first, 2 and 3 = redos)
    finished it when f's residual in the state after the step is at most redo_fraction (PlannerConfig's; the share of
    vertices more than tol_m past f's lines). The planner's log gives that residual at step s + 1 for every step of the
    fold in hand. It does not for most re-checks of an earlier fold: the planner looks at an earlier fold again at the
    next step only to redo it, so the log has the outcome of a re-check only when the re-check failed (PR #30's
    post-approval review: leaving the others out biased the redo rates down). With residual_after (`_residual_after`),
    those outcomes are read from the trajectory's state after the step ("resolved"); without it, or where the
    trajectory has no state, they are "unknown" and left out. Also: failures whose log closes a fold with its residual
    still over redo_fraction (left unfinished)."""
    by = {k: [0, 0] for k in (1, 2, 3)}
    resolved = [0, 0]
    unknown = 0
    fails = fails_unfinished = 0
    for r in rs:
        log = r.get("planner_log", [])
        unfinished = False
        for i, e in enumerate(log):
            if "finished_after" in e and e["residual"] > redo_fraction:
                unfinished = True
            if "attempt" not in e:
                continue
            nxt = [x for x in log[i + 1:] if x.get("step") == e["step"] + 1 and x.get("fold") == e["fold"] and "residual" in x]
            res = nxt[0]["residual"] if nxt else None
            if res is None and residual_after is not None:
                res = residual_after(int(r["seed"]), int(e["step"]), e["fold"])
                if res is not None:
                    resolved[0] += 1
                    resolved[1] += int(res <= redo_fraction)
            if res is None:
                unknown += 1
                continue
            k = min(int(e["attempt"]), 3)
            by[k][0] += 1
            by[k][1] += int(res <= redo_fraction)
        if not r.get("metric", {}).get("success"):
            fails += 1
            fails_unfinished += int(unfinished)
    return {"by_attempt": by, "resolved": resolved, "unknown": unknown, "failures": fails,
            "failures_fold_unfinished": fails_unfinished}


def correction_outcomes(rs: list[dict]) -> dict:
    """Corrections' effect, from each step's recorded IoU (iou_after) and spec 1's metric after the folds and at the end:
    the first correction's IoU change, how many starts it lowered, the starts rescued (not folded after the folds,
    folded at the end) and taken below the bar (the reverse), and the final-settle drops over SETTLE_DROP (the last
    step's IoU against the final state's)."""
    first, rescued, taken, drops = [], [], [], []
    corrected = 0
    for r in rs:
        prev, seen = None, False
        for st in r.get("steps", []):
            iou = st.get("iou_after")
            if st["step"].startswith("correct_") and prev is not None and iou is not None and not seen:
                first.append(iou - prev)
                seen = True
            prev = iou
        corrected += int(seen)
        pre, m = r.get("metric_after_folds") or {}, r.get("metric", {})
        if pre and not pre.get("success") and m.get("success"):
            rescued.append(int(r["seed"]))
        if pre and pre.get("success") and not m.get("success"):
            taken.append(int(r["seed"]))
        steps = r.get("steps", [])
        if steps and steps[-1].get("iou_after") is not None and "iou" in m:
            last = float(steps[-1]["iou_after"])
            if last - float(m["iou"]) > SETTLE_DROP:
                drops.append((int(r["seed"]), last, float(m["iou"]), steps[-1]["step"].startswith("correct_"),
                              bool(m.get("success"))))
    f = np.array(first) if first else np.zeros(0)
    return {"corrected": corrected, "first_mean": float(f.mean()) if f.size else None,
            "first_sd": float(f.std(ddof=1)) if f.size > 1 else None, "first_lowered": int((f < 0).sum()),
            "first_raised": int((f > 0).sum()), "rescued": rescued, "taken_below": taken, "settle_drops": drops}


def _seeds(seeds: list[int], most: int = 8) -> str:
    """A count, with the seeds when there are few."""
    return f"{len(seeds)} ({', '.join(map(str, seeds))})" if 0 < len(seeds) <= most else str(len(seeds))


def diagnostics(runs: list[tuple[str, str, list[dict]]], compare: list[tuple[str, str]]) -> str:
    """The study's tables of why episodes fail: fold steps by attempt, corrections and final-settle drops, successes by
    tuck, grasp outcomes and successes by the drawn grasp rates, and paired comparisons between runs on the same seeds."""
    lines = ["| Run | First step for a fold: finished / steps | Second (a redo) | Third (a redo) | Of these, read from the "
             "trajectory (no outcome in the log): finished / steps | Unknown (no state) | Failures leaving a fold unfinished |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for run_id, _, rs in runs:
        pcfg = _planner_config(run_id)
        o = fold_step_outcomes(rs, redo_fraction=pcfg.redo_fraction, residual_after=_residual_after(run_id, pcfg))
        cells = [f"{f}/{n} ({100 * f / n:.0f}%)" if n else "—" for n, f in (o["by_attempt"][k] for k in (1, 2, 3))]
        rn, rf = o["resolved"]
        lines.append(f"| `{run_id}` | {' | '.join(cells)} | {f'{rf}/{rn}' if rn else '—'} | {o['unknown']} | "
                     f"{o['failures_fold_unfinished']} of {o['failures']} |")
    lines += ["", "| Run | Starts corrected | First correction's IoU change, mean (sd); raised / lowered | Rescued | "
                  "Taken below the bar | Final-settle drops over 0.02 IoU: seed (last step → final; after a correction; "
                  "still folded) |", "| --- | --- | --- | --- | --- | --- |"]
    for run_id, _, rs in runs:
        c = correction_outcomes(rs)
        fm = (f"{c['first_mean']:+.3f} ({c['first_sd']:.3f}); {c['first_raised']} / {c['first_lowered']}"
              if c["first_mean"] is not None and c["first_sd"] is not None else "—")
        drops = ", ".join(f"{s} ({a:.3f} → {b:.3f}; {'yes' if corr else 'no'}; {'yes' if ok else 'no'})"
                          for s, a, b, corr, ok in c["settle_drops"]) or "none"
        lines.append(f"| `{run_id}` | {c['corrected']} | {fm} | {_seeds(c['rescued'])} | {_seeds(c['taken_below'])} | {drops} |")
    tucks = sorted({k for _, _, rs in runs for k in xr.summarize(rs)["success_by_tuck"]}, key=lambda k: (k != "untucked", k))
    lines += ["", "| Run | " + " | ".join(tucks) + " |", "| --- |" + " --- |" * len(tucks)]
    for run_id, _, rs in runs:
        bt = xr.summarize(rs)["success_by_tuck"]
        lines.append(f"| `{run_id}` | " + " | ".join(f"{bt[k][0]}/{bt[k][1]}" if k in bt else "—" for k in tucks) + " |")
    lo, hi = RATE_BINS
    lines += ["", f"| Run | Misses / slips / grasps | Folded with p_miss + p_slip under {lo} | {lo} to under {hi} | {hi} and over |",
              "| --- | --- | --- | --- | --- |"]
    for run_id, _, rs in runs:
        grasps = sum(len(s.get("acting", [])) for r in rs for s in r.get("steps", []))
        miss = sum(len(s.get("missed", [])) for r in rs for s in r.get("steps", []))
        slip = sum(len(s.get("slipped", [])) for r in rs for s in r.get("steps", []))
        bins = [[0, 0], [0, 0], [0, 0]]
        noisy = [r for r in rs if r.get("noise")] if load_summary(run_id)["config"].get("grasp_noise") == "on" else []
        for r in noisy:
            t = float(r["noise"]["p_miss"]) + float(r["noise"]["p_slip"])
            b = bins[0 if t < lo else (1 if t < hi else 2)]
            b[0] += int(bool(r.get("metric", {}).get("success")))
            b[1] += 1
        cells = [f"{k}/{n}" for k, n in bins] if noisy else ["—"] * 3
        lines.append(f"| `{run_id}` | {miss} / {slip} / {grasps} | {' | '.join(cells)} |")
    if compare:
        by_id = {rid: rs for rid, _, rs in runs}
        lines += ["", "| Run | Against | Seeds | Gained / lost, exact p |", "| --- | --- | --- | --- |"]
        for a, b in compare:
            p = fr.paired(fr.successes(by_id[a] if a in by_id else load(a)), fr.successes(by_id[b] if b in by_id else load(b)))
            lines.append(f"| `{a}` | `{b}` | {p['seeds']} | +{p['gained']} / −{p['lost']}, p = {p['p_exact']:.2g} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", required=True, help="label=RUN_ID;... (expert runs, in the order to show)")
    ap.add_argument("--baseline", default="decision 028's scripted fold=20261204-194012-B-flex-fold-rate:emp256_m0.5_2k_mu_mem256")
    ap.add_argument("--footprints", default="", help="RUN_ID:SEED,...")
    ap.add_argument("--compare", default="", help="RUN_A:RUN_B,... paired comparisons on the same seeds (A against B)")
    ap.add_argument("--tables-only", action="store_true", help="print the tables; write no figure")
    ap.add_argument("--table", default=None)
    args = ap.parse_args(argv)
    runs = [(rid, lab, load(rid)) for lab, rid in _pairs(args.runs)]
    baseline = None
    if args.baseline:
        lab, ref = args.baseline.split("=", 1)
        rid, cfgname = ref.split(":")
        baseline = (f"{lab} (seeds 1000–1049)", load(rid, cfgname))
    if not args.tables_only:
        success_figure([(lab, rs) for _, lab, rs in runs], baseline, OUT / "success.png")
    if args.footprints and not args.tables_only:
        items = [(a, int(b)) for a, b in (x.split(":") for x in args.footprints.split(","))]
        footprint_figure(items, OUT / "footprints.png")
    compare = [tuple(x.split(":", 1)) for x in args.compare.split(",") if x]
    t = tables(runs, baseline) + "\n\n" + layering_vs_baseline(runs, baseline) + "\n\n" + diagnostics(runs, compare)
    print(t)
    if args.table:
        Path(args.table).write_text(t + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
