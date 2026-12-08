"""Figures and tables of the expert v2 study (docs/studies/expert-v2.md; decision 051).

    python figures/expert_v2.py --runs "dev c1 (on)=RUN+RUN+...;gate on=RUN+...;gate off=RUN+..." [--tables-only]
        [--table PATH]

Reads raw logs only (runs/<run_id>/episodes.jsonl in the checkout, else ../bimanual-fold-raw/runs/<run_id>/), one
label per logical run (its chunk runs joined with "+"). Writes to docs/studies/expert-v2/:
- success.png: Tier-1 successes per logical run with the 95% Wilson interval and spec 8's 0.90 bar;
- failure_modes.png: each logical run's failed episodes by decision 051's failure mode (`run_v2.failure_mode`);
and the study's tables on stdout (and --table PATH): successes, failure modes, steps, the hidden-pick rate per step
and per episode (with Wilson intervals, per arm and per kind of step), S3's counts per episode, decision 043's flag,
grasps (missed, slipped, vertices held), steps per fold, arm steps that broke the pinch rule, and the planner's reasons
for the grasps it tried in the folds it gave up.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from training.cloth import fold_rate as fr  # noqa: E402
from training.cloth import sweep  # noqa: E402
from training.expert import run_v2 as R  # noqa: E402

OUT = REPO_ROOT / "docs" / "studies" / "expert-v2"
TEXT, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
SERIES, BAR = "#257de0", "#b3261e"  # as figures/expert_v1.py


def run_dir(run_id: str) -> Path:
    local = REPO_ROOT / "runs" / run_id
    return local if local.exists() else fr.raw_runs() / run_id


def load(run_ids: list[str]) -> list[dict]:
    out = []
    for rid in run_ids:
        with (run_dir(rid) / "episodes.jsonl").open() as f:
            out += [json.loads(line) for line in f if line.strip()]
    return sorted(out, key=lambda r: int(r["seed"]))


def kind_of(label: str) -> str:
    return "hem" if label.startswith("hem") else ("side" if label.endswith("_side") or label == "sides" else "correction")


def table(rs: list[dict]) -> dict:
    n = len(rs)
    succ = sum(1 for r in rs if (r.get("metric") or {}).get("success"))
    modes: dict[str, int] = {}
    for r in rs:
        m = R.failure_mode(r)
        if m:
            modes[m] = modes.get(m, 0) + 1
    picks = hidden = 0
    by: dict[str, list[int]] = {}
    ep_hidden = 0
    steps_hidden = steps_n = 0
    for r in rs:
        any_h = False
        for s in r.get("steps") or []:
            h = s.get("hidden_pick") or {}
            steps_n += 1
            steps_hidden += int(h.get("hidden", 0) > 0)
            for arm, a in (h.get("arms") or {}).items():
                picks += 1
                hidden += int(bool(a.get("hidden")))
                any_h = any_h or bool(a.get("hidden"))
                for key in (f"arm:{arm}", f"kind:{kind_of(str(s.get('step', '')).split(':')[0])}"):
                    c = by.setdefault(key, [0, 0])
                    c[0] += int(bool(a.get("hidden")))
                    c[1] += 1
        ep_hidden += int(any_h)
    s3 = [R.s3_counts(r) for r in rs]

    def eps(f) -> int:
        return sum(1 for x in s3 if f(x))

    pk: dict[str, int] = {}
    for x in s3:
        for k, v in x["pinch_rule_kinds"].items():
            pk[k] = pk.get(k, 0) + v
    arm_steps = missed = slipped = held = held_zero = 0
    by_fold: dict[str, int] = {}
    pin_n = pin_bad = 0
    gave_up: dict[str, int] = {}
    for r in rs:
        for s in r.get("steps") or []:
            lab = str(s.get("step", "")).split(":")[0]
            by_fold[lab] = by_fold.get(lab, 0) + 1
            for a in s.get("acting") or []:
                arm_steps += 1
                missed += int(a in (s.get("missed") or []))
                slipped += int(a in (s.get("slipped") or []))
                h = int((s.get("held") or {}).get(a, 0))
                held += h
                held_zero += int(h == 0)
        for s in (r.get("pinch_rule") or {}).get("steps") or []:
            for x in (s.get("arms") or {}).values():
                if x.get("acting"):
                    pin_n += 1
                    pin_bad += int(int(x.get("violation_steps", 0)) > 0)
        for e in r.get("planner_log") or []:
            if e.get("v2") in R.GAVE_UP:
                for t in e.get("tried") or []:
                    for k, v in (t.get("reasons") or {}).items():
                        gave_up[k] = gave_up.get(k, 0) + int(v)
    flag = sum(1 for r in rs if (r.get("final_rest_stretch") or r.get("rest_stretch_worst") or 0) >= 1.3)
    steps = [int(r.get("steps_taken") or 0) for r in rs]
    return {
        "episodes": n, "success": succ, "wilson95": sweep.wilson(succ, n) if n else None,
        "failure_modes": dict(sorted(modes.items(), key=lambda kv: -kv[1])),
        "failure_045": {k: sum(1 for r in rs if r.get("failure") == k) for k in sorted({r.get("failure") for r in rs if r.get("failure")})},
        "steps_mean": sum(steps) / n if n else None, "steps_max": max(steps) if steps else None,
        "hidden_pick": {"picks": picks, "hidden": hidden, "rate": hidden / picks if picks else None,
                        "wilson95": sweep.wilson(hidden, picks) if picks else None,
                        "steps": steps_n, "steps_with_hidden": steps_hidden,
                        "episodes_with_hidden": ep_hidden, "by": {k: v for k, v in sorted(by.items())}},
        "s3_episodes_with": {"arm_arm": eps(lambda x: x["arm_arm_steps"] > 0),
                             "arm_table_nonfinger": eps(lambda x: x["arm_table_nonfinger_steps"] > 0),
                             "self_contact": eps(lambda x: sum(x["self_contact_steps"].values()) > 0),
                             "pinch_rule": eps(lambda x: x["pinch_rule_violation_steps"] > 0),
                             "arm_platform": eps(lambda x: x["arm_platform_steps"] > 0),
                             "joint_over_60pct_stall": eps(lambda x: x["joints_over_60pct_stall"] > 0)},
        "s3_steps": {"arm_arm": sum(x["arm_arm_steps"] for x in s3),
                     "arm_table_nonfinger": sum(x["arm_table_nonfinger_steps"] for x in s3),
                     "self_contact": sum(sum(x["self_contact_steps"].values()) for x in s3),
                     "pinch_rule": sum(x["pinch_rule_violation_steps"] for x in s3), "pinch_rule_kinds": pk},
        "grasps": {"arm_steps": arm_steps, "missed": missed, "slipped": slipped,
                   "held_mean": held / arm_steps if arm_steps else None, "held_zero": held_zero},
        "steps_by_fold": by_fold,
        "pinch_rule_arm_steps": {"arm_steps": pin_n, "with_violation": pin_bad},
        "gave_up_reasons": dict(sorted(gave_up.items(), key=lambda kv: -kv[1])),
        "rest_stretch_at_or_over_1p3": flag,
        "errors": sum(1 for r in rs if r.get("error")),
        "wall_s_mean": sum(float(r.get("task_wall_s") or 0) for r in rs) / n if n else None,
    }


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_success(tabs: dict[str, dict]) -> None:
    labels = list(tabs)
    fig, ax = plt.subplots(figsize=(7.0, 0.55 * len(labels) + 1.4), dpi=150)
    style(ax)
    for i, lab in enumerate(labels):
        t = tabs[lab]
        p = t["success"] / t["episodes"]
        lo, hi = t["wilson95"]
        ax.plot([lo, hi], [i, i], color=SERIES, linewidth=2, solid_capstyle="round")
        ax.plot([p], [i], "o", color=SERIES, markersize=8, markeredgecolor=SURFACE, markeredgewidth=2)
        ax.text(hi + 0.02, i, f"{t['success']}/{t['episodes']}", va="center", fontsize=9, color=TEXT)
    ax.axvline(0.90, color=BAR, linewidth=1.2, linestyle="--")
    ax.text(0.90, len(labels) - 0.4, " spec 8: 0.90", color=TEXT, fontsize=9, va="bottom")
    ax.set_yticks(range(len(labels)), labels, color=TEXT)
    ax.set_ylim(-0.6, len(labels) - 0.1)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Tier-1 success (95% Wilson interval)", color=TEXT, fontsize=9)
    ax.set_title("Expert v2, full arms, training cloth", color=TEXT, fontsize=11, loc="left")
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "success.png", facecolor=SURFACE)
    plt.close(fig)


def fig_modes(tabs: dict[str, dict]) -> None:
    labels = list(tabs)
    cols = min(3, len(labels))
    rows = -(-len(labels) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols + 1.5, 2.9 * rows), dpi=150, sharey=False,
                             squeeze=False)
    for ax in axes.flat[len(labels):]:
        ax.set_visible(False)
    for ax, lab in zip(axes.flat, labels):
        style(ax)
        modes = tabs[lab]["failure_modes"]
        keys = list(modes)[::-1]
        ax.barh(range(len(keys)), [modes[k] for k in keys], color=SERIES, height=0.6)
        for i, k in enumerate(keys):
            ax.text(modes[k] + 0.2, i, str(modes[k]), va="center", fontsize=9, color=TEXT)
        ax.set_yticks(range(len(keys)), keys, color=TEXT, fontsize=8)
        ax.set_title(f"{lab}: {tabs[lab]['episodes'] - tabs[lab]['success']} failed", color=TEXT, fontsize=10,
                     loc="left")
        ax.set_xlabel("episodes", color=TEXT, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "failure_modes.png", facecolor=SURFACE)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", required=True)
    ap.add_argument("--tables-only", action="store_true")
    ap.add_argument("--table", default=None)
    a = ap.parse_args(argv)
    groups = {}
    for part in a.runs.split(";"):
        lab, ids = part.split("=")
        groups[lab.strip()] = [x.strip() for x in ids.split("+") if x.strip()]
    tabs = {lab: table(load(ids)) for lab, ids in groups.items()}
    text = json.dumps({"runs": groups, "tables": tabs}, indent=1, default=float)
    print(text)
    if a.table:
        Path(a.table).write_text(text + "\n")
    if not a.tables_only:
        fig_success(tabs)
        fig_modes(tabs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
