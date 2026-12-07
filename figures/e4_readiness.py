"""Figure of the Phase E readiness gate (docs/studies/e4-readiness.md; decision 046).

    python figures/e4_readiness.py --e2e RUN_ID --faults RUN_ID [--case thermal-left-stream]

Reads raw logs only (../bimanual-fold-raw/runs/<run_id>/<case>/trial.json and the mocks' event logs beside it).

Writes docs/studies/e4-readiness/timeline.png:
- (a) the first e2e trial: observe (camera and joint readback), plan (policy and executor), execute (the twin and the
  mirror) and the readback barriers of each step (the two at the executor's arrive points, drawn over the execute,
  and the primitive's own after it), seconds from the first observation;
- (b) one fault case (default thermal-left-stream): the same phases until the stop, with the injection, the moment the
  fault reached the loop, and each arm's torque-off from its mock's event log;
- (c) every fault case's stop, measured as robot-sim's drill measures it (real/loop/bridges.py), against the 700 ms
  bound: by fault kind, the arm (colour) and the loop point (marker).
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
OUT = REPO_ROOT / "docs" / "studies" / "e4-readiness"
PHASES = (("observe", "#257de0"), ("plan", "#f47230"), ("execute", "#00b894"), ("barrier", "#f2a600"))
ARM_COLORS = {"left": "#257de0", "right": "#f47230"}
POINT_MARKERS = {"stream": "o", "barrier": "s", "observe": "^"}
TEXT = "#191919"
MUTED = "#666666"
KINDS = ("thermal", "overload", "buserror", "hang", "disconnect", "deadman", "kill", "freeze")


ROOT: Path | None = None  # --root (a smoke's folder); default the raw runs folder


def raw_runs() -> Path:
    if ROOT is not None:
        return ROOT
    from training.cloth.fold_rate import raw_runs as rr

    return rr()


def load_trial(run_id: str, case: str) -> dict:
    return json.loads((raw_runs() / run_id / case / "trial.json").read_text())


def phase_spans(trial: dict) -> list[tuple[int, str, float, float]]:
    out = []
    for s in trial["steps"]:
        ob = (s.get("observe") or {}).get("t_observe")
        if ob:
            out.append((s["step"], "observe", ob[0], ob[1]))
        if s.get("t_policy") and s.get("t_plan"):
            out.append((s["step"], "plan", s["t_policy"][0], s["t_plan"][1]))
        if s.get("t_execute"):
            out.append((s["step"], "execute", *s["t_execute"]))
        for b in s.get("arrive_barriers") or []:  # inside the execute span: drawn over it
            if b.get("t"):
                out.append((s["step"], "barrier", *b["t"]))
        if s.get("t_barrier"):
            out.append((s["step"], "barrier", *s["t_barrier"]))
    return out


def draw_timeline(ax, trial: dict, title: str, markers: list[tuple[float, str, str]] = ()) -> None:
    spans = phase_spans(trial)
    t0 = min(a for *_, a, _ in spans)
    colors = dict(PHASES)
    steps = sorted({s for s, *_ in spans})
    for s, name, a, b in spans:
        ax.barh(s, b - a, left=a - t0, height=0.6, color=colors[name], edgecolor="white", linewidth=2)
        if b - a > 0.6:
            ax.text((a + b) / 2 - t0, s, f"{b - a:.1f}", ha="center", va="center", fontsize=8, color=TEXT)
    # markers closer than 0.3 s share one line and one label (a stop's torque-offs are milliseconds apart)
    groups: list[list[tuple[float, str, str]]] = []
    for m in sorted(markers):
        if groups and m[0] - groups[-1][0][0] < 0.3:
            groups[-1].append(m)
        else:
            groups.append([m])
    # each label is anchored to its own line (review round 4): its box's near edge sits on the line (its far edge
    # toward the middle of the axis), framed in the line's own style, one label per row, one event per text line
    x_end = max(b for *_, b in spans) - t0
    for k, g in enumerate(groups):
        x = g[0][0] - t0
        ax.axvline(x, color=TEXT, lw=1.2, ls=g[0][2])
        ha = "right" if x > 0.5 * x_end else "left"
        ax.text(x, 0.96 - 0.2 * k, "\n".join(lab for _, lab, _ in g), transform=ax.get_xaxis_transform(),
                ha=ha, va="top", fontsize=8, color=TEXT,
                bbox=dict(boxstyle="square,pad=0.3", facecolor="white", edgecolor=TEXT, linestyle=g[0][2], lw=0.8))
    ax.set_yticks(steps, [f"step {s}" for s in steps])
    ax.invert_yaxis()
    ax.set_xlabel("seconds from the first observation")
    ax.set_title(title, fontsize=10, loc="left", color=TEXT)
    ax.grid(axis="x", color="#e5e5e5", lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def fault_markers(trial: dict) -> list[tuple[float, str, str]]:
    m = []
    if trial.get("t_injected"):
        m.append((trial["t_injected"], f"inject {trial['case']['kind']} ({trial['case']['arm']})", "--"))
    if trial.get("t_fault"):
        m.append((trial["t_fault"], "fault reaches the loop", ":"))
    for arm, t in (trial.get("torque_off") or {}).items():
        if t is not None:
            m.append((t, f"{arm} torque off", "-"))
    return m


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--e2e", required=True)
    p.add_argument("--faults", required=True)
    p.add_argument("--case", default="thermal-left-stream")
    p.add_argument("--root", default=None, help="runs folder (default ../bimanual-fold-raw/runs)")
    p.add_argument("--out", default=str(OUT / "timeline.png"))
    a = p.parse_args(argv)
    global ROOT
    ROOT = Path(a.root) if a.root else None
    e2e = load_trial(a.e2e, "e2e-1")
    fault = load_trial(a.faults, a.case)
    summary = json.loads((raw_runs() / a.faults / "summary.json").read_text())
    fig = plt.figure(figsize=(12, 9.5), constrained_layout=True)
    gs = fig.add_gridspec(3, 1, height_ratios=[1.0, 1.0, 1.5])
    ax_a, ax_b, ax_c = (fig.add_subplot(gs[i]) for i in range(3))
    draw_timeline(ax_a, e2e, f"(a) e2e trial ({a.e2e}/e2e-1): verdict {e2e['verdict']['reason']}, "
                             f"{e2e['verdict']['steps']} steps")
    draw_timeline(ax_b, fault, f"(b) fault case {a.case}: verdict {fault['verdict']['reason']}, stop spread "
                               f"{fault['timing']['spread_ms']} ms ({fault['timing']['reference']})",
                  fault_markers(fault))
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in PHASES]
    ax_a.legend(handles, [n for n, _ in PHASES], ncol=4, loc="upper right", frameon=False, fontsize=9)
    # (c) every fault case's stop
    rows = [r for r in summary["rows"] if r.get("spread_ms") is not None or r["case"].split("-")[0] in KINDS]
    for r in rows:
        kind, arm, point = r["case"].split("-")
        x = KINDS.index(kind) + {"left": -0.18, "right": 0.18}[arm] + {"stream": -0.08, "barrier": 0.0, "observe": 0.08}[point]
        y = r.get("spread_ms")
        if y is None:
            ax_c.text(x, 0.5, "no stop", ha="center", rotation=90, fontsize=8, color=TEXT)
            continue
        ax_c.scatter([x], [y], s=64, marker=POINT_MARKERS[point], color=ARM_COLORS[arm], edgecolor="white",
                     linewidth=1.5, zorder=3)
    ax_c.axhline(700, color=TEXT, lw=1.2, ls="--")
    ax_c.text(len(KINDS) - 0.5, 700, "700 ms bound (spec 9 E2)", ha="right", va="bottom", fontsize=9, color=TEXT)
    ax_c.set_xticks(range(len(KINDS)), KINDS)
    ax_c.set_ylabel("stop time (ms, log scale), as the drill measures it")
    ax_c.set_yscale("log")
    ax_c.set_ylim(0.3, 5000)
    ax_c.set_title(f"(c) every fault case ({a.faults}): {sum(1 for r in rows if r['pass'])}/{len(rows)} pass; "
                   "thermal, overload, deadman, disconnect: spread of the two torque-offs; kill, freeze: other arm "
                   "after the last write; buserror, hang: other arm after the fault applied",
                   fontsize=9, loc="left", color=TEXT, wrap=True)
    ax_c.grid(axis="y", color="#e5e5e5", lw=0.8)
    ax_c.set_axisbelow(True)
    for sp in ("top", "right"):
        ax_c.spines[sp].set_visible(False)
    hs = [plt.Line2D([], [], ls="", marker="o", color=c, markersize=8) for c in ARM_COLORS.values()]
    hs += [plt.Line2D([], [], ls="", marker=m, color=MUTED, markersize=8) for m in POINT_MARKERS.values()]
    ax_c.legend(hs, [f"{a} arm" for a in ARM_COLORS] + [f"during {p}" for p in POINT_MARKERS], ncol=5,
                loc="upper left", frameon=False, fontsize=9)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
