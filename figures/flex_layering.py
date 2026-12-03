"""Figure and tables for the flex study's section 7 (decision 028 addendum): the last flex layering attempts.

    python figures/flex_layering.py --screen RUN_ID[,RUN_ID...] --grid RUN_ID[,RUN_ID...] [--replicate RUN_ID[,RUN_ID...]]
        [--reference 20261202-182144-B-flex-grid]

Reads each run's episodes.jsonl (runs/<run_id>/ or ../bimanual-fold-raw/runs/<run_id>/, as figures/flex_feasibility.py)
and writes:
- docs/studies/flex-feasibility/layering-screen.png, layering-grid.png and layering-replicate.png: per candidate, the mean
  share of vertices inside another layer after each fold (Gate B's bar, 1%, marked), fold success and the share of episodes
  under 1% after the hem fold;
- the markdown tables of the study's section 7 on stdout (--table PATH writes them to a file too).

The reference run supplies `elliptic_margin` and `elliptic_margin_flexself` on the same 50 seeds (layering at decision 026's
merged 0.8345 mm), for the paired comparisons; a candidate re-run in a layer stage takes precedence over the reference.
The replicate runs (fresh seeds 6000-6049) pair only with the replicate's own `elliptic_margin` and `_flexself` episodes.
The hem fold's 95% interval is a percentile bootstrap over episodes (10,000 resamples, generator seed 0).
"""

from __future__ import annotations

import argparse
import importlib.util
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
REFERENCE = "20261202-182144-B-flex-grid"
FOLDS = ("left_side", "right_side", "hem_up")
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = ("#9ec5f0", "#257de0", "#0b3d78")  # folds 1, 2, 3
RED = "#d1453b"
LOG_FLOOR = 0.01  # % : the left edge of the log axis (a mean of 0 is drawn as no bar)


def _ff():
    spec = importlib.util.spec_from_file_location("flex_feasibility_fig", REPO_ROOT / "figures" / "flex_feasibility.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def lay(r: dict, i: int) -> float:
    """Fraction inside another layer after fold i; nan if the episode stopped before it."""
    st = r.get("steps", [])
    if len(st) > i and st[i].get("layering", {}).get("fraction") is not None:
        return float(st[i]["layering"]["fraction"])
    return float("nan")


def _finite_max(values: list) -> float:
    v = [float(x) for x in values if isinstance(x, (int, float)) and math.isfinite(float(x))]
    return max(v) if v else float("nan")


def folded_rest(r: dict) -> float:
    """Worst edge stretch at rest after the folds: each fold's settle and the final settle (the start settle not
    included; the registry's rest_stretch_folded_max, training/cloth/sweep.py)."""
    return _finite_max([s.get("rest_stretch") for s in r.get("steps", [])] + [r.get("final_rest_stretch")])


def rest_worst(r: dict) -> float:
    """Worst edge stretch at rest anywhere in the episode: the start settle, each fold's settle and the final settle."""
    return _finite_max([r.get("rest_stretch"), folded_rest(r)])


def stable(r: dict) -> bool:
    """Gate B's stability for one episode: it ran to the end with no NaN, explosion, MuJoCo warning or error, and its
    worst edge stretch at rest (after the start settle, each fold and the final settle) stayed below 1.3x."""
    return (bool(r.get("ok")) and r.get("finite") is not False and not r.get("exploded") and not r.get("error")
            and not any((r.get("warnings") or {}).values()) and rest_worst(r) < GATE_B_STRETCH_AT_REST)


def stats(rs: list[dict]) -> dict:
    n = len(rs)
    succ = sum(1 for r in rs if r.get("metric", {}).get("success"))
    out = {"n": n, "success": succ, "wilson": wilson(succ, n), "stable": sum(stable(r) for r in rs)}
    for i, f in enumerate(FOLDS):
        v = np.array([lay(r, i) for r in rs])
        ok = v[np.isfinite(v)]
        out[f] = {"mean": float(ok.mean()) if ok.size else float("nan"), "max": float(ok.max()) if ok.size else float("nan"),
                  "below_1pct": int((ok < GATE_B_LAYERING).sum()), "measured": int(ok.size)}
    out["rest_start_max"] = max((float(r["rest_stretch"]) for r in rs if isinstance(r.get("rest_stretch"), (int, float))
                                 and math.isfinite(r["rest_stretch"])), default=float("nan"))
    out["rest_folded_max"] = _finite_max([folded_rest(r) for r in rs])
    rtf = [float(r["rtf"]) for r in rs if isinstance(r.get("rtf"), (int, float)) and math.isfinite(r["rtf"])]
    out["rtf"] = float(np.mean(rtf)) if rtf else float("nan")
    walls = [float(r["task_wall_s"]) for r in rs if isinstance(r.get("task_wall_s"), (int, float))]
    out["wall_mean"] = float(np.mean(walls)) if walls else float("nan")
    cap = [(s.get("cap_steps"), s.get("physics_steps")) for r in rs for s in r.get("steps", [])[2:3]]
    cap = [(c, p) for c, p in cap if c is not None and p]
    out["hem_cap_share"] = float(np.mean([c / p for c, p in cap])) if cap else None
    out["passes_layering"] = all(out[f]["mean"] < GATE_B_LAYERING for f in FOLDS) and out["stable"] == n and n >= 50
    return out


def mean_ci(values: list[float], n_boot: int = 10_000, seed: int = 0) -> tuple[float, float]:
    """95% percentile-bootstrap interval of the mean over episodes (nan entries dropped)."""
    v = np.asarray([x for x in values if math.isfinite(x)], dtype=float)
    if v.size == 0:
        return float("nan"), float("nan")
    idx = np.random.default_rng(seed).integers(0, v.size, size=(n_boot, v.size))
    lo, hi = np.percentile(v[idx].mean(axis=1), [2.5, 97.5])
    return float(lo), float(hi)


def paired(a: list[dict], b: list[dict]) -> tuple[int, int]:
    """(gained, lost) fold successes of a against b, seed by seed."""
    sa = {r["seed"]: bool(r.get("metric", {}).get("success")) for r in a}
    sb = {r["seed"]: bool(r.get("metric", {}).get("success")) for r in b}
    common = sorted(set(sa) & set(sb))
    return sum(sa[s] and not sb[s] for s in common), sum(sb[s] and not sa[s] for s in common)


def _pct(v: float) -> str:
    return "—" if not math.isfinite(v) else f"{100 * v:.2f}%"


def _share(v: float | None) -> str:
    """A share of steps (the cap column): one decimal below 10%, so a rare cap is not printed as 0%; whole percents above."""
    if v is None:
        return "—"
    pct = 100 * v  # formatted once from the raw value (rounding twice would print 70.52% as 70%)
    return f"{pct:.0f}%" if round(pct, 1) >= 10 else f"{pct:.1f}%"


def table(data: dict[str, list[dict]], order: list[str], source: dict[str, str], ref: dict[str, list[dict]]) -> str:
    ff = _ff()
    head = ("| Candidate | Run | Folds (95% Wilson) | Inside another layer after folds 1 / 2 / 3: mean | Episodes < 1% after folds 1 / 2 / 3 "
            "| Hem fold mean, 95% bootstrap | Stable | Rest stretch max: start / after folds | Paired with `elliptic_margin` / `_flexself` (+ / −) | RTF per process "
            "| Episodes/h at 10 processes (est.) | Hem steps at the cap |")
    lines = [head, "|" + " --- |" * (head.count("|") - 1)]
    for c in order:
        rs = data[c]
        s = stats(rs)
        lo, hi = s["wilson"]
        pr = []
        for base in ("elliptic_margin", "elliptic_margin_flexself"):
            if base in ref and c != base:
                g, lost = paired(rs, ref[base])
                pr.append(f"+{g} / −{lost} (p {ff._sign_p(g, lost)})")
            else:
                pr.append("—")
        eph = 10 * 3600.0 / s["wall_mean"] if math.isfinite(s["wall_mean"]) and s["wall_mean"] > 0 else float("nan")
        cap = _share(s["hem_cap_share"])
        lo3, hi3 = mean_ci([lay(r, 2) for r in rs])
        lines.append(
            f"| `{c}` | {source.get(c, '')} | {s['success']}/{s['n']} ({100 * lo:.0f}–{100 * hi:.0f}%) | "
            + " / ".join(_pct(s[f]["mean"]) for f in FOLDS) + " | "
            + " / ".join(f"{s[f]['below_1pct']}/{s[f]['measured']}" for f in FOLDS) + f" | {_pct(lo3)}–{_pct(hi3)} | "
            f"{s['stable']}/{s['n']} | "
            f"{s['rest_start_max']:.3f} / {s['rest_folded_max']:.3f} | {pr[0]}; {pr[1]} | {s['rtf']:.3f} | "
            f"{eph:,.0f} | {cap} |")
    return "\n".join(lines) + "\n"


def figure(data: dict[str, list[dict]], order: list[str], path: Path, title: str) -> None:
    n = len(order)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 0.42 * n + 1.6), sharey=True, gridspec_kw={"width_ratios": [2.2, 1]})
    y = np.arange(n)[::-1]
    h = 0.26
    for i, f in enumerate(FOLDS):
        means = np.array([stats(data[c])[f]["mean"] for c in order]) * 100
        # log axis: the attempts span 0.03% to 25%, and the bar that matters sits at 1%
        ax1.barh(y + (1 - i) * h, np.maximum(means, LOG_FLOOR) - LOG_FLOOR, left=LOG_FLOOR, height=h, color=COLORS[i],
                 label=f"after fold {i + 1} ({f.replace('_', ' ')})")
        for yy, m in zip(y + (1 - i) * h, means):
            if math.isfinite(m):
                ax1.text(max(m, LOG_FLOOR) * 1.08, yy, f"{m:.2f}" if m < 10 else f"{m:.1f}", va="center", fontsize=6.5, color=MUTED)
    ax1.set_xscale("log")
    ax1.set_xlim(LOG_FLOOR, 60)
    ax1.set_xticks([0.01, 0.1, 1, 10])
    ax1.set_xticklabels(["0.01", "0.1", "1", "10"])
    ax1.axvline(100 * GATE_B_LAYERING, color=RED, lw=1.2, ls="--")
    ax1.text(100 * GATE_B_LAYERING * 1.08, y.max() + 0.62, "Gate B: < 1%", color=RED, fontsize=7.5)
    ax1.set_yticks(y)
    ax1.set_yticklabels(order, fontsize=8, color=TEXT)
    ax1.set_xlabel("vertices inside another layer, mean over episodes (%, log scale)", fontsize=8, color=TEXT)
    ax1.legend(fontsize=7, frameon=False, loc="lower right")
    ax1.set_title(title, fontsize=9, color=TEXT, loc="left")
    for c, yy in zip(order, y):
        s = stats(data[c])
        lo, hi = s["wilson"]
        p = s["success"] / s["n"] if s["n"] else float("nan")
        ax2.errorbar([100 * p], [yy], xerr=[[100 * (p - lo)], [100 * (hi - p)]], fmt="o", color=COLORS[1], ms=4, capsize=2)
        below = s["hem_up"]["below_1pct"] / max(s["hem_up"]["measured"], 1)
        ax2.plot([100 * below], [yy], "s", color=RED, ms=4)
        if s["stable"] < s["n"]:
            ax2.text(101, yy, f"unstable {s['n'] - s['stable']}/{s['n']}", fontsize=6.5, color=RED, va="center")
    ax2.plot([], [], "o", color=COLORS[1], label="fold success (95% Wilson)")
    ax2.plot([], [], "s", color=RED, label="episodes < 1% after the hem fold")
    ax2.set_xlim(-2, 125)
    ax2.set_xlabel("% of episodes", fontsize=8, color=TEXT)
    ax2.legend(fontsize=7, frameon=False, loc="lower right")
    for ax in (ax1, ax2):
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=7.5, colors=MUTED)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def gather(run_ids: list[str]) -> tuple[dict[str, list[dict]], dict[str, str]]:
    ff = _ff()
    data: dict[str, list[dict]] = {}
    source: dict[str, str] = {}
    for rid in run_ids:
        for c, rs in ff.load(rid).items():
            data.setdefault(c, []).extend(rs)
            source[c] = f"`{rid[9:15]}`"
    return data, source


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--screen", default=None, help="comma-separated layer-screen run ids")
    ap.add_argument("--grid", default=None, help="comma-separated layer-grid run ids")
    ap.add_argument("--replicate", default=None, help="comma-separated layer-replicate run ids")
    ap.add_argument("--reference", default=REFERENCE)
    ap.add_argument("--table", default=None, help="also write the tables to this file")
    args = ap.parse_args(argv)
    ff = _ff()
    ref = {c: rs for c, rs in ff.load(args.reference).items() if c in ("elliptic_margin", "elliptic_margin_flexself")}
    out = []
    if args.screen:
        data, source = gather(args.screen.split(","))
        order = list(data)
        figure(data, order, OUT / "layering-screen.png", "Layer screens: the grid's seeds 1000–1004")
        out.append("Screen\n\n" + table(data, order, source, ref))
    if args.grid:
        data, source = gather(args.grid.split(","))
        for c, rs in ref.items():
            if c not in data:
                data[c], source[c] = rs, f"`{args.reference[9:15]}`"
        order = ["elliptic_margin", "elliptic_margin_flexself"] + [c for c in data if c not in ("elliptic_margin", "elliptic_margin_flexself")]
        figure(data, order, OUT / "layering-grid.png", "Layering attempts on the grid's 50 seeds (1000–1049)")
        out.append("Grid\n\n" + table(data, order, source, ref))
    if args.replicate:
        data, source = gather(args.replicate.split(","))
        own = {c: rs for c, rs in data.items() if c in ("elliptic_margin", "elliptic_margin_flexself")}
        order = [c for c in ("elliptic_margin", "elliptic_margin_flexself") if c in data] + [c for c in data if c not in own]
        figure(data, order, OUT / "layering-replicate.png", "Replicate on fresh seeds 6000–6049")
        out.append("Replicate\n\n" + table(data, order, source, own))
    text = "\n".join(out)
    print(text)
    if args.table:
        Path(args.table).write_text(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
