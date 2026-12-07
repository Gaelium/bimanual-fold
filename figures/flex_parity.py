"""Figure and tables for Gate B parity on the flex training cloth (docs/studies/flex-parity.md; decision 040).

    python figures/flex_parity.py --run GATE_RUN_ID [--training TRAINING_RUN_ID] [--table PATH]

Reads each run's episodes.jsonl and summary.json (runs/<run_id>/ or ../bimanual-fold-raw/runs/<run_id>/, written by
training/eval/flex_parity.py) and writes docs/studies/flex-parity/parity.png:
- per run, the agreement table: native success against Simulo success (spec 1's metric on each side's final vertices);
- per episode, the largest and the mean vertex distance between the two final states, marked by whether the outcomes
  agree;
- per step boundary, the largest vertex distance between the two sides (every episode and the median): where the
  trajectories split.
The markdown tables of the study go to stdout (and to --table PATH): agreement, where the sides split, the IoU spread,
each disagreement's IoU margins to spec 1's 0.70 (decision 044's run on the training cloth on), throughput, and
flex-run's memory and the clock check where the run recorded them (training/eval/flex_parity.py from decision 044).

    python figures/flex_parity.py --states RUN_ID [--seeds AGREE_SEED,DISAGREE_SEED]

writes docs/studies/flex-parity/states.png: the cloth from above at each step boundary, native and Simulo in their own
rows, for one episode whose outcomes agree and one whose outcomes differ, shaded by height above the table; each row's
label gives the side's IoU to three decimals (more where three would round it across 0.70). Picked by
rule unless --seeds is given: the agreeing episode where both sides fold with the smallest final worst-vertex distance
(else the agreeing episode with the smallest), and the disagreeing episode with the largest IoU difference (else the
agreeing episode with the largest final distance).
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
    ax.legend(fontsize=7, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, borderaxespad=0.2, handletextpad=0.3)
    ax.set_title(title, fontsize=9, color=TEXT, loc="left", pad=18)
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


IOU_BAR = 0.70  # spec 1: IoU >= 0.70 (training/eval/fold_metric.py's default)


def spread_table(runs: list[tuple[str, str, list[dict], dict]]) -> str:
    """How far the outcome is from a coin: the per-episode IoU on the two sides, the disagreements near spec 1's IoU
    bar, and the starts that already differ after the start settle (before any grasp)."""
    out = ["| Run | IoU, Simulo − native: median abs (largest) | IoU correlation, native vs Simulo | Episodes with an IoU within 0.05 of 0.70 (either side) | "
           "Disagreements with an IoU within 0.05 of 0.70 | Starts > 1 mm apart after the start settle (tucked) | Worst after the start settle (mm) | "
           "> 1 cm apart after the first fold step |",
           "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for label, run_id, rows, summ in runs:
        rs = [r for r in rows if r.get("simulo") is not None]
        ni = np.array([float(r["native"]["iou"]) for r in rs])
        si = np.array([float(r["simulo"]["iou"]) for r in rs])
        d = np.abs(si - ni)
        near = (np.abs(ni - IOU_BAR) <= 0.05) | (np.abs(si - IOU_BAR) <= 0.05)
        dis = np.array([not r["agree"] for r in rs])
        st = [(r["boundary_distance"].get("start_settle", {}).get("max_mm", 0.0), bool(r.get("tuck"))) for r in rs]
        early = [x for x in st if x[0] > 1.0]
        out.append(f"| `{run_id}` | {np.median(d):.3f} ({d.max():.3f}) | {np.corrcoef(ni, si)[0, 1]:.2f} | {int(near.sum())} | "
                   f"{int((near & dis).sum())} of {int(dis.sum())} | {len(early)} ({sum(t for _, t in early)}) | "
                   f"{max(x for x, _ in st):.1f} | "
                   f"{sum(r['boundary_distance'].get('left_side', {}).get('max_mm', 0.0) > 10.0 for r in rs)} of {len(rs)} |")
    return "\n".join(out) + "\n"


def disagreement_table(runs: list[tuple[str, str, list[dict], dict]]) -> str:
    """Each disagreement: both sides' IoU and its margin to spec 1's 0.70 (IoU minus 0.70), the smaller of the two
    margins in size, the area ratio, whether the start was tucked, and where the two sides split."""
    out = ["| Run | Seed | Tucked | Native: folds, IoU (margin), area | Simulo: folds, IoU (margin), area | Smaller margin | "
           "First step boundary > 1 cm apart | First grasp holding other vertices |",
           "| --- | --- | --- | --- | --- | --- | --- | --- |"]

    def side(o: dict) -> str:
        return (f"{'yes' if o['success'] else 'no'}, {o['iou']:.3f} ({o['iou'] - IOU_BAR:+.3f}), "
                f"{o['area_ratio']:.2f}")

    for label, run_id, rows, summ in runs:
        for r in rows:
            if r.get("simulo") is None or r["agree"]:
                continue
            m = min(abs(r["native"]["iou"] - IOU_BAR), abs(r["simulo"]["iou"] - IOU_BAR))
            out.append(f"| `{run_id}` | {r['seed']} | {'yes' if r.get('tuck') else 'no'} | {side(r['native'])} | "
                       f"{side(r['simulo'])} | {m:.3f} | {str(r.get('first_boundary_over_1cm')).replace('_', ' ')} | "
                       f"{str(r.get('first_grasp_split')).replace('_', ' ')} |")
    return "\n".join(out) + "\n"


def memory_table(runs: list[tuple[str, str, list[dict], dict]], benches: list[str]) -> str:
    """flex-run's process tree (ps RSS, sampled each second) and the clock check (system sleep inside the timed
    batches), where the run recorded them (training/eval/flex_parity.py from decision 044 on)."""
    out = ["| Run | Side | Processes | flex-run worker peak RSS, MiB: min / median / max (n) | Parent peak (MiB) | "
           "Tree peak total (MiB) | System sleep inside the timed batch |",
           "| --- | --- | --- | --- | --- | --- | --- |"]

    def mem(m: dict | None) -> str:
        if not m or not m.get("child_peak_mib"):
            return "not recorded | — | —"
        c = m["child_peak_mib"]
        return (f"{c['min']:.0f} / {c['median']:.0f} / {c['max']:.0f} ({c['n']}) | {m['parent_peak_mib']:.0f} | "
                f"{m['peak_total_mib']:.0f}")

    def clock(c: dict | None) -> str:
        if not c:
            return "not recorded"
        ev = c.get("system_sleep_events")
        return "unreadable" if ev is None else ("none" if not ev else "; ".join(ev) + " (timing invalid)")

    for label, run_id, rows, summ in runs:
        t = summ["summary"]["timing"]
        cl = t.get("clock") or {}
        p = t["processes"]
        out.append(f"| `{run_id}` | native | {p} | — | — | — | {clock(cl.get('native'))} |")
        out.append(f"| `{run_id}` | Simulo | {p} | {mem(summ['summary'].get('simulo_memory'))} | {clock(cl.get('simulo'))} |")
    for run_id in benches:
        s = json.loads((_bench_dir(run_id) / "summary.json").read_text())
        m, c = s["metrics"], s["config"]
        sim = c["side"] == "simulo"
        out.append(f"| `{run_id}` | {'Simulo' if sim else 'native'} | {c['processes']} | "
                   f"{mem(m.get('memory')) if sim else '— | — | —'} | {clock(m.get('clock'))} |")
    return "\n".join(out) + "\n"


def _bench_dir(run_id: str) -> Path:
    for d in (REPO_ROOT / "runs" / run_id, REPO_ROOT.parent / "bimanual-fold-raw" / "runs" / run_id):
        if (d / "summary.json").exists():
            return d
    from tools.robot_sim import _main_checkout_root

    main = _main_checkout_root(REPO_ROOT)
    if main is not None and (main.parent / "bimanual-fold-raw" / "runs" / run_id / "summary.json").exists():
        return main.parent / "bimanual-fold-raw" / "runs" / run_id
    raise SystemExit(f"run {run_id} not found")


def throughput_table(runs: list[tuple[str, str, list[dict], dict]], benches: list[str]) -> str:
    """Connor's amendment 2: each side's episodes per hour at a process count, flex-run's real-time factor.

    Stepping RTF: each episode's simulated seconds over its stepping wall time (compile and I/O excluded), mean over
    episodes. Aggregate: the batch's simulated seconds over (batch wall time x processes): sim-seconds per
    wall-second per process, everything included (bundles read, compile, stepping, outputs, idle at the batch's end)."""
    out = ["| Run | Side | Processes | Episodes | Batch wall (s) | Episodes per hour | Stepping RTF, mean (min–max) | "
           "Aggregate sim-s per wall-s per process | Stepping wall per episode, mean (s) | Compile or build, mean (s) | Final states identical to the source run | Power (start → end) |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]

    def power(p: dict) -> str:
        return f"{p.get('start', '?')} → {p.get('end', '?')}"

    for label, run_id, rows, summ in runs:
        t = summ["summary"]["timing"]
        both = [r for r in rows if r.get("simulo") is not None]
        p = t["processes"]
        nat_sim = sum(float(r["native_record"]["sim_time_s"]) for r in both)
        nat_rtf = [float(r["native_record"]["rtf"]) for r in both]
        nat_build = [float(r["native_record"]["build_s"]) for r in both]
        sim_sim = sum(float(r["simulo_record"]["simTimeS"]) for r in both)
        r_ = t["simulo_rtf_per_process"]
        out.append(f"| `{run_id}` | native | {p} | {t['native_episodes']} | {t['native_wall_s']:.0f} | "
                   f"{t['native_episodes_per_hour']:.0f} | {np.mean(nat_rtf):.3f} ({min(nat_rtf):.3f}–{max(nat_rtf):.3f}) | "
                   f"{nat_sim / (t['native_wall_s'] * p):.3f} | {np.mean([float(r['native_record']['wall_s']) for r in both]):.1f} | {np.mean(nat_build):.1f} | — | {power(summ.get('power', {}))} |")
        out.append(f"| `{run_id}` | Simulo | {p} | {t['simulo_episodes']} | {t['simulo_wall_s']:.0f} | "
                   f"{t['simulo_episodes_per_hour']:.0f} | {r_['mean']:.3f} ({r_['min']:.3f}–{r_['max']:.3f}) | "
                   f"{sim_sim / (t['simulo_wall_s'] * p):.3f} | {np.mean([float(r['simulo_record']['wallS']) for r in both]):.1f} | {t['simulo_compile_s_mean']:.1f} | — | {power(summ.get('power', {}))} |")
    for run_id in benches:
        s = json.loads((_bench_dir(run_id) / "summary.json").read_text())
        m, c = s["metrics"], s["config"]
        r_ = m["rtf_per_process"]
        comp = m.get("compile_s_mean", m.get("build_s_mean"))
        out.append(f"| `{run_id}` | {'Simulo' if c['side'] == 'simulo' else 'native'} | {c['processes']} | {m['episodes']} | "
                   f"{m['wall_s']:.0f} | {m['episodes_per_hour']:.0f} | {r_['mean']:.3f} ({r_['min']:.3f}–{r_['max']:.3f}) | "
                   f"{m['sim_time_s_total'] / (m['wall_s'] * c['processes']):.3f} | — | {comp:.1f} | "
                   f"{m['final_identical_to_source']} of {m['episodes']} (`{c['source_run']}`) | {power(s.get('power', {}))} |")
    return "\n".join(out) + "\n"


def pair_table(rows: list[dict], run_id: str, pair_id: str) -> str:
    """The native side against an earlier native run of the same seeds and cloth (a fold-rate study run): the same
    scripted fold through scripted_fold.seeded_episode instead of flex_scene.py's bundle and episode."""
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



STATE_PHASES = ("left_side", "right_side", "hem_up", "final_settle")


def iou_text(iou: float) -> str:
    """IoU to three decimals, and to more only where three would round it across spec 1's 0.70. Two decimals printed
    Simulo's 0.699 on seed 2104129476 of decision 044's gate run as "fails, IoU 0.70" (PR #31's post-approval review)."""
    v = float(iou)
    for d in range(3, 16):
        s = f"{v:.{d}f}"
        if (float(s) >= IOU_BAR) == (v >= IOU_BAR):
            return s
    return repr(v)


def outcome_label(side: str, o: dict) -> str:
    """A states-figure row's label: the side, whether its episode folds, and its IoU."""
    iou = o.get("iou")
    return f"{side}\n{'folds' if o.get('success') else 'fails'}" + (f", IoU {iou_text(iou)}" if iou is not None else "")


def pick_state_seeds(rows: list[dict]) -> list[tuple[int, str]]:
    """(seed, label) of the two episodes the states figure shows, by the rule in the module docstring."""
    rs = [r for r in rows if r.get("simulo") is not None]
    agree = [r for r in rs if r["agree"]]
    both = [r for r in agree if r["native"]["success"]] or agree
    out = []
    if both:
        r = min(both, key=lambda r: r["final_distance"]["max_mm"])
        out.append((int(r["seed"]), "outcomes agree" + (" (both fold)" if r["native"]["success"] else " (both fail)")))
    differ = [r for r in rs if not r["agree"]]
    if differ:
        r = max(differ, key=lambda r: abs(float(r["native"]["iou"]) - float(r["simulo"]["iou"])))
        out.append((int(r["seed"]), "outcomes differ"))
    elif agree:
        r = max(agree, key=lambda r: r["final_distance"]["max_mm"])
        out.append((int(r["seed"]), "outcomes agree, largest final distance"))
    return out


def _states(d: Path, seed: int) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """(triangles, native boundary states, Simulo boundary states) of one episode of a run folder."""
    import base64

    z = np.load(d / "native" / str(seed) / "traj.npz", allow_pickle=False)
    nat = {str(p): np.asarray(z["positions"][i], dtype=float) for i, p in enumerate(z["phases"])}
    doc = json.loads((d / "simulo" / f"s{seed}" / "trajectory.json").read_text())
    n = int(doc["nVertices"])
    sim = {str(f["phase"]).split(":", 1)[1]: np.frombuffer(base64.b64decode(f["positions"]), dtype="<f4").reshape(n, 3).astype(float)
           for f in doc["frames"] if str(f["phase"]).startswith("boundary:")}
    return np.asarray(doc["triangles"], dtype=int).reshape(-1, 3), nat, sim


def draw_states(run_id: str, seeds: list[tuple[int, str]], rows: list[dict], out: Path) -> None:
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    d = run_dir(run_id)
    byseed = {int(r["seed"]): r for r in rows}
    ramp = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e"])
    data = [(s, lab, *_states(d, s)) for s, lab in seeds]
    zmax = max(float(x[:, 2].max()) for _, _, _, nat, sim in data for x in (*nat.values(), *sim.values()))
    norm = Normalize(0.0, zmax * 1000.0)
    fig, axes = plt.subplots(2 * len(data), len(STATE_PHASES), figsize=(2.3 * len(STATE_PHASES), 2.25 * 2 * len(data)),
                             facecolor=SURFACE, squeeze=False)
    for k, (s, lab, tri, nat, sim) in enumerate(data):
        allxy = np.concatenate([x[:, :2] for x in (*nat.values(), *sim.values())])
        lo, hi = allxy.min(axis=0) - 0.02, allxy.max(axis=0) + 0.02
        r = byseed.get(s, {})
        for j, (side, states) in enumerate((("native", nat), ("Simulo", sim))):
            o = r.get("native" if side == "native" else "simulo") or {}
            for i, ph in enumerate(STATE_PHASES):
                ax = axes[2 * k + j, i]
                ax.set_aspect("equal")
                ax.set_xlim(lo[0], hi[0])
                ax.set_ylim(lo[1], hi[1])
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
                if ph in states:
                    x = states[ph]
                    zc = x[tri, 2].mean(axis=1) * 1000.0
                    order = np.argsort(zc)  # higher triangles drawn last, as seen from above
                    ax.tripcolor(x[:, 0], x[:, 1], tri[order], facecolors=zc[order], cmap=ramp, norm=norm,
                                 edgecolors="none", rasterized=True)
                if k == 0 and j == 0:
                    ax.set_title(ph.replace("_", " "), fontsize=9, color=TEXT)
                if i == 0:
                    ax.set_ylabel(outcome_label(side, o), fontsize=8, color=TEXT)
                if i == len(STATE_PHASES) - 1 and j == 0:
                    fd = r.get("final_distance", {}).get("max_mm")
                    ax.text(1.02, 0.0, f"seed {s}\n{lab}" + (f"\nworst vertex {fd / 10:.1f} cm apart at the end" if fd else ""),
                            transform=ax.transAxes, fontsize=8, color=TEXT, va="center", ha="left")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=ramp)
    cb = fig.colorbar(sm, ax=axes, orientation="horizontal", fraction=0.02, pad=0.02, aspect=50)
    cb.set_label("height above the table, mm (triangle mean)", fontsize=8, color=TEXT)
    cb.ax.tick_params(labelsize=7, colors=MUTED)
    fig.suptitle(f"{run_id}: the cloth from above at each step boundary, native (MuJoCo 3.7.0) and Simulo (flex-run, WASM)",
                 fontsize=9, color=TEXT, x=0.02, ha="left")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"wrote {out.relative_to(REPO_ROOT) if out.is_relative_to(REPO_ROOT) else out}: seeds {[s for s, _ in seeds]}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--states", default=None, metavar="RUN_ID", help="write states.png for this run instead")
    ap.add_argument("--seeds", default=None, help="with --states: AGREE_SEED,DISAGREE_SEED (default: by rule)")
    ap.add_argument("--run", default=None, help="the gate run (gateB_parity)")
    ap.add_argument("--training", default=None, help="the informational run on training seeds 1000-1049")
    ap.add_argument("--out", type=Path, default=OUT / "parity.png")
    ap.add_argument("--table", type=Path, default=None)
    ap.add_argument("--bench", default=None, help="comma-separated *-B-parity-bench-* runs for the throughput table")
    ap.add_argument("--pair", default=None,
                    help="with --training: an earlier native run of the same training seeds and cloth to compare the native "
                         "side with (the fold-rate study's 20261204-195549-B-flex-fold-rate on emp256_m0.5_2k, "
                         "20261204-194012-B-flex-fold-rate on emp256_m0.5_2k_mu_mem256)")
    args = ap.parse_args(argv)
    if args.states:
        rows, _ = load(args.states)
        if args.seeds:
            seeds = [(int(s), lab) for s, lab in zip(args.seeds.split(","), ("chosen episode", "chosen episode"))]
        else:
            seeds = pick_state_seeds(rows)
        draw_states(args.states, seeds, rows, OUT / "states.png" if args.out == OUT / "parity.png" else args.out)
        return 0
    if not args.run:
        raise SystemExit("give --run (or --states)")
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
    text += "\n" + spread_table(runs)
    text += "\n" + disagreement_table(runs)
    benches = [b for b in (args.bench or "").split(",") if b]
    text += "\n" + throughput_table(runs, benches)
    text += "\n" + memory_table(runs, benches)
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
