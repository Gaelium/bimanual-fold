"""Figures and tables of the flex fold-rate study (docs/studies/flex-fold-rate.md; Connor, 4 Dec 2026).

    python figures/flex_fold_rate.py --runs RUN_ID[,RUN_ID...] --ideal RUN_ID [--gate-fold 20261203-094338-B-gate-fold]
        [--reference 20261203-040747-B-flex-layer-grid:emp256_m0.5_2k,20261202-182144-B-flex-grid:elliptic_margin]
        [--seeds 1001,1005,...] [--processes 10] [--table PATH]

Reads raw logs only (runs/<run_id>/ in the checkout, else ../bimanual-fold-raw/runs/<run_id>/):
- the fold-rate runs (`python -m training.cloth.fold_rate run`): episodes.jsonl and traj/<config>/<seed>.npz, the cloth's
  vertex positions at the end of every phase;
- the ideal-fold run (`python -m training.cloth.fold_rate ideal`): its summary;
- optionally Gate B's fold run (decision 029, PR #17; seeds 20000-20999, material randomized): its episodes.jsonl and
  traj/<seed>.npz (positions at every step boundary). Read only, as a record; nothing is re-run on those seeds.
Each garment is re-generated from its seed (training.cloth.scripted_fold.seeded_garment with the candidate's mesh
configuration: deterministic) for its triangles, rest shape and start pose.

Writes to docs/studies/flex-fold-rate/:
- overlays.png: final footprints in the shirt's starting frame against the target rectangle, for the chosen seeds
  (default: the seeds `emp256_m0.5_2k` fails and `elliptic_margin` folds), one row per configuration and one for the
  ideal kinematic fold of the same start: cloth inside the target, cloth outside it, target left uncovered;
- iou-loss.png: per configuration, the footprint IoU of every episode (spec 1's 0.70 marked) and the mean IoU loss
  charged to each edge of the target rectangle (training.cloth.fold_rate.iou_loss);
- the study's tables on stdout (and --table PATH): success and paired tests, failing conditions, IoU loss by edge,
  how far cloth reaches past each edge, landing errors per fold, and (with --gate-fold) Gate B's loss by edge and its
  fold success by material.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import textwrap
from functools import lru_cache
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
from training.cloth.scene import SceneConfig  # noqa: E402
from training.garment import flat_shirt as fs  # noqa: E402
from training.garment.mesh import MeshConfig  # noqa: E402

OUT = REPO_ROOT / "docs" / "studies" / "flex-fold-rate"
GATE_FOLD = "20261203-094338-B-gate-fold"
REFERENCE = "20261203-040747-B-flex-layer-grid:emp256_m0.5_2k,20261202-182144-B-flex-grid:elliptic_margin"
TEXT, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
INSIDE, OUTSIDE, MISSED = "#bdbdbd", "#f47230", "#257de0"  # cloth in the target; cloth outside it; target uncovered
EDGE_COLORS = {"left": "#257de0", "right": "#f47230", "bottom": "#00b894", "top": "#f2a600"}  # categorical slots 1-4
EDGE_NAMES = {"left": "left edge, x = -W/4", "right": "right edge, x = +W/4", "bottom": "hem-fold line, y = 0",
              "top": "collar line, y = L/2"}
CROP = (-0.26, 0.26, -0.14, 0.40)  # shirt frame (m): every target rectangle of the youth XS size range, with margin
LABEL = {"elliptic_margin": "elliptic_margin (1,500 v., no patches)", "emp256_m0.5_2k": "emp256_m0.5_2k (Gate B cloth)",
         "emp256_m0.5_2k_mu": "+ cloth-cloth mu 0.404, 64 MB arena (overflows)",
         "emp256_m0.5_2k_mu_mem256": "+ cloth-cloth mu 0.404, 256 MB arena", "ideal": "ideal kinematic fold (same start)",
         "emp256_m0.5_2k_hem_arc0.4": "Gate B cloth, hem arc 0.4", "emp256_m0.5_2k_hem_arc0.2": "Gate B cloth, hem arc 0.2"}
ORDER = ("elliptic_margin", "emp256_m0.5_2k", "emp256_m0.5_2k_mu", "emp256_m0.5_2k_mu_mem256", "emp256_m0.5_2k_hem_arc0.4",
         "emp256_m0.5_2k_hem_arc0.2")


def run_dir(run_id: str) -> Path:
    local = REPO_ROOT / "runs" / run_id
    return local if local.exists() else fr.raw_runs() / run_id


def episodes(run_id: str, config: str | None = None) -> list[dict]:
    return fr.load_episodes(run_id, config, root=run_dir(run_id).parent)


@lru_cache(maxsize=256)
def garment(seed: int, mesh_name: str):
    return sf.seeded_garment(seed, mesh_config=MeshConfig(target_vertices=2000) if mesh_name == "2k" else None)


def mesh_name(config: str) -> str:
    return "2k" if sweep.candidate_mesh(config) == MeshConfig(target_vertices=2000) else "1.5k"


def final_state(run_id: str, config: str | None, seed: int) -> dict[str, np.ndarray]:
    d = run_dir(run_id) / "traj"
    path = (d / config / f"{seed}.npz") if config and (d / config).exists() else d / f"{seed}.npz"
    return fr.load_traj(path)


def analyse(run_id: str, config: str, cfg: SceneConfig = SceneConfig()) -> list[dict]:
    """Per episode: metric, IoU loss by edge, landing errors (fold-rate runs) from the final and phase states."""
    out = []
    for r in episodes(run_id, config):
        seed = int(r["seed"])
        mesh = garment(seed, mesh_name(config))
        st = final_state(run_id, config, seed)
        fin = st.get("final_settle")
        row = {"seed": seed, "success": bool(r["metric"]["success"]), "metric": r["metric"], "steps": r.get("steps", [])}
        if fin is not None:
            row["loss"] = fr.iou_loss(mesh, fin, cfg)
            row["landing"] = fr.landing(mesh, st)
        out.append(row)
    return out


def _gate_task(args: tuple) -> dict:
    run_id, seed = args
    mesh = garment(int(seed), "2k")
    st = final_state(run_id, None, int(seed))
    return {"seed": int(seed), "loss": fr.iou_loss(mesh, st["final_settle"], SceneConfig())}


def gate_losses(run_id: str, processes: int) -> list[dict]:
    """IoU loss by edge of every Gate B fold episode's final state (its own logged positions), on up to 10 processes."""
    rs = episodes(run_id)
    seeds = [int(r["seed"]) for r in rs if r.get("ok")]
    with mp.get_context("spawn").Pool(min(int(processes), sweep.MAX_PROCESSES)) as pool:
        loss = {d["seed"]: d["loss"] for d in pool.imap_unordered(_gate_task, [(run_id, s) for s in seeds], chunksize=4)}
    return [{"seed": int(r["seed"]), "success": bool(r["metric"]["success"]), "metric": r["metric"],
             "material": r.get("material"), "tuck": (r.get("tuck") or {}).get("target"), "loss": loss.get(int(r["seed"]))}
            for r in rs]


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def _f(v: float, nd: int = 3) -> str:
    return "—" if v is None or not math.isfinite(v) else f"{v:.{nd}f}"


def success_table(rows: dict[str, list[dict]], ref: dict[str, list[dict]]) -> str:
    lines = ["| Configuration | Folds | Failing conditions | IoU median | Area ratio median | Paired with the Gate B cloth "
             "(gained / lost, exact p) | Paired with `elliptic_margin` |", "|" + " --- |" * 7]
    for c, rs in rows.items():
        t = fr.condition_table([{"seed": r["seed"], "metric": r["metric"]} for r in rs])
        s = fr.successes([{"seed": r["seed"], "metric": r["metric"]} for r in rs])
        cells = []
        for base in ("emp256_m0.5_2k", "elliptic_margin"):
            if base in ref and base != c:
                p = fr.paired(s, fr.successes(ref[base]))
                cells.append(f"+{p['gained']} / −{p['lost']}, p = {p['p_exact']:.3g}")
            else:
                cells.append("—")
        fails = ", ".join(f"{k}: {v}" for k, v in t["combinations"].items() if k != "success") or "none"
        lines.append(f"| `{c}` | {t['success']}/{t['episodes']} | {fails} | "
                     f"{np.median([r['metric']['iou'] for r in rs]):.3f} | {np.median([r['metric']['area_ratio'] for r in rs]):.3f} | "
                     + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def loss_table(rows: dict[str, list[dict]]) -> str:
    lines = ["| Configuration | Episodes | 1 − IoU, mean | Charged to: left / right / hem-fold line / collar line (mean) | "
             "Cloth past the edge, 95th pct. reach (median over episodes, cm): left / right / hem line / collar | "
             "Extra / missed area (mean, cm²) |", "|" + " --- |" * 6]
    for c, rs in rows.items():
        rs = [r for r in rs if r.get("loss")]
        if not rs:
            continue
        lm = {e: np.mean([r["loss"]["loss"][e] for r in rs]) for e in fr.EDGES}
        reach = {e: 100 * np.median([r["loss"]["reach_p95_m"][e] for r in rs]) for e in fr.EDGES}
        lines.append(f"| `{c}` | {len(rs)} | {np.mean([1 - r['loss']['iou'] for r in rs]):.3f} | "
                     + " / ".join(f"{lm[e]:.3f}" for e in fr.EDGES) + " | " + " / ".join(f"{reach[e]:.1f}" for e in fr.EDGES)
                     + f" | {1e4 * np.mean([r['loss']['extra_m2'] for r in rs]):.0f} / "
                       f"{1e4 * np.mean([r['loss']['missed_m2'] for r in rs]):.0f} |")
    return "\n".join(lines) + "\n"


OVERFLOW_PHASES = ("left_side:settle", "right_side:settle", "hem_up:carry", "hem_up:release", "final_settle")


def phase_overflow(run_id: str, config: str, cfg: SceneConfig = SceneConfig()) -> list[dict]:
    """Per episode and step boundary: cloth past each side line by half (fold_rate.side_overflow) and the cloth that
    fold_rate.iou_loss charges to the collar line."""
    out = []
    for r in episodes(run_id, config):
        seed = int(r["seed"])
        mesh = garment(seed, mesh_name(config))
        st = final_state(run_id, config, seed)
        row = {"seed": seed}
        for ph in OVERFLOW_PHASES:
            if ph in st:
                row[ph] = {**fr.side_overflow(mesh, st[ph], cfg), "top_extra_m2": fr.iou_loss(mesh, st[ph], cfg)["extra_by_edge_m2"]["top"]}
        out.append(row)
    return out


def phase_table(rows: dict[str, list[dict]]) -> str:
    """The study's fold-by-fold table: mean cm² past the left line, the right line (both halves) and the collar line."""
    def mean_cm2(rs: list[dict], ph: str, key: str) -> str:
        v = [sum(r[ph][f"{h}_{key}_m2"] for h in ("lower", "upper")) if key != "top" else r[ph]["top_extra_m2"] for r in rs]
        return f"{1e4 * float(np.mean(v)):.0f}"

    def reach(rs: list[dict], half: str) -> str:
        return f"{100 * float(np.median([r['right_side:settle'][f'{half}_left_p95_m'] for r in rs])):.1f}"

    out = ["| Configuration | Past the left line (cm², mean): after the left fold → after the right fold → end of the hem carry → "
           "final | Past the right line: after the right fold → end of the hem carry → final | Past the collar line: end of the "
           "hem carry → after release → final | Left side past its line after the right fold, 95th pct. (median, cm): below / "
           "above the hem-fold line |", "| --- | --- | --- | --- | --- |"]
    for c, rs in rows.items():
        left = " → ".join(mean_cm2(rs, ph, "left") for ph in ("left_side:settle", "right_side:settle", "hem_up:carry", "final_settle"))
        right = " → ".join(mean_cm2(rs, ph, "right") for ph in ("right_side:settle", "hem_up:carry", "final_settle"))
        top = " → ".join(mean_cm2(rs, ph, "top") for ph in ("hem_up:carry", "hem_up:release", "final_settle"))
        out.append(f"| `{c}` | {left} | {right} | {top} | {reach(rs, 'lower')} / {reach(rs, 'upper')} |")
    return "\n".join(out) + "\n"


def landing_table(rows: dict[str, list[dict]]) -> str:
    """Median landing error along the pick-to-place direction (cm; negative: short of the place) per fold and gripper,
    at the end of the carry and after the fold's settle, and the median slide between them."""
    lines = ["| Configuration | Fold | Gripper (pick) | Along, end of carry (median, cm) | Along, after settle (median, cm) | "
             "Across, after settle (median \\|·\\|, cm) | Slide after release (median, cm) |", "|" + " --- |" * 7]
    picks = {"left_side": {"left": "sleeve tip", "right": "hem corner"}, "right_side": {"right": "sleeve tip", "left": "hem corner"},
             "hem_up": {"left": "strip corner", "right": "strip corner"}}
    for c, rs in rows.items():
        rs = [r for r in rs if r.get("landing")]
        for fold in fr.FOLDS:
            for g in ("left", "right"):
                v = [r["landing"][fold][g] for r in rs if fold in r["landing"] and g in r["landing"][fold]]
                if not v:
                    continue
                lines.append(f"| `{c}` | {fold} | {g} ({picks[fold][g]}) | {100 * np.median([x['carry_along_m'] for x in v]):.1f} | "
                             f"{100 * np.median([x['along_m'] for x in v]):.1f} | {100 * np.median([abs(x['across_m']) for x in v]):.1f} | "
                             f"{100 * np.median([x['slide_m'] for x in v]):.1f} |")
    return "\n".join(lines) + "\n"


def ideal_table(summary: dict) -> str:
    lines = ["| Garment / variant | Success | IoU median (min–max) | Area ratio median (max) | 1 − IoU charged to: left / right / "
             "hem line / collar (mean) |", "|" + " --- |" * 5]
    for k, s in summary.items():
        lines.append(f"| {k} | {s['success']}/{s['episodes']} | {s['iou_median']:.3f} ({s['iou_min']:.3f}–{s['iou_max']:.3f}) | "
                     f"{s['area_ratio_median']:.3f} ({s['area_ratio_max']:.3f}) | "
                     + " / ".join(f"{s['loss_mean'][e]:.3f}" for e in fr.EDGES) + " |")
    return "\n".join(lines) + "\n"


def gate_tables(rows: list[dict]) -> str:
    """Gate B's fold run: IoU loss by edge (successes and failures apart), and success by table friction and bending."""
    out = [loss_table({"Gate B fold run, successes": [r for r in rows if r["success"]],
                       "Gate B fold run, failures": [r for r in rows if not r["success"]]})]
    lines = ["| Material quantity (Gate B draws) | Quartile range | Episodes | Folds |", "| --- | --- | --- | --- |"]
    for key in ("friction_cloth_surface", "bending_rigidity", "areal_density", "poisson_ratio"):
        v = np.array([r["material"][key] for r in rows])
        q = np.quantile(v, [0, 0.25, 0.5, 0.75, 1.0])
        for i in range(4):
            sel = [r for r, x in zip(rows, v) if (q[i] <= x <= q[i + 1] if i == 3 else q[i] <= x < q[i + 1])]
            lines.append(f"| {key} | {q[i]:.4g}–{q[i + 1]:.4g} | {len(sel)} | {sum(r['success'] for r in sel)} "
                         f"({100 * sum(r['success'] for r in sel) / max(len(sel), 1):.0f}%) |")
    tl = ["| Tuck | Episodes | Folds |", "| --- | --- | --- |"]
    for t in sorted({str(r["tuck"]) for r in rows}):
        sel = [r for r in rows if str(r["tuck"]) == t]
        tl.append(f"| {t} | {len(sel)} | {sum(r['success'] for r in sel)} ({100 * sum(r['success'] for r in sel) / len(sel):.0f}%) |")
    return out[0] + "\n" + "\n".join(lines) + "\n\n" + "\n".join(tl) + "\n"


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _rgb(hexs: str) -> np.ndarray:
    return np.array([int(hexs[i:i + 2], 16) for i in (1, 3, 5)], dtype=float) / 255.0


def overlay_image(mesh, positions: np.ndarray, cfg: SceneConfig = SceneConfig()):
    """RGB image (cropped to CROP) of a state's footprint against its target rectangle, and its extent."""
    fold, target, xs, ys, rect, cell = fr._rasters(mesh, positions, cfg)
    cx = (xs >= CROP[0]) & (xs <= CROP[1])
    cy = (ys >= CROP[2]) & (ys <= CROP[3])
    f, t = fold[np.ix_(cy, cx)], target[np.ix_(cy, cx)]
    img = np.ones(f.shape + (3,)) * _rgb(SURFACE)
    img[f & t] = _rgb(INSIDE)
    img[f & ~t] = _rgb(OUTSIDE)
    img[t & ~f] = _rgb(MISSED)
    ext = (xs[cx][0] - cell / 2, xs[cx][-1] + cell / 2, ys[cy][0] - cell / 2, ys[cy][-1] + cell / 2)
    return img, ext, rect


def overlays(panels: list[tuple[str, list[tuple[int, object, np.ndarray, float]]]], path: Path, title: str) -> None:
    """panels: [(row label, [(seed, mesh, final positions, iou), ...])]; one row per configuration."""
    nr, nc = len(panels), max(len(p[1]) for p in panels)
    fig, axes = plt.subplots(nr, nc, figsize=(1.75 * nc + 0.4, 1.95 * nr + 0.9), squeeze=False)
    for i, (label, cells) in enumerate(panels):
        for j in range(nc):
            ax = axes[i][j]
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(GRID)
            if j >= len(cells):
                ax.axis("off")
                continue
            seed, mesh, pos, iou = cells[j]
            img, ext, rect = overlay_image(mesh, pos)
            ax.imshow(img, origin="lower", extent=ext, interpolation="nearest")
            ax.plot([rect.xmin, rect.xmax, rect.xmax, rect.xmin, rect.xmin], [rect.ymin, rect.ymin, rect.ymax, rect.ymax, rect.ymin],
                    color=TEXT, lw=0.8)
            ax.set_title(f"seed {seed}: IoU {iou:.2f}", fontsize=7, color=TEXT if iou >= 0.70 else "#b3261e", pad=2)
            if j == 0:
                ax.set_ylabel(textwrap.fill(label, 24), fontsize=7, color=TEXT)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (INSIDE, OUTSIDE, MISSED)]
    fig.legend(handles + [plt.Line2D([0], [0], color=TEXT, lw=0.8)],
               ["cloth inside the target", "cloth outside the target", "target left uncovered", "target rectangle [-W/4, W/4] x [0, L/2]"],
               loc="lower center", ncol=4, fontsize=7, frameon=False)
    fig.suptitle(title, fontsize=9, color=TEXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def loss_figure(rows: dict[str, list[dict]], ideal_rows: list[dict] | None, path: Path) -> None:
    names = list(rows)
    data = {c: [r for r in rows[c] if r.get("loss")] for c in names}
    if ideal_rows:
        names = ["ideal"] + names
        data["ideal"] = ideal_rows
    n = len(names)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 0.55 * n + 1.5), sharey=True, gridspec_kw={"width_ratios": [1, 1.25]})
    y = np.arange(n)[::-1]
    rng = np.random.default_rng(0)
    for yy, c in zip(y, names):
        iou = np.array([r["loss"]["iou"] for r in data[c]])
        a1.scatter(iou, yy + rng.uniform(-0.18, 0.18, iou.size), s=9, color="#257de0", alpha=0.75, linewidths=0)
        a1.text(1.005, yy, f"{int((iou >= 0.70).sum())}/{iou.size}", va="center", fontsize=7, color=MUTED)
    a1.axvline(0.70, color="#b3261e", lw=1.0, ls="--")
    a1.text(0.702, y.max() + 0.45, "spec 1: IoU ≥ 0.70", fontsize=7, color="#b3261e")
    a1.set_xlim(0.40, 1.04)
    a1.set_yticks(y)
    a1.set_yticklabels([LABEL.get(c, c) for c in names], fontsize=7.5, color=TEXT)
    a1.set_xlabel("footprint IoU with the target rectangle, per episode (count at or above 0.70 at right)", fontsize=7.5, color=TEXT)
    left = np.zeros(n)
    for e in fr.EDGES:
        v = np.array([np.mean([r["loss"]["loss"][e] for r in data[c]]) for c in names])
        a2.barh(y, v, left=left, height=0.55, color=EDGE_COLORS[e], label=EDGE_NAMES[e], edgecolor=SURFACE, linewidth=1.0)
        left += v
    for yy, tot in zip(y, left):
        a2.text(tot + 0.004, yy, f"{tot:.3f}", va="center", fontsize=7, color=MUTED)
    a2.set_xlim(0, max(left) * 1.12)
    a2.set_xlabel("mean 1 − IoU, charged to the target edge where it is lost", fontsize=7.5, color=TEXT)
    a2.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    for ax in (a1, a2):
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=7)
    fig.suptitle("Flex fold rate: where the footprint IoU is lost (seeds 1000-1049, nominal material)", fontsize=9, color=TEXT,
                 x=0.01, ha="left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


PHASE_ROWS = (("left_side:settle", "after the left side fold"), ("right_side:settle", "after the right side fold"),
              ("final_settle", "after the hem fold (final)"))


def phases_figure(seed: int, configs: list[str], run_of: dict[str, str], path: Path) -> None:
    """One start, fold by fold: one column per configuration plus the ideal kinematic fold of the same start, one row
    per fold (the state after its settle), footprints against the target rectangle."""
    mesh2k = garment(seed, "2k")
    ideal = fr.ideal_states(mesh2k, mesh2k.initial)
    cols = [("ideal", mesh2k, {"left_side:settle": ideal[0], "right_side:settle": ideal[1], "final_settle": ideal[2]})]
    for c in configs:
        cols.append((c, garment(seed, mesh_name(c)), final_state(run_of[c], c, seed)))
    panels = []
    for j, (c, mesh, st) in enumerate(cols):
        cells = []
        for ph, _ in PHASE_ROWS:
            cells.append((seed, mesh, st[ph], fr.iou_loss(mesh, st[ph], SceneConfig())["iou"]))
        panels.append((LABEL.get(c, c), cells))
    # rows = configurations in `overlays`; transpose here so the columns are configurations
    nr, nc = len(PHASE_ROWS), len(panels)
    fig, axes = plt.subplots(nr, nc, figsize=(2.3 * nc + 0.6, 2.2 * nr + 0.9), squeeze=False)
    for j, (label, cells) in enumerate(panels):
        for i, (s, mesh, pos, iou) in enumerate(cells):
            ax = axes[i][j]
            img, ext, rect = overlay_image(mesh, pos)
            ax.imshow(img, origin="lower", extent=ext, interpolation="nearest")
            ax.plot([rect.xmin, rect.xmax, rect.xmax, rect.xmin, rect.xmin], [rect.ymin, rect.ymin, rect.ymax, rect.ymax, rect.ymin],
                    color=TEXT, lw=0.8)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(GRID)
            if i == 0:
                ax.set_title(label, fontsize=7, color=TEXT, pad=3)
            if i == nr - 1:
                ax.set_xlabel(f"IoU {iou:.2f}", fontsize=7, color=TEXT if iou >= 0.70 else "#b3261e")
            if j == 0:
                ax.set_ylabel(PHASE_ROWS[i][1], fontsize=7, color=TEXT)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (INSIDE, OUTSIDE, MISSED)]
    fig.legend(handles, ["cloth inside the target", "cloth outside the target", "target left uncovered"], loc="lower center",
               ncol=3, fontsize=7, frameon=False)
    fig.suptitle(f"Seed {seed}, fold by fold (shirt's starting frame; target rectangle outlined)", fontsize=9, color=TEXT, x=0.01,
                 ha="left")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def ideal_rows_for(seeds: list[int], mesh_name_: str, cfg: SceneConfig = SceneConfig()) -> list[dict]:
    """The ideal kinematic fold of each seed's start state (wrinkles, any tuck), along the scripted fold's lines."""
    out = []
    for s in seeds:
        mesh = garment(s, mesh_name_)
        fin = fr.ideal_fold(mesh, mesh.initial)
        out.append({"seed": s, "loss": fr.iou_loss(mesh, fin, cfg), "final": fin})
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", required=True, help="comma-separated fold-rate run ids (python -m training.cloth.fold_rate run)")
    ap.add_argument("--ideal", default=None, help="the ideal-fold run id (python -m training.cloth.fold_rate ideal)")
    ap.add_argument("--reference", default=REFERENCE, help="RUN:CONFIG,... recorded runs the paired tests compare with")
    ap.add_argument("--gate-fold", default=None, help=f"Gate B's fold run to read as a record (e.g. {GATE_FOLD})")
    ap.add_argument("--seeds", default=None, help="seeds for the overlays (default: Gate B cloth fails, elliptic_margin folds)")
    ap.add_argument("--phase-seed", type=int, default=None, help="draw phases.png: this start fold by fold, per configuration")
    ap.add_argument("--phase-table", action="store_true", help="add the fold-by-fold overflow table (--phase-configs) to --table")
    ap.add_argument("--phase-configs", default="elliptic_margin,emp256_m0.5_2k,emp256_m0.5_2k_mu_mem256",
                    help="the configurations phases.png and the fold-by-fold table show (those among --runs)")
    ap.add_argument("--processes", type=sweep.process_count, default=sweep.PROCESSES)
    ap.add_argument("--table", default=None)
    args = ap.parse_args(argv)

    rows: dict[str, list[dict]] = {}
    run_of: dict[str, str] = {}
    for run_id in args.runs.split(","):
        for c in sorted({r["config"] for r in episodes(run_id)}):
            rows[c] = analyse(run_id, c)
            run_of[c] = run_id
    order = [c for c in ORDER if c in rows] + [c for c in rows if c not in ORDER]
    rows = {c: rows[c] for c in order}
    ref = {}
    for item in args.reference.split(","):
        run_id, c = item.split(":")
        ref[c] = episodes(run_id, c)
    text = ["## Success and failing conditions\n", success_table(rows, ref), "\n## Where the IoU is lost\n", loss_table(rows),
            "\n## Landing\n", landing_table(rows)]
    if args.phase_table:
        prow = {c: phase_overflow(run_of[c], c) for c in args.phase_configs.split(",") if c in run_of}
        text += ["\n## Fold by fold\n", phase_table(prow)]
    seeds_all = sorted(r["seed"] for r in next(iter(rows.values())))
    ideal2k = ideal_rows_for(seeds_all, "2k")
    text += ["\n## Ideal kinematic fold of each start state (2,000-vertex garment), IoU loss\n",
             loss_table({"ideal (start state, lines)": ideal2k})]
    if args.ideal:
        summ = json.loads((run_dir(args.ideal) / "summary.json").read_text())["summary"]
        text += ["\n## Ideal kinematic folds (run " + args.ideal + ")\n", ideal_table(summ)]
    if args.gate_fold:
        text += ["\n## Gate B's fold run (" + args.gate_fold + ", read as a record)\n", gate_tables(gate_losses(args.gate_fold, args.processes))]
    out = "\n".join(text)
    print(out)
    if args.table:
        Path(args.table).write_text(out)

    loss_figure(rows, ideal2k, OUT / "iou-loss.png")
    if args.seeds:
        seeds = [int(s) for s in args.seeds.split(",")]
    else:
        em = {r["seed"]: r["success"] for r in rows.get("elliptic_margin", [])}
        seeds = [r["seed"] for r in rows.get("emp256_m0.5_2k", []) if not r["success"] and em.get(r["seed"])][:6]
    panels = []
    ideal_by_seed = {r["seed"]: r for r in ideal2k}
    panels.append((LABEL["ideal"], [(s, garment(s, "2k"), ideal_by_seed[s]["final"], ideal_by_seed[s]["loss"]["iou"]) for s in seeds]))
    for c in rows:
        cells = []
        for s in seeds:
            st = final_state(run_of[c], c, s)
            mesh = garment(s, mesh_name(c))
            r = next(x for x in rows[c] if x["seed"] == s)
            cells.append((s, mesh, st["final_settle"], r["metric"]["iou"]))
        panels.append((LABEL.get(c, c), cells))
    overlays(panels, OUT / "overlays.png", "Final footprints in the shirt's starting frame (rows: configuration; columns: start)")
    if args.phase_seed is not None:
        phases_figure(args.phase_seed, [c for c in args.phase_configs.split(",") if c in rows], run_of, OUT / "phases.png")
    print(f"wrote {OUT / 'overlays.png'} and {OUT / 'iou-loss.png'}" + (f" and {OUT / 'phases.png'}" if args.phase_seed else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
