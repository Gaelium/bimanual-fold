"""Figure: Gate A zone frontier per grasp policy (placement study 3.8, decision 007 option (1)).

Reads runs/<run_id>/frontier.json (python -m training.studies.placement.frontier;
the checkout's runs/, then ../bimanual-fold-raw/runs/);
writes docs/studies/placement/frontier.png. One panel per grasp policy, least
tilted first. Each cell is a symmetric Tier-1 zone, position +-d (x and y) by
yaw +-theta, for youth XS at x0.9-1.1. Cell shade = Gate A's worst item at the
best placement the search found (the worse of the worst fold keypoint and
hem2, the hem fold with both arms at once), on the eroded reach maps the pass
rule uses, with both numbers printed to one decimal as in the report's 3.8 tables (a
miss that would round to 100.0% prints as 99.9%). PASS cells (every keypoint and hem2 on 100% of the 375 samples) carry
the word PASS and a dark outline: the frontier. Dashed boxes mark the cells
verified with exact IK: by the frontier run itself, and by later exact-IK runs
on the same frontier run (python -m training.studies.placement.frontier
--verify-cells; found in the registry, or given with --ik).

    python figures/placement_frontier.py [--run RUN_ID | --json PATH] [--ik RUN_ID_OR_PATH ...] [--out PNG]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figures._placement_common import OUT_DIR, REPO_ROOT, TEXT, TEXT2, run_dir  # noqa: E402

SLUG = "-A-placement-frontier"
IK_SLUG = "-A-placement-frontier-ik"
TITLES = {
    "top_down": "top_down (Gate A's wording)",
    "from_above_60": "from_above_60 (pinches to 60°)",
    "from_above": "from_above (pinches to 45°)",
    "with_scoop": "with_scoop (+ 30° scoop)",
}


def latest_run() -> str:
    ids = [json.loads(line)["run_id"] for line in (REPO_ROOT / "experiments" / "registry.jsonl").read_text().splitlines() if line.strip()]
    ids = [i for i in ids if i.endswith(SLUG)]
    if not ids:
        raise SystemExit("no frontier run in experiments/registry.jsonl: run python -m training.studies.placement.frontier")
    return ids[-1]


def load(args) -> dict:
    if args.json:
        return json.loads(Path(args.json).read_text())
    rid = args.run or latest_run()
    p = run_dir(rid) / "frontier.json"  # the checkout's runs/, then ../bimanual-fold-raw/runs/
    if not p.exists():
        raise SystemExit(f"{p} not found: re-run python -m training.studies.placement.frontier to regenerate the raw logs")
    return json.loads(p.read_text())


def ik_runs_for(rid: str) -> list[str]:
    """Registry ids of the exact-IK runs (--verify-cells) on frontier run `rid`, oldest first."""
    out = []
    for line in (REPO_ROOT / "experiments" / "registry.jsonl").read_text().splitlines():
        if line.strip():
            j = json.loads(line)
            if j["run_id"].endswith(IK_SLUG) and j.get("config", {}).get("source_run") == rid:
                out.append(j["run_id"])
    return out


def load_ik(ref: str) -> dict:
    p = Path(ref)
    if not p.exists():
        p = run_dir(ref) / "frontier_ik.json"
    if not p.exists():
        raise SystemExit(f"{p} not found: re-run "
                         "python -m training.studies.placement.frontier --verify-cells")
    return json.loads(p.read_text())


def merge_verified(doc: dict, ik_docs: list[dict]) -> dict:
    """{(policy, d_m, theta_deg): verified row}: the frontier run's own exact-IK rows, then those of later exact-IK runs
    on the same frontier run (a later row replaces an earlier one for the same cell)."""
    v = {(x["policy"], float(x["cell"][0]), float(x["cell"][1])): x for x in doc.get("verified", [])}
    for ik in ik_docs:
        if ik.get("source_run") != doc.get("run_id"):
            raise SystemExit(f"exact-IK run {ik.get('run_id')} is on frontier run {ik.get('source_run')}, not {doc.get('run_id')}")
        v |= {(x["policy"], float(x["cell"][0]), float(x["cell"][1])): x for x in ik["verified"]}
    return v


def outline_segments(ok: np.ndarray) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Edges between passing cells (ok[i_theta, j_d]) and failing cells or the grid border, in cell coordinates."""
    nt, nd = ok.shape
    segs = []
    for i in range(nt):
        for j in range(nd):
            if not ok[i, j]:
                continue
            for di, dj, a, b in ((1, 0, (j - 0.5, i + 0.5), (j + 0.5, i + 0.5)), (-1, 0, (j - 0.5, i - 0.5), (j + 0.5, i - 0.5)),
                                 (0, 1, (j + 0.5, i - 0.5), (j + 0.5, i + 0.5)), (0, -1, (j - 0.5, i - 0.5), (j - 0.5, i + 0.5))):
                ii, jj = i + di, j + dj
                if not (0 <= ii < nt and 0 <= jj < nd) or not ok[ii, jj]:
                    segs.append((a, b))
    return segs


def pct(x: float) -> str:
    """Percentage with one decimal, as in the report's 3.8 tables; 100.0% only when every sample is covered."""
    if x >= 1.0:
        return "100.0%"
    return f"{min(round(x * 100, 1), 99.9):.1f}%"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--json", help="a frontier.json (instead of runs/<run>/frontier.json)")
    ap.add_argument("--ik", nargs="*", help="exact-IK runs on this frontier run (run ids or frontier_ik.json paths); "
                                           "default: every one in the registry (none with --json)")
    ap.add_argument("--out", help="output PNG (default docs/studies/placement/frontier.png)")
    args = ap.parse_args(argv)
    doc = load(args)
    ik_refs = args.ik if args.ik is not None else ([] if args.json else ik_runs_for(doc["run_id"]))
    ik_docs = [load_ik(r) for r in ik_refs]
    D = [float(x) for x in doc["grid"]["d_m"]]
    T = [float(x) for x in doc["grid"]["theta_deg"]]
    pols = list(doc["policies"])
    cells = {(r["policy"], float(r["d_m"]), float(r["theta_deg"])): r for r in doc["cells"]}
    verified = merge_verified(doc, ik_docs)
    fig, axes = plt.subplots(1, len(pols), figsize=(4.1 * len(pols), 4.6), constrained_layout=True, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, p in zip(axes, pols):
        val = np.zeros((len(T), len(D)))
        ok = np.zeros((len(T), len(D)), bool)
        for i, t in enumerate(T):
            for j, d in enumerate(D):
                r = cells[(p, d, t)]
                val[i, j] = min(r["eroded"]["keypoints_worst"], r["eroded"]["hem2"])
                ok[i, j] = r["pass"]
        ax.imshow(val, cmap="Blues", vmin=0, vmax=1, origin="lower", aspect="auto")
        for i, t in enumerate(T):
            for j, d in enumerate(D):
                r = cells[(p, d, t)]
                dark = val[i, j] > 0.6
                col = "white" if dark else TEXT
                head = "PASS" if ok[i, j] else "fail"
                ax.text(j, i + 0.2, head, ha="center", va="center", fontsize=8.5, color=col,
                        fontweight="bold" if ok[i, j] else "normal")
                ax.text(j, i - 0.17, f"kp {pct(r['eroded']['keypoints_worst'])}\nhem2 {pct(r['eroded']['hem2'])}",
                        ha="center", va="center", fontsize=6.8, color=col, linespacing=1.1)
                v = verified.get((p, d, t))
                if v is not None:
                    ax.add_patch(plt.Rectangle((j - 0.46, i - 0.46), 0.92, 0.92, fill=False, lw=2.0, ls="--", color=TEXT))
                    ax.text(j + 0.44, i - 0.44, "IK pass" if v["gate_a_pass"] else "IK fail", ha="right", va="bottom",
                            fontsize=6.3, color=col)
        for a, b in outline_segments(ok):
            ax.plot([a[0], b[0]], [a[1], b[1]], color=TEXT, lw=2.4, solid_capstyle="projecting")
        ax.set_xticks(range(len(D)), [f"±{d * 100:g}" for d in D], fontsize=8, color=TEXT2)
        ax.set_yticks(range(len(T)), [f"±{t:g}°" for t in T], fontsize=8, color=TEXT2)
        ax.set_xlabel("position range d (cm, x and y)", fontsize=8, color=TEXT2)
        ax.set_title(TITLES.get(p, p), fontsize=9.5, color=TEXT)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("yaw range θ", fontsize=8, color=TEXT2)
    rid = doc.get("run_id") or "unrecorded run"
    if ik_docs:
        rid += " (exact IK also " + ", ".join(d.get("run_id") or "unrecorded run" for d in ik_docs) + ")"
    fig.suptitle(f"Gate A reachability by Tier-1 zone, youth XS ×0.9–1.1 (spec 1's original zone is ±8 cm, ±20°; decision 020 froze ±2 cm, ±7.5°)\n"
                 f"worst fold keypoint and hem fold with both arms (hem2) at the best placement found, eroded reach maps; "
                 f"outlined = PASS (the frontier); dashed = checked with exact IK\n{rid}", fontsize=9.5, color=TEXT)
    out = Path(args.out) if args.out else OUT_DIR / "frontier.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
