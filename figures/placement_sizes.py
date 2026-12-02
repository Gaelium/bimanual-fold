"""Figure: best worst-case coverage per size, zone and grasp policy (placement study, decision 007).

Reads runs/<run_id>/result.json (the base-pose search on the reach maps, before
exact verification); writes docs/studies/placement/sizes.png. Rows: the size
candidates on spec 1's original Tier-1 zone (+-8 cm, +-20 deg; decision 020
replaced it), then hypothetical rows (the smallest
candidate scaled down; smaller zones; labelled "(hypothetical)", below the
line). Columns: grasp policies. Panels: the
worst-covered of the ten fold keypoints; the hem fold done either way
(hem_any); the worst of the four core side-fold pairs. Value = fraction of the
375 zone samples covered at that row's best placement.

    python figures/placement_sizes.py [--run RUN_ID]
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
from figures._placement_common import OUT_DIR, TEXT, TEXT2, run_dir  # noqa: E402

POL = ("top_down", "from_above", "with_scoop")
# The run that searched every size candidate (on spec 1's original zone). Decision 020 fixed the size, and the study's
# later runs search youth XS only, so this figure keeps reading that run by default.
SIZES_RUN = "20261201-233049-A-arm-placement"
PANELS = (("keypoints_worst_map", "Worst fold keypoint"), ("hem_any", "Hem fold (both arms or relay)"),
          ("core_side_pairs_worst_map", "Worst core side-fold pair"))


def value(r: dict, key: str) -> float:
    return r["coverage_map"]["hem_any"] if key == "hem_any" else r[key]


def hypothetical_label(h: str) -> str:
    """'shirt scaled x0.5 (not a real garment)' -> 'youth XS ×0.5 (hypothetical)'; zones likewise, with ± and °."""
    core = h.split(" (")[0].replace("shirt scaled x", "youth XS ×").replace("Tier-1 zone", "youth XS, zone")
    return core.replace("+-", "±").replace(" deg", "°") + " (hypothetical)"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=SIZES_RUN)
    args = ap.parse_args(argv)
    res = json.loads((run_dir(args.run) / "result.json").read_text())
    rows: list[tuple[str, list[dict]]] = []
    for s in res["sizes"]:
        rows.append((s, [r for r in res["search"] if r["size"] == s]))
    for r0 in res["comparisons"]:
        if r0["default_orientation"] or r0["policy"] != "top_down":
            continue
        label = hypothetical_label(r0["hypothetical"])
        rows.append((label, [r for r in res["comparisons"] if r["hypothetical"] == r0["hypothetical"] and not r["default_orientation"]]))
    n_real = len(res["sizes"])
    fig, axes = plt.subplots(1, 3, figsize=(15, 0.42 * len(rows) + 2.0), constrained_layout=True, sharey=True)
    for ax, (key, title) in zip(axes, PANELS):
        m = np.array([[value(next(r for r in rs if r["policy"] == p), key) for p in POL] for _, rs in rows])
        ax.imshow(m, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i in range(len(rows)):
            for j in range(len(POL)):
                ax.text(j, i, f"{m[i, j] * 100:.0f}%", ha="center", va="center", fontsize=8,
                        color="white" if m[i, j] > 0.6 else TEXT)
        ax.axhline(n_real - 0.5, color=TEXT, lw=1.2)
        ax.set_xticks(range(len(POL)), POL, fontsize=8, color=TEXT2)
        ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8, color=TEXT2)
        ax.set_title(title, fontsize=10, color=TEXT)
    fig.suptitle("Best placement per row and grasp policy: share of the 375 Tier-1 samples covered (reach maps)", fontsize=11, color=TEXT)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "sizes.png"
    fig.savefig(out, dpi=110)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
