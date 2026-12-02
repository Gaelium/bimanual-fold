"""Figure: best worst-case coverage per size candidate and grasp policy (placement study, decision 007).

Reads runs/<run_id>/result.json (the leximin search on the reach maps, before
exact verification); writes docs/studies/placement/sizes.png. Left: Gate A's items
(10 keypoints + the two-arm hem fold); right: every item (adds each fold's
pick/place pairs). Value = fraction of the 375 zone samples on which the
worst-covered item is reached, at that size's best placement.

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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    args = ap.parse_args(argv)
    res = json.loads((run_dir(args.run) / "result.json").read_text())
    sizes = list(res["sizes"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)
    for ax, key, title in zip(axes, ("gate_a_worst_map", "all_worst_map"), ("Gate A items: worst coverage", "All fold items: worst coverage")):
        m = np.array([[next(r[key] for r in res["search"] if r["size"] == s and r["policy"] == p) for p in POL] for s in sizes])
        ax.imshow(m, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i in range(len(sizes)):
            for j in range(len(POL)):
                ax.text(j, i, f"{m[i, j] * 100:.0f}%", ha="center", va="center", fontsize=8,
                        color="white" if m[i, j] > 0.6 else TEXT)
        ax.set_xticks(range(len(POL)), POL, fontsize=8, color=TEXT2)
        ax.set_yticks(range(len(sizes)), sizes, fontsize=8, color=TEXT2)
        ax.set_title(title, fontsize=10, color=TEXT)
    fig.suptitle("Best placement per size and grasp policy (reach maps, 375 Tier-1 samples)", fontsize=11, color=TEXT)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "sizes.png"
    fig.savefig(out, dpi=110)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
