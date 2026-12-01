"""Generate experiments/heldout_seeds.json. Run once at setup; the output is frozen.

The seed space is split in two:
  training range  [0, 2_000_000_000)          expert tuning, data generation, DAgger
  reserved range  [2_000_000_000, 2**31 - 1)  every evaluation and gate set below

Sets never overlap. S1 is the first 50 seeds of S2, so Simulo (S1) and
native (S2) results are paired on those 50 seeds. Design comparisons
(sensor choice, ablations, model selection) use `validation`, never S1/S2/T2;
nothing is trained or tuned on any reserved-range set.

Re-running this script must reproduce the committed file byte for byte;
experiments/test_heldout_seeds.py checks that.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

TRAIN_LO, TRAIN_HI = 0, 2_000_000_000
RESERVED_LO, RESERVED_HI = 2_000_000_000, 2**31 - 1

# name -> (count, purpose)
SETS: dict[str, tuple[int, str]] = {
    "S2": (500, "Gate S2: native headless Tier-1 fold, held out. S1 = first 50."),
    "T2": (50, "Gate T2: crumpled start in Simulo, held out."),
    "validation": (500, "Design comparisons: sensor paired study, ablations, model selection other than the S2 ship choice."),
    "gateB_stability": (2000, "Gate B stability episodes."),
    "gateB_parity": (50, "Gate B Simulo vs headless parity episodes."),
    "gateC_grasps": (500, "Gate C randomized grasps."),
    "benchmark": (5, "Fixed media benchmark rendered at every checkpoint (section 10)."),
}


def build() -> dict:
    rng = random.Random("bimanual-fold heldout seeds v1")
    total = sum(n for n, _ in SETS.values())
    pool = rng.sample(range(RESERVED_LO, RESERVED_HI), total)
    out: dict = {
        "version": 1,
        "frozen": "2026-12-01",
        "training_range": [TRAIN_LO, TRAIN_HI],
        "reserved_range": [RESERVED_LO, RESERVED_HI],
        "note": "Frozen at setup (decision 001). Never train, tune the expert or run DAgger on reserved-range seeds.",
        "sets": {},
    }
    i = 0
    for name, (n, purpose) in SETS.items():
        out["sets"][name] = {"purpose": purpose, "seeds": pool[i : i + n]}
        i += n
    out["sets"]["S1"] = {
        "purpose": "Gate S1: Simulo Tier-1 fold, held out. The first 50 seeds of S2.",
        "seeds": out["sets"]["S2"]["seeds"][:50],
    }
    return out


def render() -> str:
    return json.dumps(build(), indent=1) + "\n"


if __name__ == "__main__":
    Path(__file__).with_name("heldout_seeds.json").write_text(render())
