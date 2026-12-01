"""The held-out seed file is frozen: it must match its generator and keep its invariants."""

import hashlib
import json
from pathlib import Path

from make_heldout_seeds import RESERVED_HI, RESERVED_LO, render

HERE = Path(__file__).parent

# Frozen at setup (decision 001). Changing this needs a new decision record.
FROZEN_SHA256 = "82d9a877d57927db44be848da2cd1cbb02c1f4e625750426b036be315c36f70c"


def test_file_matches_generator() -> None:
    assert (HERE / "heldout_seeds.json").read_text() == render()


def test_sets_disjoint_and_reserved() -> None:
    data = json.loads((HERE / "heldout_seeds.json").read_text())
    sets = {k: v["seeds"] for k, v in data["sets"].items() if k != "S1"}
    seen: set[int] = set()
    for seeds in sets.values():
        assert len(seeds) == len(set(seeds))
        assert all(RESERVED_LO <= s < RESERVED_HI for s in seeds)
        assert not (seen & set(seeds))
        seen |= set(seeds)
    assert data["sets"]["S1"]["seeds"] == data["sets"]["S2"]["seeds"][:50]
    assert len(data["sets"]["S2"]["seeds"]) == 500
    assert len(data["sets"]["T2"]["seeds"]) == 50


def test_file_is_frozen() -> None:
    assert hashlib.sha256((HERE / "heldout_seeds.json").read_bytes()).hexdigest() == FROZEN_SHA256
