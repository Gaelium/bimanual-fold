"""The base part: the upstream AM-ARM200 gripper body (Apache-2.0) cut below its fixed finger.

The stock body (`OB_F_J7_Gripper.stp`, upstream commit 5b03af1, copied to
`hardware/gripper/upstream/`) is the servo cradle and the wrist-roll horn
interface. The new gripper keeps it below z = BASE_CUT_Z in F and removes the
fixed fin above, so the servo, the wrist mount and the horn sit exactly where
the stock arm has them.

Registration (measured): the STEP is placed in F by the rotation x_F = -x_STEP,
z_F = -y_STEP and the translation below, found by an axis-permutation search
plus nearest-neighbour fit against the arm's committed `left_Fixed_Jaw.STL`
(median STL-to-STEP distance 0.04 mm).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from build123d import Box, Cylinder, Location, Plane, Pos, Solid, import_step

from . import params as P

UPSTREAM_DIR = Path(__file__).resolve().parents[1] / "upstream"
BODY_STEP = UPSTREAM_DIR / "OB_F_J7_Gripper.stp"
STEP_TO_F = Plane(origin=(-17.7203, 50.5748, -223.0102), x_dir=(-1, 0, 0), z_dir=(0, -1, 0))

# Deck screws: M3x12 from the deck top into 2.6 mm pilot holes (machine screws, thread-forming) in the body's solid fin base.
# Positions chosen inside the solid (tests/test_gripper_cad.py checks every pilot is surrounded by material).
DECK_SCREWS_XY = ((-31.0, -9.0), (-31.0, 9.0), (-20.0, -6.0))  # y = 0 at x = -20 breaks into a body channel 8 mm down
PILOT_D = 2.6
PILOT_DEPTH = 9.0


@lru_cache(maxsize=1)
def stock_body() -> Solid:
    """The whole upstream body in F (mm)."""
    return import_step(str(BODY_STEP)).moved(Location(STEP_TO_F))


@lru_cache(maxsize=1)
def base() -> Solid:
    """Upstream body below the cut, with the deck screws' pilot holes."""
    body = stock_body()
    keep = Pos(0, 0, P.BASE_CUT_Z - 100.0) * Box(300, 300, 200)
    part = body & keep
    for x, y in DECK_SCREWS_XY:
        part = part - Pos(x, y, P.BASE_CUT_Z - PILOT_DEPTH / 2 + 0.01) * Cylinder(PILOT_D / 2, PILOT_DEPTH + 0.02)
    return part
