"""Material priors the flex scene uses: a snapshot of decision 026's cotton-jersey priors.

Decision 026 (cloth material priors) is PR #9, still open when this was
written; its file `models/cloth/material_priors.json` is not on `main`. The
nominal values and ranges below are copied from that file at commit
bcb88c9 of branch `studies/cloth-material-priors` (PR #9), rounded to four
significant figures. They are priors from fetched sources (decision 026
cites every one); none is a measurement of Connor's shirts.

`check_against_material_priors()` compares this snapshot with
`models/cloth/material_priors.json` once that file is on the branch, so a
change in review shows up as a failing test rather than a silent drift.

The MuJoCo mapping is decision 026's: in `elastic2d="bend"` only young * t^3
matters, and young = 2 (1 + nu) B / (k t^3) with k = 1/8 for smooth bends
inside a near-equilateral mesh (decision 026, `k_interior.equilateral_any_direction`).
Damping has no physical prior (decision 026: UNVERIFIED); the sweep treats it
as a simulator knob.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MATERIAL_PRIORS_PATH = REPO_ROOT / "models" / "cloth" / "material_priors.json"
SOURCE = "decision 026 (PR #9, branch studies/cloth-material-priors at bcb88c9; not on main when copied)"

# name: (nominal, (low, high), sampling) -- SI units
PRIORS: dict[str, tuple[float, tuple[float, float], str]] = {
    "areal_density": (0.18, (0.1225, 0.234), "uniform"),  # kg/m^2
    "thickness": (9.19e-4, (4.347e-4, 1.226e-3), "uniform"),  # m
    "bending_rigidity": (2.513e-6, (4.531e-7, 1.268e-5), "log-uniform"),  # N m
    "poisson_ratio": (0.45, (0.315, 0.49), "uniform"),
    "friction_cloth_surface": (0.4557, (0.2369, 0.884), "log-uniform"),
    "friction_cloth_cloth": (0.404, (0.2687, 0.5252), "uniform"),
}

# decision 026: interior bending factor of MuJoCo 3.7.0's operator on a near-equilateral mesh
K_INTERIOR = 0.125


def nominal(name: str) -> float:
    return PRIORS[name][0]


def prior_range(name: str) -> tuple[float, float]:
    return PRIORS[name][1]


def young_from_bending(bending_rigidity: float, thickness: float, poisson: float, k: float = K_INTERIOR) -> float:
    """young = 2 (1 + nu) B / (k t^3) (decision 026's MuJoCo flex mapping)."""
    if not (bending_rigidity > 0 and thickness > 0 and 0 <= poisson < 0.5 and k > 0):
        raise ValueError("bad bending mapping inputs")
    return 2.0 * (1.0 + poisson) * bending_rigidity / (k * thickness**3)


def bending_from_young(young: float, thickness: float, poisson: float, k: float = K_INTERIOR) -> float:
    return young * k * thickness**3 / (2.0 * (1.0 + poisson))


NOMINAL_YOUNG = young_from_bending(nominal("bending_rigidity"), nominal("thickness"), nominal("poisson_ratio"))


def check_against_material_priors(path: Path = MATERIAL_PRIORS_PATH, rtol: float = 1e-3) -> list[str]:
    """Differences between this snapshot and decision 026's file (empty list: they agree). Missing file: []."""
    if not path.exists():
        return []
    data = json.loads(path.read_text())["parameters"]
    out = []
    for name, (nom, (lo, hi), sampling) in PRIORS.items():
        p = data[name]
        for label, mine, theirs in (("value", nom, p["value"]), ("low", lo, p["range"][0]), ("high", hi, p["range"][1])):
            if abs(mine - theirs) > rtol * abs(theirs):
                out.append(f"{name} {label}: snapshot {mine} vs {path.name} {theirs}")
        if sampling != p["sampling"]:
            out.append(f"{name} sampling: snapshot {sampling} vs {path.name} {p['sampling']}")
    return out
