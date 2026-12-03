"""Material priors the flex scene uses: a snapshot of decision 026's cotton-jersey priors.

Decision 026 (cloth material priors, PR #9) is on `main` since a7f25dd; its
file is `models/cloth/material_priors.json`. The nominal values and ranges
below are copied from that file, rounded to four significant figures. They
are priors from fetched sources (decision 026 cites every one); none is a
measurement of Connor's shirts. `check_against_material_priors()` compares
this snapshot with the file, so a later change shows up as a failing test
rather than a silent drift.

History. Decision 028's runs used a snapshot of PR #9 at bcb88c9, while it
was in review. PR #9 then moved the nominal thickness from 0.919 mm to
0.8345 mm (its commit b97d5af, the Sitotaw 95/5 row); nothing else in this
snapshot changed. What that touches:
- the flex's shell thickness: nothing. In `elastic2d="bend"` it is a free
  knob (decision 026: only young * t^3 matters, and young is derived from B
  at that thickness). The scene keeps `MUJOCO_SHELL_THICKNESS_M`, the 0.919 mm
  every recorded run compiled, so every candidate's model is unchanged. At
  0.8345 mm the same bending would need young = 100.3 kPa instead of 75.1 kPa,
  and the MJCF's printed young would move `flex_bending` by up to 2.7e-6 of
  its largest entry: no physical change, but enough to flip individual seeds,
  as the Poisson controls show (study section 2.5);
- the layering threshold (`training/cloth/layering.py`): one nominal fabric
  thickness, now 0.8345 mm. Every recorded run measured at 0.919 mm.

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
SOURCE = "decision 026 (models/cloth/material_priors.json, PR #9 merged at a7f25dd)"

# name: (nominal, (low, high), sampling) -- SI units
PRIORS: dict[str, tuple[float, tuple[float, float], str]] = {
    "areal_density": (0.18, (0.1225, 0.234), "uniform"),  # kg/m^2
    "thickness": (8.345e-4, (4.347e-4, 1.226e-3), "uniform"),  # m (0.919 mm in PR #9 at bcb88c9)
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


# MuJoCo's shell thickness for the flex (`<elasticity thickness>`). A free knob in elastic2d="bend" (module docstring):
# decision 026's draft nominal fabric thickness (PR #9 at bcb88c9), the value every recorded run of decision 028 compiled.
# It is not the fabric's nominal thickness (nominal("thickness")), which the layering threshold uses.
MUJOCO_SHELL_THICKNESS_M = 9.19e-4

# young at the nominal bending rigidity and Poisson ratio, for the shell thickness above (75.1 kPa)
NOMINAL_YOUNG = young_from_bending(nominal("bending_rigidity"), MUJOCO_SHELL_THICKNESS_M, nominal("poisson_ratio"))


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
