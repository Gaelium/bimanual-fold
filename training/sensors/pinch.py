"""Force balance of a force-limited parallel-jaw squeeze on compliant pads.

Model (a Winkler foundation; a stated simplification). Each pad is a bed of
independent springs of stiffness k = E / h per unit area (E from Gent's
relation for the C3 pad, h its thickness), and the two pads act in series,
k_eff = 1 / (1/k_upper + 1/k_lower). The cloth in a cell is a rigid spacer of
height s = layers x t_c, where t_c is one layer's thickness under the pinch
(`EpisodeParams.compressed_layer_mm`). G is the jaw opening between the pad
faces at rest thickness (G = 0: unloaded faces just touch; G < 0: the pads
press into each other). The jaws stop where the pads carry the grip force F:

    sum over cells of k_eff a (s_c - G)_+ = F,

which has one solution G because the left side falls monotonically in G. Cells
with no cloth press too while G < 0. If the backend holds the jaws at an
opening G_b larger than that (a position-limited stop), G = G_b and the pads
carry less than F.

Consequence used in decision 033: with the cloth covering the whole pad, the
pads' indentation is F / (k A) whatever the number of layers, so a sensor that
reads only the pad's normal indentation learns about the layer count only
where the cloth covers part of the pad; the opening G carries it instead.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from training.sensors.state import LayerProfile


@dataclass(frozen=True)
class Pinch:
    gap_mm: float                 # G, the jaw opening between the pad faces at rest thickness
    force_N: float                # total force the pads carry
    cell_force_N: np.ndarray      # per cell, same shape as the profile's counts
    stack_mm: np.ndarray          # cloth stack height per cell
    position_limited: bool

    def indentation_mm(self, k_pad: float, cell_area_mm2: float) -> np.ndarray:
        """Indentation of one pad (stiffness per area k_pad, N/mm^3) per cell."""
        return self.cell_force_N / (k_pad * cell_area_mm2)


def series(k_upper: float, k_lower: float) -> float:
    return 1.0 / (1.0 / k_upper + 1.0 / k_lower)


def settle(profile: LayerProfile, layer_mm: float, k_upper: float, k_lower: float, force_N: float,
           jaw_opening_mm: float | None = None) -> Pinch:
    """Solve the force balance exactly (piecewise linear in G; at most strips x cells pieces)."""
    if not (layer_mm > 0 and k_upper > 0 and k_lower > 0 and force_N > 0):
        raise ValueError("layer thickness, stiffnesses and force must be positive")
    a = profile.cell_area_mm2
    ka = series(k_upper, k_lower) * a                     # N/mm per cell
    stack = profile.counts.astype(float) * layer_mm
    s = np.sort(stack.ravel())[::-1]
    csum = np.cumsum(s)
    n = s.size
    gap = None
    for m in range(1, n + 1):
        g = (csum[m - 1] - force_N / ka) / m
        if m == n or g >= s[m]:
            gap = float(g)
            break
    assert gap is not None
    limited = jaw_opening_mm is not None and jaw_opening_mm > gap
    if limited:
        gap = float(jaw_opening_mm)
    cell_force = ka * np.clip(stack - gap, 0.0, None)
    return Pinch(gap_mm=gap, force_N=float(cell_force.sum()), cell_force_N=cell_force, stack_mm=stack,
                 position_limited=bool(limited))
