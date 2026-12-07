"""The cloth jaw's grasp volume (decision 031's gripper), measured on its CAD export, and the attachment test.

Spec 6: "On close, vertices inside the real jaw volume (from Phase C) attach to the jaw; geometry decides which
layers are caught; release detaches." Decision 028's floating grippers use the stock jaw's volume
(training/cloth/grasp.py: a prior box 10 mm deep behind the stock fingertip plane). The full-arm executor uses the
cloth jaw's own: the region the closed jaw pinches, between the lower finger's grip plane and the upper finger's
facing surfaces, measured on the exported STLs (hardware/gripper/stl, frame F of the arm's Fixed_Jaw, mm, moving parts
drawn at gap 0):

- x (closing axis): from the lower grip plane (x = GRIP_X = -10 mm, the lower finger and its flush pad) to the upper
  finger's facing surface at the opening the jaw has when it starts to close (48 mm open: x = +38 mm). Cloth in that
  gap is swept onto the lower finger as the upper finger closes (`gather`).
- z (approach axis): where the upper finger faces the lower grip plane within its 0.5 mm proud pad: from the lowest
  edge of the upper finger's front face (z = 84.5 mm; its pad covers 87.15-100.85 mm and the bare face 0.5 mm behind
  the pad plane the rest) to the tips (z = 104 mm, where both faces end).
- y: the faces' common width, +-12 mm.

A vertex is caught when its position in F lies in that box at the close. With the lower fingertip on the table, the
box reaches from the table up 19.5 mm (top-down) and catches every layer under the jaw; held higher, only the layers
above the tips (`tests/test_executor_jaw.py`). Nothing here reads the cloth's material or backend.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from hardware.gripper import model as M
from hardware.gripper.cad import params as P

LOWER_TIP_F = M.TIP_POINT_F_M  # the lower finger's outer tip edge in F (m): the point the executor puts on the table


@dataclass(frozen=True)
class ClothJaw:
    """The closed-jaw region in F (m); the closing-axis extent depends on the opening."""

    grip_x: float
    half_y: float
    z_lo: float
    z_hi: float
    aperture: float  # the open gap (q = 0)

    def volume(self, gap: float) -> tuple[np.ndarray, np.ndarray]:
        """(lo, hi) of the box in F for a jaw `gap` m open."""
        g = float(np.clip(gap, 0.0, self.aperture))
        return (np.array([self.grip_x, -self.half_y, self.z_lo]), np.array([self.grip_x + g, self.half_y, self.z_hi]))

    def contains(self, local: np.ndarray, gap: float) -> np.ndarray:
        lo, hi = self.volume(gap)
        loc = np.asarray(local, dtype=float).reshape(-1, 3)
        return np.all((loc >= lo) & (loc <= hi), axis=1)

    def gap_of(self, q_slide: float) -> float:
        """The opening of a jaw whose slide is at closing travel q (m; 0 = fully open)."""
        return float(np.clip(self.aperture - q_slide, 0.0, self.aperture))

    def to_dict(self) -> dict:
        return {"grip_x_m": self.grip_x, "half_y_m": self.half_y, "z_m": [self.z_lo, self.z_hi], "aperture_m": self.aperture,
                "frame": "F (<side>_Fixed_Jaw)", "source": "hardware/gripper/stl (training.executor.jaw.cloth_jaw)"}


@lru_cache(maxsize=1)
def cloth_jaw() -> ClothJaw:
    """The volume measured on the exported STLs (module docstring)."""
    from hardware.gripper import checks as C

    upper_pad, _ = C._plane_facets("upper_pad", P.GRIP_X, -1)
    upper_face, _ = C._plane_facets("upper_finger", P.GRIP_X + P.UPPER_PAD_PROUD, -1)
    lower = [C._plane_facets(n, P.GRIP_X, +1)[0] for n in ("lower_finger", "lower_pad")]
    lower = np.concatenate([t for t in lower if len(t)])
    upper = np.concatenate([t for t in (upper_pad, upper_face) if len(t)])
    if not len(upper) or not len(lower):
        raise RuntimeError("the exported fingers have no grip faces where params.py puts them")
    z_lo = max(float(upper[:, :, 2].min()), float(lower[:, :, 2].min()))
    z_hi = min(float(upper[:, :, 2].max()), float(lower[:, :, 2].max()))
    y_lo = max(float(upper[:, :, 1].min()), float(lower[:, :, 1].min()))
    y_hi = min(float(upper[:, :, 1].max()), float(lower[:, :, 1].max()))
    half_y = min(-y_lo, y_hi)
    return ClothJaw(P.GRIP_X / 1000.0, round(half_y, 6) / 1000.0, round(z_lo, 6) / 1000.0, round(z_hi, 6) / 1000.0,
                    P.APERTURE / 1000.0)


def caught(positions: np.ndarray, origin: np.ndarray, rotation: np.ndarray, jaw: ClothJaw, gap: float
           ) -> tuple[np.ndarray, np.ndarray]:
    """(vertex ids, their positions in F) of the vertices inside the jaw volume, for the jaw frame F at (origin,
    rotation) in the world (rotation's columns are F's axes) opened `gap` m."""
    x = np.asarray(positions, dtype=float).reshape(-1, 3)
    local = (x - np.asarray(origin, dtype=float)) @ np.asarray(rotation, dtype=float)
    inside = jaw.contains(local, gap)
    return np.flatnonzero(inside), local[inside]


def gather(local: np.ndarray, jaw: ClothJaw, frac: float) -> np.ndarray:
    """Held offsets `frac` (0..1) of the way through the close: the closing-axis offset from the grip plane shrinks
    linearly to 0 (the upper finger sweeps the cloth onto the lower one); the other two stay (decision 028's gathering,
    onto the cloth jaw's grip plane instead of the stock jaw's closed-gap midpoint)."""
    f = float(np.clip(frac, 0.0, 1.0))
    out = np.array(local, dtype=float, copy=True)
    out[..., 0] = jaw.grip_x + (out[..., 0] - jaw.grip_x) * (1.0 - f)
    return out
