"""The backend-independent grasp state every signal model reads, and its true class.

A `LayerProfile` counts the cloth layers between the pads on a small grid over
the pad face: rows are strips along the approach axis (row 0 at the
fingertip), columns are cells across the pad. A layer is one thickness of
fabric between the pads, so a top-down pinch, which gathers a sheet into a
fold, puts two layers between the pads for each sheet it catches, and a scoop,
whose lower finger slides under the sheet, puts one.

The check's classes are about sheets: EMPTY (nothing between the pads), ONE
(one sheet) or SEVERAL (more than one, the failure the retry fixes when the
executor wanted the top sheet only).
"""

from __future__ import annotations

import enum
from dataclasses import dataclass

import numpy as np

GRASP_KINDS = ("top_down", "scoop")
LAYERS_PER_SHEET = {"top_down": 2, "scoop": 1}
MAX_GRID = 64          # per axis; profiles are tiny by construction
MAX_LAYERS = 64        # sanity bound on a cell's count


class GraspClass(enum.IntEnum):
    EMPTY = 0
    ONE = 1
    SEVERAL = 2


@dataclass(frozen=True)
class LayerProfile:
    counts: np.ndarray       # (strips, cells) int: layers between the pads; strip 0 at the fingertip
    pad_depth_mm: float      # pad length along the approach axis
    pad_width_mm: float      # pad width across it

    def __post_init__(self) -> None:
        c = np.asarray(self.counts)
        if c.ndim != 2 or not (1 <= c.shape[0] <= MAX_GRID and 1 <= c.shape[1] <= MAX_GRID):
            raise ValueError(f"counts must be a 2-D grid of at most {MAX_GRID} x {MAX_GRID}, got shape {c.shape}")
        if not np.issubdtype(c.dtype, np.integer):
            raise ValueError("counts must be integers")
        if c.min() < 0 or c.max() > MAX_LAYERS:
            raise ValueError(f"counts must be in [0, {MAX_LAYERS}]")
        if not (self.pad_depth_mm > 0 and self.pad_width_mm > 0):
            raise ValueError("pad dimensions must be positive")
        object.__setattr__(self, "counts", c.astype(np.int64, copy=True))
        self.counts.setflags(write=False)

    @property
    def shape(self) -> tuple[int, int]:
        return self.counts.shape  # type: ignore[return-value]

    @property
    def cell_area_mm2(self) -> float:
        return self.pad_depth_mm * self.pad_width_mm / self.counts.size

    @property
    def strip_mm(self) -> float:
        return self.pad_depth_mm / self.counts.shape[0]

    def strip_at(self, depth_mm: float) -> int:
        """Index of the strip that holds `depth_mm` behind the fingertip."""
        if not 0.0 <= depth_mm < self.pad_depth_mm:
            raise ValueError(f"depth {depth_mm} mm is outside the pad (0-{self.pad_depth_mm} mm)")
        return int(depth_mm // self.strip_mm)

    def centre_cells(self) -> np.ndarray:
        """Column indices of the cells on the pad's centre line (one or two)."""
        w = self.counts.shape[1]
        return np.array([w // 2]) if w % 2 else np.array([w // 2 - 1, w // 2])

    @property
    def max_layers(self) -> int:
        return int(self.counts.max())

    @property
    def covered_fraction(self) -> float:
        return float(np.mean(self.counts > 0))

    @property
    def insertion_mm(self) -> float:
        """Depth behind the fingertip of the deepest strip that holds any layer (0 when empty)."""
        rows = np.nonzero(self.counts.max(axis=1) > 0)[0]
        return 0.0 if rows.size == 0 else float((rows[-1] + 1) * self.strip_mm)

    @classmethod
    def empty(cls, strips: int, cells: int, pad_depth_mm: float, pad_width_mm: float) -> "LayerProfile":
        return cls(np.zeros((strips, cells), dtype=np.int64), pad_depth_mm, pad_width_mm)

    @classmethod
    def block(cls, layers: int, insertion_mm: float, strips: int, cells: int, pad_depth_mm: float,
              pad_width_mm: float, first_cell: int = 0, n_cells: int | None = None) -> "LayerProfile":
        """`layers` layers from the fingertip to `insertion_mm`, across columns [first_cell, first_cell + n_cells)."""
        c = np.zeros((strips, cells), dtype=np.int64)
        n_rows = int(np.clip(np.ceil(insertion_mm / (pad_depth_mm / strips) - 1e-9), 0, strips))
        n_cells = cells if n_cells is None else n_cells
        c[:n_rows, first_cell:first_cell + n_cells] = layers
        return cls(c, pad_depth_mm, pad_width_mm)


@dataclass(frozen=True)
class GraspState:
    """What a sensor sees at a check: the layer profile, the grasp kind and the backend's jaw opening.

    `jaw_opening_mm` is the opening between the pad faces (at rest thickness) that the
    backend reports at the end of the close, or None when the backend does not resolve
    contact with the cloth (the attachment grasp of decision 028). With None the
    force balance of `pinch.settle` sets the opening; with a number, the jaws are held
    at least that far apart (a position-limited stop).
    """

    profile: LayerProfile
    kind: str
    jaw_opening_mm: float | None = None

    def __post_init__(self) -> None:
        if self.kind not in GRASP_KINDS:
            raise ValueError(f"kind must be one of {GRASP_KINDS}, got {self.kind!r}")
        if self.jaw_opening_mm is not None and not np.isfinite(self.jaw_opening_mm):
            raise ValueError("jaw_opening_mm must be finite or None")

    @property
    def sheets(self) -> int:
        """Sheets caught: the most layers in any cell over the layers one sheet makes (rounded up)."""
        per = LAYERS_PER_SHEET[self.kind]
        return -(-self.profile.max_layers // per)

    @property
    def true_class(self) -> GraspClass:
        s = self.sheets
        return GraspClass.EMPTY if s == 0 else GraspClass.ONE if s == 1 else GraspClass.SEVERAL

    def emptied(self) -> "GraspState":
        """The same grasp with nothing between the pads (the executor's tare close)."""
        p = self.profile
        return GraspState(LayerProfile.empty(*p.shape, p.pad_depth_mm, p.pad_width_mm), self.kind, None)
