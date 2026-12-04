"""Synthetic grasp states for the characterization study (not the paired comparison).

The paired comparison reads layer profiles from the simulated cloth through
`layers.snapshot_at_close`. To characterize each option before any executor
exists, this module draws grasp states of a chosen class directly, from the
UNVERIFIED `synthetic_*` priors in sensor_priors.json: the top sheet reaches a
random depth over a random part of the pad width, and in a SEVERAL grasp each
lower sheet reaches a random fraction of the depth of the sheet above.
"""

from __future__ import annotations

import numpy as np

from training.sensors import priors
from training.sensors.state import LAYERS_PER_SHEET, GraspClass, GraspState, LayerProfile


def grid() -> tuple[int, int, float, float]:
    strips = int(priors.nominal("profile_strips"))
    cells = int(priors.nominal("profile_cells"))
    depth = float(priors.nominal("pad_depth_mm"))
    width = float(np.sqrt(priors.nominal("pad_area_mm2")))
    return strips, cells, depth, width


def sample_state(cls: GraspClass, kind: str, rng: np.random.Generator) -> GraspState:
    """One grasp state of class `cls`. Always consumes exactly six uniforms, whatever the class."""
    strips, cells, depth, width = grid()
    u = rng.uniform(size=6)
    lo_s, hi_s = (int(v) for v in priors.entry("synthetic_several_sheets")["range"])
    if cls == GraspClass.EMPTY:
        n_sheets = 0
    elif cls == GraspClass.ONE:
        n_sheets = 1
    else:
        n_sheets = lo_s + min(int(u[0] * (hi_s - lo_s + 1)), hi_s - lo_s)
    ins_lo, ins_hi = priors.entry("synthetic_insertion_mm")["range"]
    fr_lo, fr_hi = priors.entry("synthetic_lateral_fraction")["range"]
    ra_lo, ra_hi = priors.entry("synthetic_lower_insertion_ratio")["range"]
    insertion = ins_lo + u[1] * (ins_hi - ins_lo)
    n_cells = max(1, int(round((fr_lo + u[2] * (fr_hi - fr_lo)) * cells)))
    first = min(int(u[3] * (cells - n_cells + 1)), cells - n_cells)
    counts = np.zeros((strips, cells), dtype=np.int64)
    strip_mm = depth / strips
    for k in range(n_sheets):
        if k > 0:   # a lower sheet, under the one above, reaching a fraction of its depth
            insertion *= ra_lo + u[3 + k] * (ra_hi - ra_lo)
        rows = int(np.clip(np.ceil(insertion / strip_mm), 1, strips))
        counts[:rows, first:first + n_cells] += LAYERS_PER_SHEET[kind]
    return GraspState(LayerProfile(counts, depth, width), kind, None)
