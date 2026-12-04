"""Synthetic Calibrate sessions: the touch logs capture.py would write for arms with known errors (decision 035).

For tests and dry runs of real.calibration.session: each arm has joint zeroing errors `offsets` (readings =
true joints - offsets) and a true base pose (nominal plus a placement error); its touch point lands on each
printed point plus the touch-noise PRIOR. Nothing here is used on real data.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from real.calibration import charuco as ch
from real.calibration import frames as fr
from real.calibration import grid as g
from real.calibration.arm import ArmKinematics, nominal_base_poses
from real.calibration.capture import write_touch_log
from tools.arm_model import profile_path


# Touch tilts, tried in order at every heading; only if none is reachable at any heading, the steep ones (near a
# base, as for the far check touches at R3 and R4 about 0.2 m out). Touches the first list reaches are unchanged.
TOUCH_TILTS_DEG = (45, 35, 55, 25)
STEEP_TILTS_DEG = (65, 70)


def solve_touch_any(arm: ArmKinematics, ik, p_base: np.ndarray, heading_from: np.ndarray | None = None):
    """arm.solve_touch over the headings around the radial one (of heading_from, default p_base), with
    TOUCH_TILTS_DEG, then STEEP_TILTS_DEG."""
    ref = p_base if heading_from is None else heading_from
    h = math.atan2(ref[1], ref[0])
    heads = [h, h + 0.3, h - 0.3, h + 0.6, h - 0.6]
    return (arm.solve_touch(p_base, heads, [math.radians(t) for t in TOUCH_TILTS_DEG], ik)
            or arm.solve_touch(p_base, heads, [math.radians(t) for t in STEEP_TILTS_DEG], ik))


def _touch(arm: ArmKinematics, ik, p_base: np.ndarray) -> np.ndarray:
    sol = solve_touch_any(arm, ik, p_base)
    if sol is None:
        raise RuntimeError(f"{arm.side}: no touch at {p_base}")
    return sol[0]


def make_session(out: Path, *, offsets: dict, bases: dict | None = None, t_w_s0: np.ndarray | None = None,
                 far_sheets: list[np.ndarray] | None = None, rng: np.random.Generator | None = None,
                 noise_m=g.TOUCH_NOISE_PRIOR_M) -> dict:
    """Write <side>-grid.jsonl and <side>-board.jsonl for both arms, and the profiles they were captured with.

    offsets: {side: (6,) rad}; bases: {side: T_W_base} (default nominal); t_w_s0: the board sheet at R0
    (default the zone origin). The grid sheet lies where grid.recommended_placement puts it in the arm's
    true base frame. far_sheets (optional): T_W_S of the sheet at R1..R4; then <side>-far.jsonl holds the
    nearer arm's check touches there (charuco.FAR_CHECK_ARM, labels R<k>C1, R<k>C4). Every log is captured
    through the wizard's profile (profiles/am-arm200-<side>.profile.json). Returns the truth.
    """
    out.mkdir(parents=True, exist_ok=True)
    nom = nominal_base_poses()
    bases = bases or nom
    t_w_s0 = np.eye(4) if t_w_s0 is None else t_w_s0
    noise = np.asarray(noise_m, float)
    files = {}
    for side in ("left", "right"):
        arm = ArmKinematics(side)
        ik = arm.ik()
        prof = json.loads(profile_path(side).read_text())
        (out / "profiles").mkdir(exist_ok=True)
        prof_path = out / "profiles" / f"am-arm200-{side}.profile.json"
        prof_path.write_text(json.dumps(prof, indent=1))
        rp = g.recommended_placement(side)
        qg = g.synthetic_touches(arm, rp["T_base_S"], rp["headings_S"], rp["tilts"], offsets[side], rng=rng, noise_m=noise_m,
                                 ticks_per_rad=None)
        grid_log = write_touch_log(out / f"{side}-grid.jsonl", dict(zip(g.GRID_LABELS, qg)), prof, arm=side, sheet="grid")
        board = {}
        pts_w = list(fr.apply(t_w_s0, ch.touch_points_S())) + list(fr.apply(t_w_s0, ch.corners_S()[list(ch.CHECK_CORNERS)]))
        for lab, p in zip(ch.TOUCH_LABELS + ch.CHECK_LABELS, pts_w):
            e = np.zeros(3) if rng is None else rng.normal(0, 1, 3) * noise
            board[lab] = _touch(arm, ik, fr.apply(fr.inv(bases[side]), p) + e) - offsets[side]
        board_log = write_touch_log(out / f"{side}-board.jsonl", board, prof, arm=side, sheet="board")
        files[side] = {"profile": prof_path, "grid": grid_log, "board": board_log}
        if far_sheets is not None:
            far = {}
            for k, sheet in enumerate(far_sheets, start=1):
                if ch.FAR_CHECK_ARM[k] != side:
                    continue
                for lab in ch.far_labels(k):
                    p = fr.apply(sheet, ch.corners_S()[ch.check_label(lab)[1]][None])[0]
                    e = np.zeros(3) if rng is None else rng.normal(0, 1, 3) * noise
                    far[lab] = _touch(arm, ik, fr.apply(fr.inv(bases[side]), p) + e) - offsets[side]
            files[side]["far"] = write_touch_log(out / f"{side}-far.jsonl", far, prof, arm=side, sheet="board")
    return {"files": files, "offsets": offsets, "bases": bases, "T_W_S0": t_w_s0, "far_sheets": far_sheets}
