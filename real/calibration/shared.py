"""Between arms: the base-to-base transform from shared touches, and the zone frame W from both arms (decision 035).

Spec 9 E3, "Between arms": both grippers touch the same 4 printed points to give
the base-to-base transform. The 4 points are the crosses T1..T4 printed on the
ChArUco sheet around the board (charuco.TOUCH_POINTS_S, 160 x 200 mm apart),
with the sheet at the reference placement R0, so the same touches also place
each arm relative to the board and so to the camera.

- base_to_base: Kabsch on the two arms' touch points (each in its own base frame,
  from FK of the readings with the grid's offsets applied). It does not use the
  printed coordinates, so a print-scale error cannot bias it.
- arm_to_sheet: Kabsch of one arm's touch points onto the printed corner
  positions: T_S0_base.
- zone_frame: the zone frame W is realised from the arms. T_W_S0 is the planar
  rigid transform that puts the two measured base origins best onto their
  nominal positions in models/rig/placement.json (the frame the reach study used).
  What is left of each arm's pose against nominal is its placement error:
  * position (the base origin, on the pan axis): no joint offset can fix it, so
    it has a bar (NOMINAL_TRANSLATION_BAR_M) and Connor re-places the base if it fails.
    In the table plane each origin's deviation is half the separation error (W is
    fitted to the two origins), so the bar that bites there is the separation's;
    the 3-D bar adds the base's height, and BASE_TILT_BAR_DEG its tilt;
  * yaw: a turn of the base about its pan axis is exactly a shoulder-pan offset,
    the one offset the grid cannot see (grid.py). The yaw left over is folded
    into the shoulder-pan zero (pan_corrections), up to PAN_CORRECTION_MAX_DEG;
    a larger one means the base sits visibly turned on the template: re-place it.
"""

from __future__ import annotations

import math

import numpy as np

from real.calibration import charuco
from real.calibration import frames as fr
from real.calibration.arm import nominal_base_poses

# Bars (decision 035). The reach study left every fold keypoint at least 9 mm of reach margin (hardware/template
# README, "Accuracy"); a base off by 5 mm stays inside it with room for the arm's own error.
NOMINAL_TRANSLATION_BAR_M = 0.005
# The pan correction absorbs the wizard's pan zeroing error and the base's turn on the template. Beyond this,
# one of them is a gross mistake (the study's priors reach 3 + 1 deg): redo the zero or re-seat the base.
PAN_CORRECTION_MAX_DEG = 5.0
TOUCH_RMS_BAR_M = 0.003  # 3-D RMS of the Kabsch residual; the spec's 3 mm table-plane bar, applied to the touches
# A base tilted against the table by this much drops or lifts the gripper by about 7 mm at 0.4 m of reach, more than
# the joint offsets can absorb over the zone. The whole chain under the priors stays well below it (decision 035).
BASE_TILT_BAR_DEG = 1.0


def base_to_base(p_left: np.ndarray, p_right: np.ndarray) -> fr.Registration:
    """T_L_R (right base frame -> left base frame) from the same points touched by both arms."""
    return fr.kabsch(np.asarray(p_right, float), np.asarray(p_left, float))


def nominal_T_L_R() -> np.ndarray:
    poses = nominal_base_poses()
    return fr.inv(poses["left"]) @ poses["right"]


def deviation(t_meas: np.ndarray, t_nom: np.ndarray) -> dict:
    """How far a measured transform is from its nominal: translation (mm), yaw and tilt (deg) of T_nom^-1 T_meas.

    The translation is the measured frame's origin seen from the nominal frame, so for base poses it is how far
    the base origin moved; xyz_mm and xy_mm are in the NOMINAL frame's axes (for a base: its own x, y, z), not W's.
    """
    d = fr.inv(t_nom) @ t_meas
    return {"translation_mm": float(np.linalg.norm(d[:3, 3]) * 1e3), "xyz_mm": (d[:3, 3] * 1e3).tolist(), "xy_mm": (d[:2, 3] * 1e3).tolist(),
            "yaw_deg": float(math.degrees(fr.yaw_of(d[:3, :3]))), "tilt_deg": float(math.degrees(fr.tilt_of(d[:3, :3])))}


def arm_to_sheet(p_arm: np.ndarray, points_S: np.ndarray | None = None) -> fr.Registration:
    """T_S0_base: one arm's touches (its base frame) onto the printed points (default T1..T4; sheet frame S0, z = 0)."""
    pts = charuco.touch_points_S() if points_S is None else np.asarray(points_S, float)
    return fr.kabsch(np.asarray(p_arm, float), pts)


def zone_frame(t_s0_left: np.ndarray, t_s0_right: np.ndarray) -> dict:
    """T_W_S0 from both arms, and each arm's pose in W against nominal.

    Planar least squares over the two base origins: the yaw aligns the measured left-to-right base vector with
    the nominal one, the translation matches the midpoints. The sheet lies on the table, so T_W_S0 has no tilt.
    """
    nom = nominal_base_poses()
    a = np.array([t_s0_left[:2, 3], t_s0_right[:2, 3]])
    b = np.array([nom["left"][:2, 3], nom["right"][:2, 3]])
    va, vb = a[1] - a[0], b[1] - b[0]
    yaw = math.atan2(vb[1], vb[0]) - math.atan2(va[1], va[0])
    r = fr.rot_z(yaw)[:2, :2]
    t = b.mean(0) - r @ a.mean(0)
    t_w_s0 = fr.planar(t[0], t[1], yaw)
    out = {"T_W_S0": t_w_s0, "arms": {}}
    for side, t_s0_b in (("left", t_s0_left), ("right", t_s0_right)):
        t_w_b = t_w_s0 @ t_s0_b
        out["arms"][side] = {"T_W_base": t_w_b, "deviation": deviation(t_w_b, nom[side])}
    return out


def pan_corrections(zone: dict) -> dict[str, float]:
    """Shoulder-pan offset (rad, added to the readings) that turns each arm onto its nominal yaw in W.

    The measured base is the nominal one turned by yaw about the pan axis (the base z axis), so FK from the
    measured base at q equals FK from the nominal base with pan_axis_sign * yaw added to the pan reading (the
    AM-ARM200's pan axis points down: -1).
    """
    from real.calibration.arm import ArmKinematics

    return {side: ArmKinematics(side).pan_axis_sign() * math.radians(a["deviation"]["yaw_deg"])
            for side, a in zone["arms"].items()}


def check(reg_b2b: fr.Registration, zone: dict | None = None) -> dict:
    """Spec E3 base-to-base against placement.json's nominal, and (given zone_frame's output) each arm in W.

    Base-to-base: the Kabsch residual (the touches agree), the change in base separation (no offset can fix it)
    and the relative yaw (reported: the pan corrections absorb it). Per arm in W: the base origin against nominal
    in 3-D (in-plane it is half the separation error; the height is its own), the base's tilt against the sheet,
    and the yaw to fold into the shoulder-pan zero. `failed` names every bar that trips.
    """
    nom = nominal_T_L_R()
    t = reg_b2b.transform
    sep_err = float(np.linalg.norm(t[:2, 3]) - np.linalg.norm(nom[:2, 3]))
    rel_yaw = float(math.degrees(fr.yaw_of((fr.inv(nom) @ t)[:3, :3])))
    out = {"rms_mm": reg_b2b.rms * 1e3, "max_mm": reg_b2b.max * 1e3, "separation_error_mm": sep_err * 1e3,
           "relative_yaw_deg": rel_yaw, "vs_nominal": deviation(t, nom),
           "pass_residual": reg_b2b.rms <= TOUCH_RMS_BAR_M,
           "pass_separation": abs(sep_err) <= NOMINAL_TRANSLATION_BAR_M}
    if zone is not None:
        for side, a in zone["arms"].items():
            d = a["deviation"]
            # W is fitted to the two base origins, so each origin's in-plane deviation is exactly half the separation
            # error and adds no bar of its own. The base's height and tilt against the sheet are what the
            # separation cannot see (a base standing on something, a shim under one edge): they are barred here.
            w = {**d, "base_yaw_to_pan_deg": d["yaw_deg"], "z_mm": d["xyz_mm"][2],
                 "pass_position": d["translation_mm"] <= NOMINAL_TRANSLATION_BAR_M * 1e3,
                 "pass_tilt": d["tilt_deg"] <= BASE_TILT_BAR_DEG,
                 "pass_pan_correction": abs(d["yaw_deg"]) <= PAN_CORRECTION_MAX_DEG}
            w["pass"] = w["pass_position"] and w["pass_tilt"] and w["pass_pan_correction"]
            out[f"{side}_in_W"] = w
    out["failed"] = [k[5:] for k, v in out.items() if k.startswith("pass_") and not v] + [
        f"{k[:-5]} {kk[5:]}" for k in out if k.endswith("_in_W") for kk, v in out[k].items() if kk.startswith("pass_") and not v]
    out["pass"] = not out["failed"]
    return out
