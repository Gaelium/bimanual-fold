"""Cloth-free checks of the cloth gripper on its exported CAD (C1, C3, C4, C5 mass, C6, flexures, interference).

Everything here is measured on the files hardware/gripper/build.py exports
(STL in mm, frame F = <side>_Fixed_Jaw) or computed from cited material data
(hardware/gripper/cad/params.py SOURCES). The MuJoCo checks (C2 press, Tier-1
pick pitches, tilted pinch, wrist gravity torque) are in sim_checks.py.
tests/test_gripper_checks.py asserts the pass bars.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from tools import arm_model as am

from .cad import params as P
from .cad import parts as G
from .cad.export import STL_DIR

# ---------------------------------------------------------------------------
# Mesh helpers (mm)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=None)
def tris_mm(name: str) -> np.ndarray:
    return am.stl_triangles((STL_DIR / f"{name}.stl").read_bytes())


def line_x_hits(tris: np.ndarray, y: float, z: float) -> np.ndarray:
    """x of every crossing of the line {y, z} (parallel to x) with the mesh, sorted."""
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    # barycentric in the yz projection
    v0, v1 = b[:, 1:] - a[:, 1:], c[:, 1:] - a[:, 1:]
    v2 = np.array([y, z]) - a[:, 1:]
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    ok = np.abs(den) > 1e-12
    den = np.where(ok, den, 1.0)
    u = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
    v = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1)
    x = a[:, 0] + u * (b[:, 0] - a[:, 0]) + v * (c[:, 0] - a[:, 0])
    return np.sort(np.unique(np.round(x[hit], 6)))


# ---------------------------------------------------------------------------
# C1: tip thickness and included angle on the exported lower finger
# ---------------------------------------------------------------------------

C1_TIP_MAX_MM = 1.5
C1_ANGLE_DEG = (10.0, 15.0)


def c1_tip(ys=(-10.0, -5.0, 0.0, 5.0, 10.0)) -> dict:
    """Wedge thickness t(z) = x extent of the lower finger along lines parallel to x, over the bare last 10 mm.

    The tip thickness is the extent 0.05 mm below the tip plane; the included angle is atan of the
    least-squares slope dt/dz between z = 94.5 and 103.5 (the grip face is one flank, the outer face the other).
    """
    t = tris_mm("lower_finger")
    zs = np.arange(94.5, 103.51, 0.5)
    rows = []
    for y in ys:
        th = []
        for z in zs:
            h = line_x_hits(t, y, z)
            th.append(h.max() - h.min() if len(h) >= 2 else math.nan)
        h_tip = line_x_hits(t, y, P.TIP_Z - 0.05)
        slope = float(np.polyfit(zs, th, 1)[0])
        rows.append({"y_mm": y, "tip_mm": round(float(h_tip.max() - h_tip.min()), 4),
                     "included_angle_deg": round(math.degrees(math.atan(abs(slope))), 3),
                     "grip_face_x_mm": round(float(h_tip.max()), 4)})
    tip = max(r["tip_mm"] for r in rows)
    ang = [r["included_angle_deg"] for r in rows]
    return {"rows": rows, "tip_max_mm": tip, "angle_min_deg": min(ang), "angle_max_deg": max(ang),
            "pass": tip <= C1_TIP_MAX_MM and C1_ANGLE_DEG[0] <= min(ang) and max(ang) <= C1_ANGLE_DEG[1]}


# ---------------------------------------------------------------------------
# C3: pads (material, thickness, closing to 0 mm)
# ---------------------------------------------------------------------------


def c3_pads() -> dict:
    lo = tris_mm("lower_pad").reshape(-1, 3)
    up = tris_mm("upper_pad").reshape(-1, 3)
    up_face_gap0 = float(up[:, 0].min())  # the exported part sits at gap 0
    lower_face = float(lo[:, 0].max())
    z_overlap = (max(lo[:, 2].min(), up[:, 2].min()), min(lo[:, 2].max(), up[:, 2].max()))
    return {
        "material": f"TPU {P.TPU_SHORE_A}A (printed)", "pad_thickness_mm": P.PAD_T,
        "lower_pad_face_x_mm": round(lower_face, 4), "upper_pad_face_x_at_gap0_mm": round(up_face_gap0, 4),
        "pad_gap_at_gap0_mm": round(up_face_gap0 - lower_face, 4),
        "pad_contact_z_mm": [round(z_overlap[0], 3), round(z_overlap[1], 3)],
        "bare_tip_gap_at_gap0_mm": P.UPPER_PAD_PROUD,
        "closing_command_past_contact_mm": P.OVERTRAVEL_CMD,
        "mu_vs_cotton": P.PAD_MU_COTTON,
        "mu_status": "UNVERIFIED: no fetched source gives TPU or silicone vs cotton >= 1.2; bench item (README)",
        "r4_durometer_note": f"R4 asks 30-50A; TPU {P.TPU_SHORE_A}A does not meet it (deviation, decision 031)",
        "pass_geometry": abs(up_face_gap0 - lower_face) <= 0.05 and P.PAD_T >= 2.0,
    }


# ---------------------------------------------------------------------------
# Flexures (C2 and C4) from the cited PETG modulus
# ---------------------------------------------------------------------------


def flexure_table() -> dict:
    out = {}
    for name, b in P.BLADE.items():
        k = P.blade_stiffness(b["t"], b["L"], b["b"])
        out[name] = {
            "t_mm": b["t"], "L_mm": b["L"], "b_mm": b["b"], "k_N_per_mm": round(k, 4), "travel_mm": b["travel"],
            "force_at_travel_N": round(k * b["travel"], 3),
            "strain_at_travel": round(P.blade_strain(b["t"], b["L"], b["travel"]), 5),
            "yield_strain": round(P.PETG_YIELD_MPA / P.PETG_E_MPA, 5),
            "blade_euler_N": round(P.blade_buckling(b["t"], b["L"], b["b"]), 2),
            "pair_sway_N": round(P.blade_pair_sway(b["t"], b["L"], b["b"]), 2),
        }
    return out


def c2_press_analytic(press_mm: float = 3.0, tilts_deg=(90, 75, 60, 45)) -> list[dict]:
    """Lower finger pressed press_mm below the table at a tilt: the z-flexure takes press / sin(tilt)."""
    rows = []
    b = P.BLADE["lower_z"]
    k = P.blade_stiffness(b["t"], b["L"], b["b"])
    for th in tilts_deg:
        d = press_mm / math.sin(math.radians(th))
        rows.append({"tilt_deg": th, "deflection_mm": round(d, 3), "within_travel": d <= b["travel"],
                     "force_along_approach_N": round(k * min(d, b["travel"]), 3),
                     "strain": round(P.blade_strain(b["t"], b["L"], min(d, b["travel"])), 5)})
    return rows


# A blade pair loaded along its blades (decision 031, review of PR #21, rounds 1 and 2). Every force on a finger
# that runs along a flexure's blades pushes them end-on: the grip force runs along both z-flexures (lower finger:
# from the pad through the finger to the tower; upper finger: from the pad through the fingertip block to the post),
# and the upper finger's table load runs along the grip flexure's x-blades (from the head to the bridge block).
# Design bar (made here, decision 031): the axial load stays at or below SWAY_FRAC_MAX of the pair's sway load at
# the top of C4's range. That is a margin of 1 / 0.6 = 1.67 on the nominal; a blade printed 0.05 mm thin
# ((0.95)^3 = 0.857 of I at 1.0 mm) with the data sheet's lower modulus (1.4 of 1.5 GPa) keeps 0.80 of it, so a
# margin of 1.33 is left.
SWAY_FRAC_MAX = 0.6


def blades_axial(stage: str, force_n: float, force_at_mm: float, offset_mm: float) -> dict:
    """The blade pair params.BLADE[stage] loaded along its blades by force_n.

    force_at_mm is where the force's line crosses the axis on which the blades are stacked (z for the z-flexures,
    x for the grip flexure), offset_mm how far it runs from the blades' width centre.

    - Axial: force_n / 2 per blade plus push-pull from the force's moment about the pair's mid-plane; the more
      compressed blade against one blade's Euler load, both ends clamped (K = 0.5, params.blade_buckling).
    - Sway: the block the blades carry guides both blades' free ends (fixed-guided, K = 1), so the pair buckles
      sideways, in its compliant direction, at 2 pi^2 E I / L^2 (params.blade_pair_sway). An axial load P lowers the
      pair's stiffness by the factor (1 - P / P_sway): the finger gives more easily while it is loaded.
    - Offset: a force off the blades' width centre bends them in their own plane: the extra edge stress, with the
      moment shared by the two blades.
    """
    b = P.BLADE[stage]
    stack = b["z"] if "z" in b else b["x"]
    centres = [v + b["t"] / 2 for v in stack]
    s = centres[1] - centres[0]
    mid = sum(centres) / 2
    push_pull = force_n * abs(force_at_mm - mid) / s
    comp = force_n / 2 + push_pull
    euler = P.blade_buckling(b["t"], b["L"], b["b"])
    sway = P.blade_pair_sway(b["t"], b["L"], b["b"])
    edge = (force_n * offset_mm / 2) / (b["t"] * b["b"] ** 2 / 6.0)
    return {"stage": stage, "t_mm": b["t"], "b_mm": b["b"], "L_mm": b["L"], "force_N": force_n,
            "force_at_mm": round(force_at_mm, 3), "blade_mid_mm": round(mid, 3), "blade_spacing_mm": round(s, 3),
            "offset_mm": round(offset_mm, 3), "max_blade_compression_N": round(comp, 2), "blade_euler_N": round(euler, 2),
            "compression_frac_euler": round(comp / euler, 3), "sway_load_N": round(sway, 2),
            "frac_sway": round(force_n / sway, 3), "stiffness_factor": round(1 - force_n / sway, 3),
            "within_bar": bool(force_n / sway <= SWAY_FRAC_MAX),
            "axial_stress_MPa": round(comp / (b["b"] * b["t"]), 2), "offset_edge_stress_MPa": round(edge, 2),
            "yield_MPa": P.PETG_YIELD_MPA}


def _plane_facets(name: str, x: float, sign: int) -> tuple[np.ndarray, np.ndarray]:
    """Facets (in F, mm) of an exported part lying in the plane x with their normal along sign * x, and their areas."""
    t = tris_mm(name)
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    a = 0.5 * np.linalg.norm(n, axis=1)
    nx = n[:, 0] / np.maximum(2 * a, 1e-12)
    sel = (np.abs(t[:, :, 0] - x).max(1) < 1e-4) & (nx * sign > 0.999)
    return t[sel], a[sel]


@lru_cache(maxsize=None)
def grip_force_lines() -> dict:
    """Where the grip force can act (z in F, mm), measured on the exported STLs at gap 0 (review of PR #21, round 3).

    The lower finger's grip face is one flat plane at x = GRIP_X from its foot to the tip (the lower pad sits flush in
    it). The upper pad's face (x = GRIP_X at gap 0) bears on it over its own height; above the pad the upper finger's
    bare front face stands UPPER_PAD_PROUD behind it up to the fingertips. So:

    - pad_centroid: the upper pad's face area centroid. The force's line when the pads squeeze cloth over their whole
      face (or each other).
    - pad_top: the pad face's top edge, where a bundle held at the pad's upper end puts it.
    - tip: the top of the bare tips that face each other (the lower grip face's and the upper finger's front face's
      common top). A slide-and-pinch holds a layer near the tips; a layer thicker than the 0.5 mm the pad stands proud
      (the training cloth is 0.919 mm) held only there keeps the pads apart, so the whole grip force passes between the
      bare tips, at most out to here. The farthest line from both z-flexures' blades: the worst case.
    """
    up, ua = _plane_facets("upper_pad", P.GRIP_X, -1)
    uf, _ = _plane_facets("upper_finger", P.GRIP_X + P.UPPER_PAD_PROUD, -1)
    lo = [_plane_facets(n, P.GRIP_X, +1)[0] for n in ("lower_finger", "lower_pad")]
    pad_lo, pad_hi = float(up[:, :, 2].min()), float(up[:, :, 2].max())
    pad_c = float((ua * up.mean(1)[:, 2]).sum() / ua.sum())
    lower_top = max(float(t[:, :, 2].max()) for t in lo)
    tip = min(lower_top, float(uf[:, :, 2].max()))
    # how much of the pad's height has the lower grip face behind it, along the finger's centre line (y = 0)
    lower = np.concatenate([tris_mm("lower_finger"), tris_mm("lower_pad")])
    zs = np.arange(pad_lo + 0.025, pad_hi, 0.05)
    flush = [len(h := line_x_hits(lower, 0.0, z)) > 0 and abs(h.max() - P.GRIP_X) < 0.01 for z in zs]
    return {"pad_face_z_mm": [round(pad_lo, 3), round(pad_hi, 3)], "pad_face_area_mm2": round(float(ua.sum()), 2),
            "pad_centroid_z_mm": round(pad_c, 3), "pad_top_z_mm": round(pad_hi, 3), "tip_z_mm": round(tip, 3),
            "lower_face_behind_pad_frac": round(float(np.mean(flush)), 4),
            "lines_z_mm": {"pad_centroid": round(pad_c, 3), "pad_top": round(pad_hi, 3), "tip": round(tip, 3)}}


# The per-blade bar (made here, review of PR #21, round 3): at C4's 15 N top, on the worst force line, the more
# compressed blade of each z-flexure stays at or below EULER_FRAC_MAX of its own Euler load (both ends clamped). The same
# 0.6 as the sway bar: a margin of 1.67 on the nominal, about 1.3 for a blade printed 0.05 mm thin at the data sheet's
# lower modulus. The upper z-flexure meets it on every line; the lower one's 1.0 mm blades do not (0.76-0.92), and
# decision 031 states that margin (question 6): 1.2 mm blades would meet it but cost C2 at 50-55 deg (params.BLADE).
EULER_FRAC_MAX = 0.6


def z_blades_under_grip(stage: str, force_n: float = 15.0, line: str = "worst") -> dict:
    """The grip force (along x) on a finger's z-flexure (stage "lower_z" or "upper_z"), whose blades run along x, with
    its line at grip_force_lines()'s line ("pad_centroid", "pad_top", "tip", or "worst": the one farthest from the
    pair's mid-plane, which pushes and pulls its blades hardest).

    Lower finger: the upper pad pushes the finger toward its tower, through the blades. Upper finger: the lower pad
    pushes the fingertip block toward the post, through the blades; the fingertip block hangs from the post by
    these two blades only. Both pairs sit at one side of the finger (y from -12 mm), the pads at y = 0.
    """
    b = P.BLADE[stage]
    y_off = abs(-P.FINGER_HALF_Y + b["b"] / 2)
    lines = grip_force_lines()["lines_z_mm"]
    mid = sum(v + b["t"] / 2 for v in b["z"]) / 2
    if line == "worst":
        line = max(lines, key=lambda k: abs(lines[k] - mid))
    r = blades_axial(stage, force_n, lines[line], y_off)
    r["force_line"] = line
    r["compression_within_bar"] = bool(r["compression_frac_euler"] <= EULER_FRAC_MAX)
    return r


def z_blades_every_line(stage: str, force_n: float = 15.0) -> dict[str, dict]:
    return {k: z_blades_under_grip(stage, force_n, k) for k in grip_force_lines()["lines_z_mm"]}


def grip_blades_under_press(force_n: float) -> dict:
    """The upper finger's table load (along z) on the grip flexure's x-blades, which run along z from the bridge
    block to the head: with the z-flexure before its stop or on it, the load reaches the head and runs down both
    blades. The load acts at the upper fingertip (x = the upper body face + half the tip width); the blades span the
    finger's width, so there is no sideways offset. Its sway lowers the grip stiffness, so the grip force, while the
    upper finger presses on the table."""
    x_tip = P.GRIP_X + P.UPPER_PAD_PROUD + P.WEDGE_TIP / 2
    return blades_axial("upper_x", force_n, x_tip, 0.0)


# ---------------------------------------------------------------------------
# C4: grip force under the torque cap
# ---------------------------------------------------------------------------

C4_RANGE_N = (5.0, 15.0)
CLOTH_LAYER_MM = 0.919  # the flex training cloth's thickness (decision 028 scene, emp256_m0.5_2k)


def c4_force(layers=(0, 1, 2, 3, 4, 5)) -> dict:
    """Pad force = k_x (overtravel + bundle thickness) while the grip flexure is before its stop."""
    import json

    k = P.k("upper_x")
    stop = P.BLADE["upper_x"]["travel"]
    s = json.loads((am.REPO_ROOT / "models" / "servos.json").read_text())
    stall = float(s["servos"]["STS3215"]["derived"]["stall_torque_N_m"])
    cap = float(s["servos"]["STS3215"]["derived"]["capped_torque_N_m"])
    rows = []
    for n in layers:
        t = n * CLOTH_LAYER_MM
        d = P.OVERTRAVEL_CMD + t
        f = k * d if d <= stop else None
        torque = f * P.R_PITCH / 1000 if f is not None else None
        rows.append({"layers": n, "bundle_mm": round(t, 3), "flexure_mm": round(d, 3),
                     "pad_force_N": None if f is None else round(f, 3),
                     "servo_torque_N_m": None if torque is None else round(torque, 4),
                     "frac_of_cap": None if torque is None else round(torque / cap, 4),
                     "in_range": f is not None and C4_RANGE_N[0] <= f <= C4_RANGE_N[1]})
    max_bundle = stop - P.OVERTRAVEL_CMD
    return {"k_N_per_mm": round(k, 4), "overtravel_mm": P.OVERTRAVEL_CMD, "stop_mm": stop, "rows": rows,
            "max_bundle_before_stop_mm": round(max_bundle, 3),
            "max_bundle_in_range_mm": round(min(max_bundle, C4_RANGE_N[1] / k - P.OVERTRAVEL_CMD), 3),
            "cap_N_m": cap, "stall_N_m": stall, "force_at_cap_N": round(cap / (P.R_PITCH / 1000), 1),
            "pass_up_to_layers": max(r["layers"] for r in rows if r["in_range"])}


def grip_limit(force_limit_n: float, layers=(0, 1, 2, 3, 4, 5), bundles_mm=()) -> dict:
    """C4 and the z-blades with the gripper servo's torque limit at force_limit_n at the pads (decision 049; Connor,
    7 Dec, answers 15 and 17). Below the limit the grip flexure sets the force, k_x (overtravel + bundle); at it the
    servo stalls and the force stays at the limit, the flexure deflected limit / k_x, the horn short of its command by
    the rest of (overtravel + bundle). Rows per layer count of the training cloth and per given bundle thickness.
    Without the limit a bundle from 4.8 mm puts the flexure on its stop and the servo's loop sets the force (up to the
    variant's cap), so that row's without-limit force is None."""
    k = P.k("upper_x")
    stop = P.BLADE["upper_x"]["travel"]
    flex_lim = force_limit_n / k

    def row(bundle: float) -> dict:
        d = P.OVERTRAVEL_CMD + bundle
        free = k * d
        at = free >= force_limit_n
        f = force_limit_n if at else free
        # without the limit, from the flexure's stop the servo's loop sets the force (up to the 0.6 cap), not k_x d
        past = d >= stop - 1e-9
        return {"bundle_mm": round(bundle, 3), "pad_force_N": round(f, 3),
                "pad_force_without_limit_N": None if past else round(free, 3), "without_limit_flexure_at_stop": bool(past),
                "at_limit": bool(at), "flexure_mm": round(min(d, flex_lim), 3),
                "flexure_at_stop": bool(min(d, flex_lim) >= stop),
                "horn_short_of_command_mm": round(max(0.0, d - flex_lim), 3),
                "in_c4_range": bool(C4_RANGE_N[0] <= f <= C4_RANGE_N[1])}

    rows = [{"layers": n, **row(n * CLOTH_LAYER_MM)} for n in layers]
    worst = z_blades_under_grip("lower_z", force_limit_n)
    return {"force_limit_N": force_limit_n, "torque_limit_N_m": round(force_limit_n * P.R_PITCH / 1000.0, 6),
            "k_N_per_mm": round(k, 4), "bundle_at_limit_mm": round(flex_lim - P.OVERTRAVEL_CMD, 3),
            "flexure_at_limit_mm": round(flex_lim, 3), "flexure_stop_mm": stop, "rows": rows,
            "bundles": [row(float(b)) for b in bundles_mm],
            "lower_blade_frac_euler_worst": worst["compression_frac_euler"], "lower_blade_worst_line": worst["force_line"],
            "lower_blade_frac_euler_by_line": {ln: r["compression_frac_euler"] for ln, r in z_blades_every_line("lower_z", force_limit_n).items()},
            "upper_blade_frac_euler_worst": z_blades_under_grip("upper_z", force_limit_n)["compression_frac_euler"]}


# ---------------------------------------------------------------------------
# C5: mass against today's jaws
# ---------------------------------------------------------------------------


def _voxel_occupancy(tris: np.ndarray, h: float) -> tuple[np.ndarray, float]:
    """Inside voxels of a closed mesh (mm) at pitch h by ray parity along z. Array size from the mesh bounds."""
    lo = tris.reshape(-1, 3).min(0) - 2 * h
    hi = tris.reshape(-1, 3).max(0) + 2 * h
    n = np.ceil((hi - lo) / h).astype(int)
    if int(np.prod(n)) > 60_000_000:
        raise ValueError(f"voxel grid too large: {n}")
    # ray columns shifted off the grid by an odd fraction of a voxel, so no ray runs exactly along a mesh edge
    # (a ray through a shared edge would count in neither or both triangles and break the parity)
    sx, sy = lo[0] + 0.0137 * h, lo[1] + 0.0291 * h
    xs = sx + (np.arange(n[0]) + 0.5) * h
    ys = sy + (np.arange(n[1]) + 0.5) * h
    toggle = np.zeros((n[0], n[1], n[2] + 1), dtype=np.int8)
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    tmin, tmax = tris[:, :, :2].min(1), tris[:, :, :2].max(1)
    i0 = np.clip(np.ceil((tmin[:, 0] - sx) / h - 0.5).astype(int), 0, n[0])
    i1 = np.clip(np.floor((tmax[:, 0] - sx) / h - 0.5).astype(int), -1, n[0] - 1)
    j0 = np.clip(np.ceil((tmin[:, 1] - sy) / h - 0.5).astype(int), 0, n[1])
    j1 = np.clip(np.floor((tmax[:, 1] - sy) / h - 0.5).astype(int), -1, n[1] - 1)
    for t in range(len(tris)):
        if i1[t] < i0[t] or j1[t] < j0[t]:
            continue
        gx, gy = np.meshgrid(xs[i0[t]:i1[t] + 1], ys[j0[t]:j1[t] + 1], indexing="ij")
        v0, v1 = b[t, :2] - a[t, :2], c[t, :2] - a[t, :2]
        den = v0[0] * v1[1] - v1[0] * v0[1]
        if abs(den) < 1e-14:
            continue
        px, py = gx - a[t, 0], gy - a[t, 1]
        u = (px * v1[1] - v1[0] * py) / den
        v = (v0[0] * py - px * v0[1]) / den
        inside = (u >= 0) & (v >= 0) & (u + v < 1)
        if not inside.any():
            continue
        z = a[t, 2] + u * (b[t, 2] - a[t, 2]) + v * (c[t, 2] - a[t, 2])
        k = np.clip(np.ceil((z - lo[2]) / h - 0.5).astype(int), 0, n[2])
        ii, jj = np.nonzero(inside)
        np.add.at(toggle, (ii + i0[t], jj + j0[t], k[inside]), 1)
    occ = (np.cumsum(toggle, axis=2)[:, :, :-1] % 2).astype(bool)
    return occ, h


def print_volume_equiv_cm3(tris: np.ndarray, walls: int = P.WALLS, line_w: float = P.LINE_W, infill: float = P.INFILL,
                           h: float = 0.25) -> dict:
    """Solid-equivalent printed volume: material within the wall thickness of the surface is solid, the rest
    is infill. A voxel estimate (no top/bottom layer count, no slicer); both jaws get the same model."""
    from scipy.ndimage import distance_transform_edt

    occ, h = _voxel_occupancy(tris, h)
    d = distance_transform_edt(occ) * h
    shell = occ & (d <= walls * line_w)
    core = occ & ~shell
    v = h**3 / 1000.0
    return {"solid_cm3": round(occ.sum() * v, 3), "shell_cm3": round(shell.sum() * v, 3),
            "equiv_cm3": round((shell.sum() + infill * core.sum()) * v, 3)}


def stock_jaw_tris() -> dict[str, np.ndarray]:
    """Today's printed jaws (mm): the gripper body (shell 0 of Fixed_Jaw.STL, the camera mount is shell 1,
    a separate part) and the moving jaw."""
    fj = am.stl_triangles((am.asset_dir("left") / "left_Fixed_Jaw.STL").read_bytes())
    ids = am.shell_ids(fj)
    vols = [am.mesh_mass_properties(fj[ids == k]).volume_m3 for k in range(ids.max() + 1)]
    body = fj[ids == int(np.argmax(vols))]
    mj = am.stl_triangles((am.asset_dir("left") / "left_Moving_Jaw.STL").read_bytes())
    return {"stock_body": body * 1000.0, "stock_moving_jaw": mj * 1000.0}


C5_LIMIT = 1.20


def c5_mass(with_print_estimate: bool = True) -> dict:
    from . import model as M

    rho_p, rho_t = P.PETG_DENSITY_G_CM3, P.TPU_DENSITY_G_CM3
    new_parts = [n for names in M.LINK_PARTS.values() for n in names]
    hw = M.hardware_items()
    hw_g = sum(g for items in hw.values() for _, g, _ in items)
    rows, new_solid_g, new_print_g = [], 0.0, 0.0
    for n in new_parts:
        rho = rho_p if G.spec(n).material == "PETG" else rho_t
        vol = am.mesh_mass_properties(tris_mm(n) / 1000.0).volume_m3 * 1e6
        row = {"part": n, "material": G.spec(n).material, "solid_cm3": round(vol, 3), "solid_g": round(vol * rho, 2)}
        new_solid_g += vol * rho
        if with_print_estimate:
            pe = print_volume_equiv_cm3(tris_mm(n))
            row["print_equiv_cm3"] = pe["equiv_cm3"]
            row["print_g"] = round(pe["equiv_cm3"] * rho, 2)
            new_print_g += pe["equiv_cm3"] * rho
        rows.append(row)
    stock = []
    stock_solid_g, stock_print_g = 0.0, 0.0
    for n, t in stock_jaw_tris().items():
        vol = am.mesh_mass_properties(t / 1000.0).volume_m3 * 1e6
        row = {"part": n, "material": "PETG (same model)", "solid_cm3": round(vol, 3), "solid_g": round(vol * rho_p, 2)}
        stock_solid_g += vol * rho_p
        if with_print_estimate:
            pe = print_volume_equiv_cm3(t)
            row["print_equiv_cm3"] = pe["equiv_cm3"]
            row["print_g"] = round(pe["equiv_cm3"] * rho_p, 2)
            stock_print_g += pe["equiv_cm3"] * rho_p
        stock.append(row)
    out = {
        "basis": "new printed parts + all new screws and nuts (steel prior) vs today's printed jaws only (body + moving "
                 "jaw, no screws, no camera mount): the harshest like-for-like comparison",
        "new_parts": rows, "stock_parts": stock, "new_hardware_g": round(hw_g, 2),
        "solid": {"new_g": round(new_solid_g + hw_g, 2), "stock_g": round(stock_solid_g, 2),
                  "ratio": round((new_solid_g + hw_g) / stock_solid_g, 4)},
    }
    out["solid"]["pass"] = bool(out["solid"]["ratio"] <= C5_LIMIT)
    if with_print_estimate:
        out["print"] = {"walls": P.WALLS, "line_w_mm": P.LINE_W, "infill": P.INFILL,
                        "new_g": round(new_print_g + hw_g, 2), "stock_g": round(stock_print_g, 2),
                        "ratio": round((new_print_g + hw_g) / stock_print_g, 4)}
        out["print"]["pass"] = bool(out["print"]["ratio"] <= C5_LIMIT)
    return out


# ---------------------------------------------------------------------------
# C6: overhangs in the print orientation, on the STL
# ---------------------------------------------------------------------------

OVERHANG_DEG = 45.0  # faces leaning more than this from vertical, facing down, need support (common FDM rule; prior)
BED_TOL_MM = 0.05


def print_rotation(name: str) -> np.ndarray:
    from build123d import Location, Rot

    loc = Rot(*G.spec(name).print_rot)
    cols = [np.array(tuple((loc * Location(tuple(float(v) for v in e))).position)) for e in np.eye(3)]
    return np.stack(cols, axis=1)


def functional_mask(name: str, tris: np.ndarray) -> np.ndarray:
    """Facets (in F, mm) on functional faces: grip, wedge, pad and pocket faces near the tips, gear teeth,
    sliding rails; pads and carriers entirely."""
    c = tris.mean(1)
    x, y, z = c[:, 0], c[:, 1], c[:, 2]
    if name in ("lower_pad", "upper_pad", "carrier", "carrier_sensor"):
        return np.ones(len(tris), bool)
    if name in ("lower_finger", "upper_finger"):
        return z >= min(P.LOWER_PAD_Z[0], P.UPPER_PAD_Z[0]) - 0.5
    if name == "pinion":
        r = np.hypot(x - P.SERVO_AXIS_X, z - P.SERVO_AXIS_Z)
        return (r >= P.R_ROOT - 0.05) & (y <= P.GEAR_Y[1] + 0.01)
    if name == "carriage":
        teeth = (y >= P.GEAR_Y[0] - 0.01) & (y <= P.GEAR_Y[1] + 0.01) & (z <= G.rack_z()[2] + 0.05)
        rails = (np.abs(y) >= P.BAR_INNER_Y - 0.01) & (np.abs(y) <= P.DECK_HALF_Y + 0.51) & (z <= P.GROOVE_Z[1] + 0.05)
        return teeth | rails
    if name == "deck":
        return np.abs(y) >= P.BAR_INNER_Y - 0.01
    return np.zeros(len(tris), bool)


def c6_overhangs() -> dict:
    out = {}
    lim = -math.cos(math.radians(OVERHANG_DEG)) - 1e-3
    for sp in G.PARTS:
        if sp.name == "base":
            continue  # the upstream body, printed as upstream prints it
        t = tris_mm(sp.name)
        r = print_rotation(sp.name)
        tp = t @ r.T
        n = np.cross(tp[:, 1] - tp[:, 0], tp[:, 2] - tp[:, 0])
        area = 0.5 * np.linalg.norm(n, axis=1)
        nz = n[:, 2] / np.maximum(2 * area, 1e-12)
        bed = tp[:, :, 2].min() + BED_TOL_MM
        over = (nz < lim) & (tp[:, :, 2].max(1) > bed)
        func = functional_mask(sp.name, t)
        out[sp.name] = {"print_rot_deg": list(sp.print_rot), "overhang_mm2": round(float(area[over].sum()), 2),
                        "functional_overhang_mm2": round(float(area[over & func].sum()), 3),
                        "functional_area_mm2": round(float(area[func].sum()), 1)}
    out["pass"] = all(v["functional_overhang_mm2"] <= 0.5 for k, v in out.items() if isinstance(v, dict))
    return out


# ---------------------------------------------------------------------------
# Interference over the stroke (build123d booleans on the placed solids)
# ---------------------------------------------------------------------------


def interference(gaps=(0.0, 12.0, 24.0, 36.0, 48.0)) -> dict:
    """Overlap volume (mm^3) between every moving part and every fixed part, and pinion vs carriage, at each gap."""
    fixed = [p.name for p in G.PARTS if not p.moves and not p.optional and p.name != "pinion"]
    moving = [p.name for p in G.PARTS if p.moves and not p.optional]
    rows = []
    for g in gaps:
        pin = G.placed("pinion", gap=g)
        for m in moving:
            sm = G.placed(m, gap=g)
            for f in fixed + ["pinion"]:
                sf = pin if f == "pinion" else G.placed(f, gap=g)
                v = (sm & sf).volume
                rows.append({"gap_mm": g, "moving": m, "fixed": f, "overlap_mm3": round(float(v), 4)})
    worst = max(rows, key=lambda r: r["overlap_mm3"])
    return {"rows": rows, "worst": worst, "pass": worst["overlap_mm3"] <= 0.01}


def interference_closing() -> dict:
    """Overlap (mm^3) at the closing command on nothing: the pads touch (gap 0) and the grip flexure takes the
    4 mm past contact, so the carriage, the pinion and the upper finger's root block (it is screwed to the
    carriage) sit 4 mm further on. The root block is the upper finger below its grip-flexure blades; its head
    stays at gap 0 (covered by interference at gap 0). The blades between them are not redrawn."""
    from build123d import Box, Pos

    defl = -P.OVERTRAVEL_CMD
    fixed = [p.name for p in G.PARTS if not p.moves and not p.optional and p.name != "pinion"]
    z_root = P.BRIDGE_Z[1] + G.UPPER_BLOCK_T
    big = 400.0
    clip = Pos(0, 0, z_root - big / 2) * Box(big, big, big)
    root = Pos(defl, 0, 0) * (G.built("upper_finger") & clip)
    movers = {"carriage": G.placed("carriage", gap=0.0, grip_defl=defl), "upper_finger_root": root}
    pin = G.placed("pinion", gap=0.0, grip_defl=defl)
    rows = []
    for mname, sm in movers.items():
        for f in fixed + ["pinion"]:
            sf = pin if f == "pinion" else G.placed(f, gap=0.0)
            rows.append({"moving": mname, "fixed": f, "overlap_mm3": round(float((sm & sf).volume), 4)})
    worst = max(rows, key=lambda r: r["overlap_mm3"])
    return {"grip_defl_mm": defl, "root_top_z_mm": z_root, "root_volume_mm3": round(float(root.volume), 1),
            "rows": rows, "worst": worst, "pass": worst["overlap_mm3"] <= 0.01}
