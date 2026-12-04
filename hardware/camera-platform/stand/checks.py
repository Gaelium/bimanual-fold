"""The checks of decision 032's stand: structure, kinematic mount, clearance, placeholder fit, printability, cut list
and BOM. build.py --checks runs them all and writes results/checks.json (and, with --record, a registry line).
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

from . import clearance as C
from . import geometry as G
from . import mount as M
from . import params as P
from . import parts_dims as D
from . import structure as S

# Per-contact seating errors (normal to each contact) for the image-error table: 1 um and 3.74 um (the larger of the
# two RMS repeatabilities Kim, Slocum & Scott 2022 measured on a steel-ball headplate, params.SOURCES["kim_2022"]),
# 10 um and 50 um (worn or compliant printed seats; Slocum 2010's ranges, params.SOURCES["slocum_2010"]).
SIGMAS_M = (1e-6, 3.74e-6, 10e-6, 50e-6)
BED_STEP_DEG = 1.0


# ---------------------------------------------------------------------------
# Printability
# ---------------------------------------------------------------------------


def _triangles(solid, tol_mm: float = 0.05) -> np.ndarray:
    v, f = solid.tessellate(tol_mm, 0.2)
    V = np.array([[p.X, p.Y, p.Z] for p in v], float)
    return V[np.asarray(f, int)]


def overhangs(tri: np.ndarray, max_deg: float = P.OVERHANG_MAX_DEG, bed_tol_mm: float = 0.2) -> np.ndarray:
    """Mask of downward faces more than max_deg from vertical (normal z < -sin(max_deg)), not on the bed (z = 0)."""
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    a = np.linalg.norm(n, axis=1)
    ok = a > 1e-12
    nz = np.zeros(len(tri))
    nz[ok] = n[ok, 2] / a[ok]
    on_bed = tri[:, :, 2].max(axis=1) < bed_tol_mm
    return ok & (nz < -math.sin(math.radians(max_deg))) & ~on_bed


def _areas(tri: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2


def _boxes_to_print(bridges, T: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    out = []
    for lo, hi in bridges:
        c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)
        q = c @ T[:3, :3].T + T[:3, 3]
        out.append((q.min(0), q.max(0)))
    return out


def min_square_bed_mm(tri: np.ndarray) -> float:
    """Smallest square bed side (mm) the part's footprint fits on, over rotations about z."""
    xy = tri.reshape(-1, 3)[:, :2]
    best = math.inf
    for a in np.radians(np.arange(0.0, 90.0, BED_STEP_DEG)):
        c, s = math.cos(a), math.sin(a)
        r = xy @ np.array([[c, -s], [s, c]])
        best = min(best, float(max(np.ptp(r[:, 0]), np.ptp(r[:, 1]))))
    return best


def printability(printed=None) -> dict:
    """Every printed part in its print pose: the downward faces steeper than OVERHANG_MAX_DEG must lie in the part's
    declared bridge regions (hole and pocket roofs), the part must rest on the bed, and its footprint's bed size."""
    from . import parts as PT

    printed = printed if printed is not None else PT.printed_parts()
    rows, all_ok = [], True
    for p in printed:
        T = PT.print_transform(p)
        tri = _triangles(PT.to_print(p))
        zmin = float(tri[:, :, 2].min())
        bed_area = float(_areas(tri[(tri[:, :, 2].max(axis=1) < 0.2)]).sum())
        over = overhangs(tri)
        cent = tri[over].mean(axis=1)
        inside = np.zeros(len(cent), bool)
        for lo, hi in _boxes_to_print(p.bridges, T):
            inside |= np.all((cent >= lo - 1e-6) & (cent <= hi + 1e-6), axis=1)
        a = _areas(tri[over])
        spans = [float(min(hi[0] - lo[0], hi[1] - lo[1])) for lo, hi in _boxes_to_print(p.bridges, T)]
        ok = bool(abs(zmin) < 1e-6 and bed_area > 1.0 and not np.any(~inside))
        all_ok &= ok
        rows.append({"part": p.name, "qty": p.qty, "ok": ok, "bed_contact_mm2": round(bed_area, 1),
                     "overhang_area_mm2": round(float(a.sum()), 2), "overhang_outside_bridges_mm2": round(float(a[~inside].sum()), 2),
                     "bridge_regions": len(p.bridges), "widest_bridge_region_mm": round(max(spans), 1) if spans else 0.0,
                     "min_square_bed_mm": round(min_square_bed_mm(tri), 1), "orientation": p.note})
    return {"max_overhang_deg_from_vertical": P.OVERHANG_MAX_DEG, "all_ok": all_ok,
            "largest_min_square_bed_mm": max(r["min_square_bed_mm"] for r in rows), "rows": rows,
            "settings": P.PRINT}


# ---------------------------------------------------------------------------
# Mount, stack, fasteners
# ---------------------------------------------------------------------------


def mount_report() -> dict:
    lay = M.layout()
    con = M.check_constraint()
    stiff = M.coupling_stiffness(P.DESIGN_PRELOAD_N)
    err = [M.image_error(s) for s in SIGMAS_M]
    st = G.stack()
    a = D.adapter()
    plate_lo, plate_hi = (np.asarray(v) for v in a["plate"])
    r = P.BALL_D / 2
    pairs = lay["pairs"]
    # each pair ball sits in the plate (its socket under the face) with plate material around it in x and y
    inset = [float(min(p[0] - plate_lo[0], plate_hi[0] - p[0], p[1] - plate_lo[1], plate_hi[1] - p[1]) - r) for p in pairs]
    magnet_floor = [float(plate_hi[2] - ((pairs[2 * k][2] + pairs[2 * k + 1][2]) / 2 + r) - P.MAGNET_T) for k in range(3)]
    return {
        "layout": {"cradle_balls_m": np.round(lay["balls"], 5).tolist(), "vee_pairs_m": np.round(pairs, 5).tolist(),
                   "groove_axes": np.round(lay["axes"], 4).tolist(), "incentre_m": np.round(lay["incentre"], 5).tolist()},
        "constraint": con, "stiffness": stiff, "image_error": err,
        "stack": {k: (round(v, 5) if isinstance(v, float) else [round(x, 5) for x in v]) for k, v in st.items()},
        "pair_ball_wall_mm": round(min(inset) * 1000, 2),
        "magnet_pocket_above_pairs_mm": round(min(magnet_floor) * 1000 + P.MAGNET_T * 1000, 2),
        "magnet_thickness_mm": P.MAGNET_T * 1000,
        "repeatability": "UNVERIFIED for this printed coupling: steel balls in steel-ball vees as Kim, Slocum & Scott "
                         "2022 (3.06 / 3.74 um RMS) but seated in PETG sockets; hardware check H2",
    }


def m2_engagement_mm() -> float:
    return round((P.M2_SCREW_LEN - P.CRADLE_WALL_T) * 1000, 2)


# ---------------------------------------------------------------------------
# Cut list and BOM
# ---------------------------------------------------------------------------


def bom_check(path: Path) -> dict:
    rows = list(csv.DictReader(path.open()))
    bought = [r for r in rows if r["kind"].startswith("bought")]
    priced = [r for r in bought if r["price"] not in ("", None)]
    unpriced = [r["item"] for r in bought if r["price"] in ("", None)]
    bad = [r["item"] for r in priced if not (r["link"].startswith("https://") and r["vendor"] and r["fetched"])]
    total = round(sum(float(r["cost"]) for r in priced if r["cost"] and r["currency"] == "CAD" and r["kind"] == "bought"), 2)
    filament = round(sum(float(r["filament_g"]) for r in rows if r["filament_g"]), 1)
    return {"rows": len(rows), "bought_rows": len(bought), "priced": len(priced), "unpriced_UNVERIFIED": unpriced,
            "priced_rows_missing_link_vendor_or_date": bad, "total_priced_cad": total,
            "total_excludes": "the UNVERIFIED rows, the weighted-base fallback's feet, the camera and its cable",
            "filament_g": filament}


# ---------------------------------------------------------------------------
# Everything
# ---------------------------------------------------------------------------


def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return _clean(x.tolist())
    return x


def run_all(cut_list: list[dict], bom: Path, motions: dict | None) -> dict:
    env = C.envelope_check()
    fit = C.placeholder_fit()
    out = {
        "structure": S.report(),
        "screening": S.screening(),
        "mount": mount_report(),
        "m2_thread_in_camera_mm": m2_engagement_mm(),
        "m2_max_engagement_mm": 2.3,
        "envelope": {k: v for k, v in env.items() if k != "rows"},
        "envelope_closest": sorted(env["rows"], key=lambda r: min(r["slack_beyond_margin_m"].values()))[:6],
        "placeholder_fit": fit,
        "motions": motions,
        "printability": printability(),
        "cut_list_ok": all(c["fits"] for c in cut_list),
        "cut_list": cut_list,
        "bom": bom_check(bom),
        "fasteners": D.fastener_counts(),
        "disturbance": {"table_accel_m_s2": P.DISTURBANCE_ACCEL, "force_at_camera_n": P.DISTURBANCE_FORCE,
                        "status": "design inputs, not measured: 1 m/s^2 of table acceleration and a 1 N push at the camera"},
    }
    return _clean(out)
