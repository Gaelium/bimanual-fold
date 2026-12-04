"""The stand's layout (decision 032): members, gusset plates, printed blocks and their boxes, in the zone frame (m).

One source for the CAD (parts.py), the frame model (structure.py) and the clearance checks (clearance.py).

Layout. A braced box tower stands in decision 008's footprint column (x +-0.15, y 0.55-0.85): four 2020 posts
(1000 mm stock) on a base frame of 2020 rails lying on the table, a top frame of the same, and one 2020 diagonal
in each of the four walls, from a bottom corner to the opposite post at DIAG_TOP_Z. Every joint is a flat printed
PETG gusset plate on the wall's outer face, M3 screws into printed sliding keys in the slots. A 2040 boom on edge
rests on the two top cross rails and runs forward over the shirt to the camera; a printed adapter grips its front
end and holds the vee half of a three-groove kinematic coupling; the printed cradle carries the ZED Mini by its two
M2 holes and the three coupling balls.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import params as P

# ---------------------------------------------------------------------------
# Members
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Member:
    name: str
    profile: str  # "2020" or "2040"
    p0: tuple[float, float, float]  # centreline ends (m)
    p1: tuple[float, float, float]
    side: tuple[float, float, float]  # unit normal of one face pair (local y); local z = x cross y
    stock: str  # params.STOCK key
    wall: str = ""  # "L", "R", "F", "B" for diagonals (the wall they brace)
    kind: str = ""  # post, rail, cross, diagonal, boom

    @property
    def length(self) -> float:
        return float(np.linalg.norm(np.subtract(self.p1, self.p0)))

    @property
    def size(self) -> tuple[float, float]:
        """(width along `side`, depth along local z) of the section (m)."""
        return (P.SQ, P.SQ) if self.profile == "2020" else (P.SQ, 2 * P.SQ)

    def axes(self) -> np.ndarray:
        """Rows: local x (along the member), y (`side`), z."""
        x = np.subtract(self.p1, self.p0)
        x = x / np.linalg.norm(x)
        y = np.asarray(self.side, float)
        y = y - (y @ x) * x
        y = y / np.linalg.norm(y)
        return np.vstack([x, y, np.cross(x, y)])


def _wall_frames() -> dict[str, dict]:
    """Each wall's plane: u and v axes (in-plane), outer normal n, and the plane's coordinate along n."""
    X, YF, YB = P.X_POST, P.Y_FRONT, P.Y_BACK
    return {
        "L": {"u": (0, 1, 0), "v": (0, 0, 1), "n": (-1, 0, 0), "at": -X, "posts": (YF, YB)},
        "R": {"u": (0, 1, 0), "v": (0, 0, 1), "n": (1, 0, 0), "at": X, "posts": (YF, YB)},
        "F": {"u": (1, 0, 0), "v": (0, 0, 1), "n": (0, -1, 0), "at": YF, "posts": (-X, X)},
        "B": {"u": (1, 0, 0), "v": (0, 0, 1), "n": (0, 1, 0), "at": YB, "posts": (-X, X)},
    }


WALLS = _wall_frames()
Z_BASE_C = sum(P.Z_BASE) / 2
Z_TOP_C = sum(P.Z_TOP) / 2
Z_BOOM_C = sum(P.BOOM_Z) / 2

# Each wall's diagonal: (u at the bottom, u at the top) -- the bottom ends sit at the right-back, left-back and
# left-front corners so that the four walls' diagonals turn alternately (no net twist of the tower under load).
DIAGONALS = {"L": (P.Y_BACK, P.Y_FRONT), "R": (P.Y_BACK, P.Y_FRONT), "F": (-P.X_POST, P.X_POST), "B": (P.X_POST, -P.X_POST)}


def _wall_point(w: str, u: float, v: float) -> tuple[float, float, float]:
    f = WALLS[w]
    p = np.asarray(f["u"], float) * u + np.asarray(f["v"], float) * v + np.abs(np.asarray(f["n"], float)) * f["at"]
    return tuple(float(c) for c in p)


def members() -> list[Member]:
    X, YF, YB, h = P.X_POST, P.Y_FRONT, P.Y_BACK, P.SQ / 2
    out: list[Member] = []
    for sx, s in ((-1, "L"), (1, "R")):
        for y, t in ((YF, "F"), (YB, "B")):
            out.append(Member(f"post_{t}{s}", "2020", (sx * X, y, P.Z_POST[0]), (sx * X, y, P.Z_POST[1]), (1, 0, 0),
                              "2020x1000", kind="post"))
        out.append(Member(f"rail_base_{s}", "2020", (sx * X, P.Y_RAIL[0], Z_BASE_C), (sx * X, P.Y_RAIL[1], Z_BASE_C), (1, 0, 0),
                          "2020x330", kind="rail"))
        out.append(Member(f"rail_top_{s}", "2020", (sx * X, P.Y_RAIL[0], Z_TOP_C), (sx * X, P.Y_RAIL[1], Z_TOP_C), (1, 0, 0),
                          "2020x330", kind="rail"))
    for y, t in ((YF, "F"), (YB, "B")):
        for z, lvl in ((Z_BASE_C, "base"), (Z_TOP_C, "top")):
            out.append(Member(f"cross_{lvl}_{t}", "2020", (-X + h, y, z), (X - h, y, z), (0, 1, 0), "2020x200", kind="cross"))
    for w, (u0, u1) in DIAGONALS.items():
        p0, p1 = _wall_point(w, u0, Z_BASE_C), _wall_point(w, u1, P.DIAG_TOP_Z)
        out.append(Member(f"diag_{w}", "2020", p0, p1, WALLS[w]["n"], "2020x1000", wall=w, kind="diagonal"))
    out.append(Member("boom", "2040", (P.X_BOOM, P.BOOM_Y[1], Z_BOOM_C), (P.X_BOOM, P.BOOM_Y[0], Z_BOOM_C), (1, 0, 0),
                      "2040x1060", kind="boom"))
    return out


def member(name: str) -> Member:
    return next(m for m in members() if m.name == name)


def host_boxes(exclude: str = "") -> list["Box"]:
    """Boxes of every member but the diagonals (the hosts a diagonal is cut against)."""
    return [member_box(m) for m in members() if m.kind != "diagonal" and m.name != exclude]


# ---------------------------------------------------------------------------
# Boxes (oriented), for clearance and containment
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Box:
    name: str
    centre: tuple[float, float, float]
    half: tuple[float, float, float]
    R: tuple[tuple[float, float, float], ...] = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))  # world_from_box

    def corners(self) -> np.ndarray:
        s = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], float)
        return np.asarray(self.centre) + (s * np.asarray(self.half)) @ np.asarray(self.R).T

    def grid(self, step: float) -> np.ndarray:
        """Points on a grid through the box (faces included), spacing <= step."""
        axes = [np.linspace(-h, h, max(2, int(math.ceil(2 * h / step)) + 1)) for h in self.half]
        g = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        return np.asarray(self.centre) + g @ np.asarray(self.R).T

    def contains(self, pts: np.ndarray, tol: float = 1e-6) -> np.ndarray:
        local = (np.atleast_2d(pts) - np.asarray(self.centre)) @ np.asarray(self.R)
        return np.all(np.abs(local) <= np.asarray(self.half) + tol, axis=1)


def member_box(m: Member) -> Box:
    ax = m.axes()
    w, d = m.size
    c = (np.asarray(m.p0) + np.asarray(m.p1)) / 2
    return Box(m.name, tuple(float(v) for v in c), (m.length / 2, w / 2, d / 2), tuple(tuple(float(v) for v in r) for r in ax.T))


def aabb(name: str, a, b) -> Box:
    """The axis-aligned box spanned by two opposite corners, given in any order (half-sizes always >= 0)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    return Box(name, tuple(float(v) for v in (lo + hi) / 2), tuple(float(v) for v in (hi - lo) / 2))


# ---------------------------------------------------------------------------
# Gusset plates (flat, on the walls' outer faces)
# ---------------------------------------------------------------------------


@dataclass
class Gusset:
    name: str
    wall: str
    outline_uv: np.ndarray  # convex polygon (m) in the wall's (u, v)
    holes_uv: list[tuple[float, float, str]] = field(default_factory=list)  # (u, v, member)

    def to_world(self, uv: np.ndarray, off: float = 0.0) -> np.ndarray:
        """Points on the plate's inner face (off = 0) or `off` outward from it."""
        f = WALLS[self.wall]
        u, v, n = (np.asarray(f[k], float) for k in ("u", "v", "n"))
        base = np.abs(n) * f["at"] + n * (P.SQ / 2 + off)
        uv = np.atleast_2d(uv)
        return base + uv[:, :1] * u + uv[:, 1:2] * v

    def box(self) -> Box:
        pts = np.vstack([self.to_world(self.outline_uv, 0.0), self.to_world(self.outline_uv, P.GUSSET_T)])
        return aabb(self.name, pts.min(0), pts.max(0))


def _hull(pts: np.ndarray) -> np.ndarray:
    """Convex hull (counter-clockwise) of 2-D points (monotone chain)."""
    pts = np.unique(np.round(np.asarray(pts, float), 9), axis=0)
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(tuple(p))
    for p in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(tuple(p))
    return np.array(lower[:-1] + upper[:-1])


def _rect(u0, u1, v0, v1) -> np.ndarray:
    return np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]], float)


def diagonal_clear_t(w: str) -> tuple[float, float]:
    """Along a wall's diagonal centreline (m from its bottom end), where its 20 mm band first clears the hosts at
    each end: (from the bottom, from the top)."""
    m = member(f"diag_{w}")
    f = WALLS[w]
    u_ax, v_ax = np.asarray(f["u"], float), np.asarray(f["v"], float)
    p0, p1 = np.asarray(m.p0), np.asarray(m.p1)
    L = float(np.linalg.norm(p1 - p0))
    d = (p1 - p0) / L
    du, dv = float(d @ u_ax), float(d @ v_ax)
    perp = np.array([-dv, du])  # in-plane normal of the band
    hosts = [b for b in host_boxes() if b.name != "boom"]
    n = np.abs(np.asarray(f["n"], float))

    def clear(t: float) -> bool:
        c = p0 + d * t
        cu, cv = float(c @ u_ax), float(c @ v_ax)
        for e in (-1.0, 0.0, 1.0):
            q = np.array([cu, cv]) + e * perp * P.SQ / 2
            pw = u_ax * q[0] + v_ax * q[1] + n * f["at"]
            if any(b.contains(pw[None, :], tol=-1e-9)[0] for b in hosts):
                return False
        return True

    ts = np.linspace(0, L, 2001)
    ok = np.array([clear(t) for t in ts])
    return float(ts[np.argmax(ok)]), float(L - ts[len(ts) - 1 - np.argmax(ok[::-1])])


def gussets() -> list[Gusset]:
    """One plate per wall corner (16); the four corners where a diagonal ends also cover its end."""
    out = []
    S, h, G = P.SQ, P.SQ / 2, P.GUSSET_STRIP
    for w, f in WALLS.items():
        ua, ub = f["posts"]
        # the rails of this wall: side walls carry the side rails (y 0.57-0.845), front/back the cross rails (between)
        side = w in ("L", "R")
        diag = member(f"diag_{w}")
        du0, du1 = DIAGONALS[w]
        tb, tt = diagonal_clear_t(w)
        for upost in (ua, ub):
            inward = 1.0 if upost == min(ua, ub) else -1.0
            for lvl, (z0, z1) in (("bottom", P.Z_BASE), ("top", P.Z_TOP)):
                rail_c = (z0 + z1) / 2
                post_v = (z1, z1 + G) if lvl == "bottom" else (z0 - G, z0)
                strips = [_rect(upost - h, upost + h, *post_v)]
                holes = [(upost, post_v[0] + 0.02 if lvl == "bottom" else post_v[1] - 0.02, "post"),
                         (upost, post_v[0] + 0.05 if lvl == "bottom" else post_v[1] - 0.05, "post")]
                if side:
                    r = sorted((upost - h, upost + inward * G))
                    strips.append(_rect(r[0], r[1], z0, z1))
                    holes += [(upost + inward * 0.030, rail_c, "rail"), (upost + inward * 0.060, rail_c, "rail")]
                else:
                    r = sorted((upost + inward * h, upost + inward * (h + G)))
                    strips.append(_rect(r[0], r[1], z0, z1))
                    strips.append(_rect(upost - h, upost + h, z0, z1))  # the side rail's end face (no hole)
                    holes += [(upost + inward * (h + 0.015), rail_c, "cross"), (upost + inward * (h + 0.050), rail_c, "cross")]
                # the diagonal's end at this corner
                at_bottom = lvl == "bottom" and abs(upost - du0) < 1e-9
                at_top = lvl == "top" and abs(upost - du1) < 1e-9
                if at_bottom or at_top:
                    p0, p1 = np.asarray(diag.p0), np.asarray(diag.p1)
                    L = float(np.linalg.norm(p1 - p0))
                    d3 = (p1 - p0) / L
                    d2 = np.array([d3 @ np.asarray(f["u"], float), d3 @ np.asarray(f["v"], float)])
                    o2 = np.array([p0 @ np.asarray(f["u"], float), p0 @ np.asarray(f["v"], float)])
                    t0, sgn = (tb, 1.0) if at_bottom else (L - tt, -1.0)
                    a = o2 + d2 * t0
                    b = o2 + d2 * (t0 + sgn * G)
                    perp = np.array([-d2[1], d2[0]]) * h
                    strips.append(np.array([a - perp, a + perp, b + perp, b - perp]))
                    for s_ in (0.015, 0.050):
                        q = o2 + d2 * (t0 + sgn * s_)
                        holes.append((float(q[0]), float(q[1]), "diagonal"))
                outline = _hull(np.vstack(strips))
                out.append(Gusset(f"gusset_{w}_{'lo' if upost == min(ua, ub) else 'hi'}_{lvl}", w, outline, holes))
    return out


# ---------------------------------------------------------------------------
# Camera, coupling, adapter, cradle, boom saddles (blocks for clearance; the CAD is in parts.py)
# ---------------------------------------------------------------------------


def camera_pose() -> dict:
    cam = P.camera()
    body = cam["body"]
    c = np.asarray(cam["pose"]["centre_m"], float)
    w, d, hgt = body["size_m"]  # width (baseline), depth (optical axis), height (zed.BODY_M order)
    return {"centre": c, "width": w, "depth": d, "height": hgt, "mass": body["mass_kg"],
            "R": np.asarray(cam["pose"]["R_world_from_camera"], float), "back_z": float(c[2] + d)}


def stack() -> dict:
    """Heights (m) of the camera / cradle / coupling / adapter stack (design)."""
    cp = camera_pose()
    r = P.BALL_D / 2
    top0 = cp["back_z"] + P.CAMERA_TOP_GAP  # cradle top plate underside
    top1 = top0 + P.CRADLE_TOP_T  # cradle top face
    zb = top1 + P.BALL_PROUD  # cradle ball centres
    c45 = math.cos(math.radians(P.VEE_HALF_ANGLE_DEG))
    zp = zb + P.BALL_D * c45  # vee-pair ball centres
    face = zp - P.PAIR_SUNK  # adapter lower face (the pair balls sit PAIR_SUNK inside it)
    return {"cradle_plate": (top0, top1), "ball_z": zb, "pair_z": zp, "adapter_face": face,
            "pair_offset": P.BALL_D * math.sin(math.radians(P.VEE_HALF_ANGLE_DEG)),
            "gap_ball_to_adapter": face - (zb + r), "gap_pair_to_cradle": (zp - r) - top1}


def placeholder_boxes() -> list[Box]:
    out = []
    for b in P.camera()["platform_keepout"]["boxes"]:
        out.append(Box(b["name"], tuple(b["centre_m"]), tuple(b["half_size_m"]), tuple(tuple(r) for r in b["R_world_from_box"])))
    return out


def printed_blocks() -> list[Box]:
    """Bounding boxes of the printed camera-end parts and the boom saddles (from parts.py's dimensions)."""
    from . import parts_dims as D

    return D.blocks()


def plug_allowance() -> list[Box]:
    """The USB-C plug and the first bend of its cable at either end of the camera (design allowance; the plug's
    overmould size is UNVERIFIED, and which end carries the port is UNVERIFIED, so both ends are reserved)."""
    cp = camera_pose()
    c = cp["centre"]
    out = []
    for s in (-1, 1):
        x0 = c[0] + s * cp["width"] / 2
        lo = (min(x0, x0 + s * 0.045), -0.012, cp["centre"][2] + 0.002)
        hi = (max(x0, x0 + s * 0.045), 0.012, P.BOOM_Z[0])
        out.append(aabb(f"usb_plug_{'left' if s < 0 else 'right'}", lo, hi))
    return out


def cable_route() -> list[Box]:
    """The cable after its strain relief: on top of the boom, then down the outer face of the back-left post."""
    X, YB = P.X_POST, P.Y_BACK
    return [aabb("cable_boom", (P.X_BOOM - 0.006, P.BOOM_Y[0], P.BOOM_Z[1]), (P.X_BOOM + 0.006, YB, P.BOOM_Z[1] + 0.008)),
            aabb("cable_top_rail", (-X, YB - 0.006, P.Z_TOP[1]), (P.X_BOOM - 0.006, YB + 0.006, P.Z_TOP[1] + 0.008)),
            aabb("cable_post", (-X - P.SQ / 2 - 0.008, YB - 0.006, 0.0), (-X - P.SQ / 2, YB + 0.006, P.Z_TOP[1]))]


def all_boxes(include_cable: bool = True) -> list[Box]:
    """Every solid of the stand, the camera and the cable (diagonals unclipped: conservative)."""
    cp = camera_pose()
    c = cp["centre"]
    cam = aabb("zed_mini", (c[0] - cp["width"] / 2, -cp["height"] / 2, c[2]), (c[0] + cp["width"] / 2, cp["height"] / 2, c[2] + cp["depth"]))
    out = [member_box(m) for m in members()] + [g.box() for g in gussets()] + printed_blocks() + [cam]
    if include_cable:
        out += plug_allowance() + cable_route()
    return out
