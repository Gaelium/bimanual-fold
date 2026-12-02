"""Geometry for the placement study (spec 5.4, decision 007).

- Zone samples: the Tier-1 start distribution (decision 005, ranges of
  decision 020) evaluated on a grid that includes every corner: dx, dy and
  dyaw at -1, -1/2, 0, 1/2, 1 times the zone's ranges (for decision 020's
  zone: {-2, -1, 0, 1, 2} cm and {-7.5, -3.75, 0, 3.75, 7.5} deg), size scale
  in {0.9, 1.0, 1.1}.
- Targets: per sample, the table-plane points the three folds need, in the
  zone frame: the fold keypoints (flat_shirt.FOLD_KEYPOINTS), every pick
  candidate of fold_plan() and its place point (place_in_target).
- Items: what "reachable" is judged on. KP items: one keypoint picked by at
  least one arm. PAIR items: one fold's pick candidate and its place point,
  both by the same arm. HEM2: the hem fold by both arms at once, one arm per
  bottom corner (pick and place). HEM_RELAY: the hem fold in two stages per
  bottom corner, so its pick and place need not be in one arm's reach:
  stage 1 lifts the corner to the hem fold line y = 0 (the hem then lies
  folded at y = -L/4 with its edge on y = 0), stage 2 picks that edge point
  and lays it on the place point (both stages by any arm, possibly different
  ones). Decision 007 explains why it is reported.
- Base footprint: from the base STL (models/am-arm200-left/assets/left_Base.STL,
  metres, base frame = the URDF base link frame, whose z axis is the
  shoulder-pan axis): the bottom face's outer outline (what touches the
  table), the plan-view convex hull of the whole base, and the round through
  holes in the bottom plate.
- Shirt keep-out: every table point the flat shirt can cover over the Tier-1
  distribution (all sizes), rasterized, plus a clearance. Arm bases may not
  overlap it.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from matplotlib.path import Path as MplPath
from scipy import ndimage
from scipy.spatial import ConvexHull

from tools import arm_model as am
from training.garment import flat_shirt as fs
from training.garment.tier1 import POS_RANGE_M, YAW_RANGE_RAD, Tier1Config, shirt_to_zone

# The 375-sample grid: these fractions of the zone's position and yaw ranges (any zone), times three sizes.
POS_FRACTIONS = (-1.0, -0.5, 0.0, 0.5, 1.0)
YAW_FRACTIONS = (-1.0, -0.5, 0.0, 0.5, 1.0)
SCALE_STEPS = (0.9, 1.0, 1.1)
SIDE_NAMES = ("hem", "armpit", "shoulder", "sleeve_tip", "sleeve_hem_top", "sleeve_hem_bottom")
HEM_PICKS = ("bottom_left_corner", "hem_centre", "bottom_right_corner")
RELAY_CORNERS = ("bottom_left_corner", "bottom_right_corner")


# ---------------------------------------------------------------------------
# Zone samples and targets
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ZoneSample:
    dx: float
    dy: float
    dyaw: float  # rad
    scale: float
    pos_range: float = POS_RANGE_M  # the zone the sample belongs to (m); its corners sit at +-pos_range
    yaw_range: float = YAW_RANGE_RAD  # rad

    @property
    def is_corner(self) -> bool:
        """One of the zone's 16 corners: position and yaw at their extremes, smallest or largest size.

        A zone of one pose (a zero range) has no corners.
        """
        return (
            self.pos_range > 0.0
            and self.yaw_range > 0.0
            and abs(abs(self.dx) - self.pos_range) < 1e-12
            and abs(abs(self.dy) - self.pos_range) < 1e-12
            and abs(abs(self.dyaw) - self.yaw_range) < 1e-12
            and self.scale in (min(SCALE_STEPS), max(SCALE_STEPS))
        )


def zone_samples(pos_range: float = POS_RANGE_M, yaw_range_deg: float = math.degrees(YAW_RANGE_RAD)) -> list[ZoneSample]:
    """The evaluation grid over the Tier-1 distribution (375 samples, the 16 corners included).

    Positions and yaws are POS_FRACTIONS / YAW_FRACTIONS of the zone's ranges. The defaults are the
    Tier-1 ranges (decision 020: +-2 cm, +-7.5 deg); other zones scale the same grid (the follow-up
    zones of decision 007 and the frontier, and spec 1's original +-8 cm, +-20 deg).
    """
    yr = math.radians(yaw_range_deg)
    return [
        ZoneSample(fx * pos_range, fy * pos_range, math.radians(fa * yaw_range_deg), s, pos_range, yr)
        for s in SCALE_STEPS
        for fx in POS_FRACTIONS
        for fy in POS_FRACTIONS
        for fa in YAW_FRACTIONS
    ]


def target_names() -> list[str]:
    """Fixed order of the target points per sample."""
    names = [f"kp:{k}" for k in fs.FOLD_KEYPOINTS]
    for side in fs.SIDES:
        names += [f"{side}_side:{n}_{side}" for n in SIDE_NAMES]
        names += [f"{side}_side:{n}_{side}@place" for n in SIDE_NAMES]
    names += [f"hem_up:{n}" for n in HEM_PICKS]
    names += [f"hem_up:{n}@place" for n in HEM_PICKS]
    for n in RELAY_CORNERS:
        names += [f"hem_up:{n}@mid", f"hem_up:{n}@mid@place"]
    return names


def targets_shirt_frame(p: fs.ShirtParams) -> np.ndarray:
    """(T, 2) target points in the shirt frame, in target_names() order."""
    k = fs.keypoints(p)
    plan = {s.name: s for s in fs.fold_plan(p)}
    out = [k[n] for n in fs.FOLD_KEYPOINTS]
    for side in fs.SIDES:
        step = plan[f"{side}_side"]
        out += [step.picks[f"{n}_{side}"] for n in SIDE_NAMES]
        out += [step.place_in_target[f"{n}_{side}"] for n in SIDE_NAMES]
    hem = plan["hem_up"]
    out += [hem.picks[n] for n in HEM_PICKS]
    out += [hem.place_in_target[n] for n in HEM_PICKS]
    for n in RELAY_CORNERS:
        mid = np.array([hem.picks[n][0], 0.0])  # on the hem fold line
        out += [mid, mid]
    return np.array(out)


def targets_zone(base: fs.ShirtParams, samples: list[ZoneSample], config: Tier1Config = Tier1Config()) -> np.ndarray:
    """(S, T, 2) target points in the zone frame for every sample."""
    out = np.empty((len(samples), len(target_names()), 2))
    for i, s in enumerate(samples):
        pts = targets_shirt_frame(base.scaled(s.scale))
        out[i] = shirt_to_zone(pts, config.nominal_x + s.dx, config.nominal_y + s.dy, config.nominal_yaw + s.dyaw)
    return out


@dataclass(frozen=True)
class Items:
    """Index lists into target_names() for the reachability items."""

    kp: dict[str, int]  # item name -> pick target
    pair: dict[str, tuple[int, int]]  # item name -> (pick target, place target)
    hem2: tuple[tuple[int, int], tuple[int, int]]  # (left corner pick, place), (right corner pick, place)
    relay: dict[str, tuple[int, int]]  # the four relay stages: (pick target, place target)

    @property
    def single(self) -> list[str]:
        """Items one arm covers on its own (the composite items hem2 and hem_relay combine them)."""
        return [*self.kp, *self.pair, *self.relay]

    @property
    def names(self) -> list[str]:
        return [*self.single, "hem2", "hem_relay", "hem_any"]

    @property
    def gate_a(self) -> list[str]:
        """Gate A's reachability wording, strict reading: every Tier-1 keypoint (one arm) and the hem fold by both arms at once."""
        return [*self.kp, "hem2"]

    @property
    def gate_a_relay(self) -> list[str]:
        """Gate A with the hem fold done either way: both arms at once (hem2) or as the two-stage relay (hem_any)."""
        return [*self.kp, "hem_any"]

    @property
    def core_side_pairs(self) -> list[str]:
        """The two-point side fold: each side's hem corner and shoulder, each picked and placed by one arm."""
        return [f"pair:{s}_side:{n}_{s}" for s in ("left", "right") for n in ("hem", "shoulder")]

    @property
    def side2(self) -> dict[str, tuple[tuple[int, int], tuple[int, int]]]:
        """Per side fold, its two core pairs as (pick, place) target indices: (hem corner, shoulder).

        Verification only (verify.two_arm: both arms at once); not an item of the search."""
        return {s: (self.pair[f"pair:{s}_side:hem_{s}"], self.pair[f"pair:{s}_side:shoulder_{s}"]) for s in ("left", "right")}


def items() -> Items:
    idx = {n: i for i, n in enumerate(target_names())}
    kp = {f"kp:{k}": idx[f"kp:{k}"] for k in fs.FOLD_KEYPOINTS}
    pair: dict[str, tuple[int, int]] = {}
    for side in fs.SIDES:
        for n in SIDE_NAMES:
            t = f"{side}_side:{n}_{side}"
            pair[f"pair:{t}"] = (idx[t], idx[t + "@place"])
    for n in HEM_PICKS:
        t = f"hem_up:{n}"
        pair[f"pair:{t}"] = (idx[t], idx[t + "@place"])
    bl, br = "hem_up:bottom_left_corner", "hem_up:bottom_right_corner"
    relay: dict[str, tuple[int, int]] = {}
    for n in RELAY_CORNERS:
        t = f"hem_up:{n}"
        relay[f"relay:{n}:1"] = (idx[t], idx[t + "@mid@place"])
        relay[f"relay:{n}:2"] = (idx[t + "@mid"], idx[t + "@place"])
    return Items(kp, pair, ((idx[bl], idx[bl + "@place"]), (idx[br], idx[br + "@place"])), relay)


# ---------------------------------------------------------------------------
# Base footprint from the STL
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Hole:
    centre: tuple[float, float]  # m, base frame
    diameter: float  # m, at the bottom face
    wall_depth: float  # m, height of the cylindrical wall above the bottom face
    top_recess_diameter: float | None  # m, a coaxial opening on an upward face above it (counterbore), if any
    top_recess_z: float | None  # m, height of that upward face


@dataclass(frozen=True)
class BaseFootprint:
    contact_outline: np.ndarray  # (N, 2) m, CCW: outer loop of the bottom face (z = 0)
    plan_hull: np.ndarray  # (M, 2) m, CCW: convex hull of the whole base mesh seen from above
    holes: tuple[Hole, ...]  # round through holes in the bottom plate (mounting holes)
    other_openings: tuple[np.ndarray, ...]  # other inner loops of the bottom face (outlines)
    plate_top_z: float  # m, the bottom plate's top face


def _loops(tris: np.ndarray, z0: float, sign: int, tol: float = 5e-5) -> list[np.ndarray]:
    """Boundary loops (xy) of the triangles lying in the plane z = z0 and facing sign * z."""
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nn = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    sel = (np.abs(tris[:, :, 2] - z0).max(axis=1) < tol) & (nn[:, 2] * sign > 0.99)
    face = tris[sel]
    key = np.round(face[:, :, :2] / 1e-7).astype(np.int64)
    edges: dict[tuple, int] = defaultdict(int)
    pts: dict[tuple, np.ndarray] = {}
    for t, kt in zip(face, key):
        ks = [tuple(k) for k in kt]
        for p, k in zip(t, ks):
            pts[k] = p[:2]
        for a, b in ((0, 1), (1, 2), (2, 0)):
            edges[tuple(sorted((ks[a], ks[b])))] += 1
    adj: dict[tuple, list] = defaultdict(list)
    for (a, b), c in edges.items():
        if c == 1:
            adj[a].append(b)
            adj[b].append(a)
    seen: set = set()
    loops = []
    for start in sorted(adj):
        if start in seen:
            continue
        loop, prev, cur = [start], None, start
        seen.add(start)
        while True:
            nxt = [x for x in adj[cur] if x != prev and x not in seen]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            loop.append(cur)
            seen.add(cur)
        if len(loop) >= 3:
            arr = np.array([pts[k] for k in loop])
            if polygon_signed_area(arr) < 0:
                arr = arr[::-1]
            loops.append(arr)
    return sorted(loops, key=lambda a: -abs(polygon_signed_area(a)))


def polygon_signed_area(poly: np.ndarray) -> float:
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


@lru_cache(maxsize=2)
def base_footprint(side: str = "left") -> BaseFootprint:
    """Footprint, plan hull and mounting holes of the arm base, measured from its STL."""
    tris = am.stl_triangles((am.asset_dir(side) / f"{side}_Base.STL").read_bytes())
    v = tris.reshape(-1, 3)
    z_min = float(v[:, 2].min())
    if abs(z_min) > 1e-6:
        raise ValueError(f"base mesh bottom is at z = {z_min}, expected 0 (the table plane)")
    bottom = _loops(tris, 0.0, -1)
    outer, inner = bottom[0], bottom[1:]
    xy = v[:, :2]
    hull = xy[ConvexHull(xy).vertices]
    # Upward-facing planar faces (to find the plate top and counterbores).
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    area = np.linalg.norm(n, axis=1) / 2
    up = n[:, 2] / np.maximum(2 * area, 1e-30) > 0.99
    zc = tris[:, :, 2].mean(axis=1)
    zs = np.round(zc[up] / 1e-4) * 1e-4
    uz, inv = np.unique(zs, return_inverse=True)
    up_area = np.bincount(inv, weights=area[up])
    plate_top = float(uz[np.argmax(up_area)])
    side_faces = np.abs(n[:, 2]) / np.maximum(2 * area, 1e-30) < 0.05
    centres = tris.mean(axis=1)
    holes, others = [], []
    up_loops = {float(z): None for z in uz}
    for loop in inner:
        c = loop.mean(axis=0)
        r = np.linalg.norm(loop - c, axis=1)
        round_ = r.min() / r.max() > 0.95 and len(loop) >= 8
        if not round_:
            others.append(loop)
            continue
        rad = float(r.mean())
        d = np.hypot(centres[:, 0] - c[0], centres[:, 1] - c[1])
        wall = side_faces & (np.abs(d - rad) < 0.25e-3)
        depth = float(tris[wall][:, :, 2].max()) if wall.any() else 0.0
        if depth > plate_top + 1e-4 or depth < 0.5 * plate_top:
            others.append(loop)  # a deep pocket or a shallow recess, not a hole through the plate
            continue
        rec_d, rec_z = None, None
        for z in uz:
            if z <= depth - 1e-4 or z > plate_top + 1e-4:
                continue
            if up_loops[float(z)] is None:
                up_loops[float(z)] = _loops(tris, float(z), +1)
            for ul in up_loops[float(z)]:
                uc = ul.mean(axis=0)
                if np.linalg.norm(uc - c) < 0.7e-3 and polygon_signed_area(ul) < 2e-4:
                    ur = np.linalg.norm(ul - uc, axis=1)
                    if ur.max() > rad + 0.5e-3:
                        rec_d, rec_z = float(2 * ur.max()), float(z)
        holes.append(Hole((float(c[0]), float(c[1])), 2 * rad, depth, rec_d, rec_z))
    holes.sort(key=lambda h: (round(h.centre[1], 4), round(h.centre[0], 4)))
    return BaseFootprint(outer, hull, tuple(holes), tuple(others), plate_top)


# ---------------------------------------------------------------------------
# Shirt keep-out raster
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Grid:
    """Square raster over the table, zone frame: cell (i, j) is centred at (x0 + j h, y0 + i h)."""

    x0: float = -1.4
    y0: float = -1.4
    h: float = 0.005
    n: int = 561  # -1.4 ... +1.4 m

    def centres(self) -> tuple[np.ndarray, np.ndarray]:
        a = self.x0 + self.h * np.arange(self.n)
        return np.meshgrid(a, self.y0 + self.h * np.arange(self.n))

    def index(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        j = np.rint((xy[..., 0] - self.x0) / self.h).astype(int)
        i = np.rint((xy[..., 1] - self.y0) / self.h).astype(int)
        return i, j


def shirt_keepout(base: fs.ShirtParams, config: Tier1Config, clearance: float, grid: Grid = Grid(), yaw_steps: int = 41,
                  scales: tuple[float, ...] = SCALE_STEPS) -> np.ndarray:
    """Boolean raster: True where the flat shirt can lie over the Tier-1 distribution, dilated by `clearance`.

    Union over size scale {0.9, 1.0, 1.1} and yaw (yaw_steps over the zone's
    +-yaw_range) at the nominal position, then the Minkowski sum with the zone's
    +-pos_range position square (a square binary dilation, exact on the raster),
    then a disc of radius `clearance`. Cells are filled when their centre is inside.
    `scales` narrows the size union (post-hoc checks only; the study uses the default).
    """
    gx, gy = grid.centres()
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    mask = np.zeros(gx.size, bool)
    for s in scales:
        o = fs.outline(base.scaled(s))
        for a in np.linspace(-config.yaw_range, config.yaw_range, yaw_steps):
            poly = shirt_to_zone(o, config.nominal_x, config.nominal_y, config.nominal_yaw + float(a))
            lo, hi = poly.min(axis=0) - grid.h, poly.max(axis=0) + grid.h
            box = np.all((pts >= lo) & (pts <= hi), axis=1)
            sub = np.flatnonzero(box & ~mask)
            mask[sub] |= MplPath(poly).contains_points(pts[sub])
    mask = mask.reshape(gx.shape)
    k = int(round(config.pos_range / grid.h))
    mask = ndimage.binary_dilation(mask, structure=np.ones((2 * k + 1, 2 * k + 1), bool))
    rc = int(math.ceil(clearance / grid.h))
    yy, xx = np.mgrid[-rc : rc + 1, -rc : rc + 1]
    disc = (xx * xx + yy * yy) * grid.h * grid.h <= clearance * clearance + 1e-12
    return ndimage.binary_dilation(mask, structure=disc)


def footprint_cells(poly: np.ndarray, yaw: float, grid: Grid) -> np.ndarray:
    """(K, 2) integer (di, dj) offsets of the raster cells a base polygon covers at yaw (origin at the base)."""
    c, s = math.cos(yaw), math.sin(yaw)
    p = poly @ np.array([[c, -s], [s, c]]).T
    r = int(math.ceil(np.abs(p).max() / grid.h)) + 1
    jj, ii = np.meshgrid(np.arange(-r, r + 1), np.arange(-r, r + 1))
    cells = np.column_stack([jj.ravel() * grid.h, ii.ravel() * grid.h])
    # A cell counts when any part of it may touch the polygon: test the centre against the
    # polygon grown by half a cell diagonal (conservative).
    inside = MplPath(p).contains_points(cells, radius=-grid.h * math.sqrt(2))  # negative radius grows a CCW path
    inside |= MplPath(p).contains_points(cells, radius=grid.h * math.sqrt(2))
    return np.column_stack([ii.ravel()[inside], jj.ravel()[inside]])


def forbidden_base_cells(keepout: np.ndarray, poly: np.ndarray, yaw: float, grid: Grid) -> np.ndarray:
    """True where a base at that cell centre (with `yaw`) would overlap the keep-out (or leave the raster)."""
    off = footprint_cells(poly, yaw, grid)
    r = int(np.abs(off).max()) + 1
    struct = np.zeros((2 * r + 1, 2 * r + 1), bool)
    struct[r - off[:, 0], r - off[:, 1]] = True  # reflected footprint
    out = ndimage.binary_dilation(keepout, structure=struct)
    out[:r, :] = out[-r:, :] = True
    out[:, :r] = out[:, -r:] = True
    return out


def polygons_clear(a: np.ndarray, b: np.ndarray, clearance: float) -> bool:
    """True if two convex polygons are at least `clearance` apart (exact for convex polygons)."""
    def axes(p):
        e = np.roll(p, -1, axis=0) - p
        n = np.column_stack([e[:, 1], -e[:, 0]])
        return n / np.linalg.norm(n, axis=1, keepdims=True)

    for ax in np.vstack([axes(a), axes(b)]):
        pa, pb = a @ ax, b @ ax
        if pa.min() - pb.max() >= clearance or pb.min() - pa.max() >= clearance:
            return True
    if clearance <= 0:
        return False
    # Separated by less than the clearance on every edge normal: check the true distance.
    return _convex_distance(a, b) >= clearance


def _convex_distance(a: np.ndarray, b: np.ndarray) -> float:
    def seg_dist(p, s0, s1):
        d = s1 - s0
        t = np.clip(((p - s0) @ d) / max(d @ d, 1e-30), 0.0, 1.0)
        return np.linalg.norm(p - (s0 + np.outer(t, d)) if p.ndim > 1 else p - (s0 + t * d), axis=-1)

    if MplPath(a).contains_points(b).any() or MplPath(b).contains_points(a).any():
        return 0.0
    best = math.inf
    for p, q in ((a, b), (b, a)):
        for i in range(len(q)):
            best = min(best, float(np.min(seg_dist(p, q[i], q[(i + 1) % len(q)]))))
    return best


def transform(poly: np.ndarray, x: float, y: float, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.atleast_2d(poly) @ np.array([[c, -s], [s, c]]).T + np.array([x, y])


def to_base_frame(xy: np.ndarray, x: float, y: float, yaw: float) -> np.ndarray:
    """Zone-frame points -> a base's frame (base at (x, y), rotated by yaw about z)."""
    c, s = math.cos(yaw), math.sin(yaw)
    d = np.asarray(xy, float) - np.array([x, y])
    return d @ np.array([[c, -s], [s, c]])  # = R(yaw)^T d


# ---------------------------------------------------------------------------
# Exact base-to-shirt clearance over the Tier-1 sweep
# ---------------------------------------------------------------------------


def segment_point_distance(pts: np.ndarray, s0: np.ndarray, s1: np.ndarray) -> np.ndarray:
    """(P, E) distances from points (P, 2) to segments s0 -> s1 (E, 2)."""
    d = s1 - s0
    t = np.clip(((pts[:, None] - s0[None]) * d[None]).sum(-1) / np.maximum((d * d).sum(-1), 1e-30)[None], 0.0, 1.0)
    return np.linalg.norm(pts[:, None] - (s0[None] + t[..., None] * d[None]), axis=-1)


def _segments_cross(a0, a1, b0, b1) -> bool:
    def orient(p, q, r):
        return np.sign((q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0]))

    A0, A1 = a0[:, None], a1[:, None]
    B0, B1 = b0[None], b1[None]
    return bool(np.any((orient(A0, A1, B0) * orient(A0, A1, B1) < 0) & (orient(B0, B1, A0) * orient(B0, B1, A1) < 0)))


def polygon_distance_exact(a: np.ndarray, b: np.ndarray) -> float:
    """Exact distance between two simple polygons (0 if they overlap): vertex-to-edge minima both ways."""
    if MplPath(a).contains_points(b).any() or MplPath(b).contains_points(a).any():
        return 0.0
    ea0, ea1 = a, np.roll(a, -1, axis=0)
    eb0, eb1 = b, np.roll(b, -1, axis=0)
    if _segments_cross(ea0, ea1, eb0, eb1):
        return 0.0
    return float(min(segment_point_distance(a, eb0, eb1).min(), segment_point_distance(b, ea0, ea1).min()))


def swept_clearance(params: fs.ShirtParams, shirt_yaw: float, square_yaw: float, hulls: list[np.ndarray], *,
                    pos_range: float, yaw_range: float, yaw_steps: int = 401) -> list[float]:
    """Distance (m) from each base hull (zone frame, convex) to every point the shirt covers over the Tier-1 sweep.

    Sizes x0.9-1.1, yaw +-yaw_range about the nominal shirt_yaw (yaw_steps samples), position: the square
    +-pos_range whose sides lie along the axes rotated by square_yaw. Exact apart from the yaw sampling:
    dist(H, P + S) = dist(H - S, P), and H - S (S is symmetric) is the convex hull of the hull's vertices moved
    to each corner of the square. The zone is required: callers name the zone they check.
    """
    c, s = math.cos(square_yaw), math.sin(square_yaw)
    u, v = np.array([c, s]), np.array([-s, c])
    corners = np.array([sx * pos_range * u + sy * pos_range * v for sx in (-1, 1) for sy in (-1, 1)])
    grown = []
    for hh in hulls:
        pts = (hh[:, None] + corners[None]).reshape(-1, 2)
        grown.append(pts[ConvexHull(pts).vertices])
    out = [math.inf] * len(hulls)
    for sc in SCALE_STEPS:
        o = fs.outline(params.scaled(sc))
        for a in np.linspace(-yaw_range, yaw_range, yaw_steps):
            poly = shirt_to_zone(o, 0.0, 0.0, shirt_yaw + float(a))
            for k, g in enumerate(grown):
                out[k] = min(out[k], polygon_distance_exact(g, poly))
    return [round(d, 4) for d in out]
