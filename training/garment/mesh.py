"""Sewn 3-D T-shirt mesh: two panels laid flat and stacked, sewn at the seams, keypoints labelled.

Decision 027 (docs/decisions/027-garment-mesh-generator.md) records the choices made here.
Spec section 6, "Garment generator": front and back panels sewn at shoulders and
sides, sleeves, collar opening, 1,000-2,000 vertices, keypoint vertices labelled.

Frame
-----
flat_shirt's shirt frame (decision 005): origin at the body centre, +y toward
the collar, +x the viewer's right seen from the hem, z up from the table. The
shirt lies front up, as in spec 1's Tier-1 start.

Panels and seams
----------------
- The FRONT panel is flat_shirt's front outline (neck dips by the front drop);
  the BACK panel is its footprint outline (neck dips by the back drop). Each
  panel is the body plus the matching half of both sleeves, as a flat-laid
  shirt shows them.
- The two panels share their boundary vertices along the eight joins: both
  shoulders (HPS to shoulder point), both sleeve tops (shoulder point to sleeve
  hem), both underarms (sleeve hem to armpit) and both sides (armpit to hem).
  On a real tee some of these are folds of one piece of fabric rather than
  seams; here they are all "seams": shared vertices, so the surface is closed
  there.
- Open: the hem, the two sleeve openings and the collar. The surface is a
  sphere with four holes (Euler characteristic V - E + F = -2) and each of the
  four openings is one boundary loop (front edge plus back edge).

Layers
------
The back panel's mid-surface lies `back_height` above the table, the front
panel's `layer_gap` above the back's, and the shared seam vertices halfway
between (MeshConfig). With a flex radius r the sim starts without contact when
r < back_height and 2 r + margin < layer_gap (training.garment.flex_mjcf checks this).

Triangles are oriented outward: front triangles counter-clockwise seen from
above (normal +z), back triangles clockwise (normal -z), so every seam edge is
traversed once in each direction.

Meshing
-------
Boundary vertices are spaced about h along each outline segment (the hem,
sleeve openings and neckline get an even count so their midpoints, the
hem_centre, sleeve_tip and collar keypoints, are vertices). The interior is a
DistMesh-style relaxation (Persson and Strang 2004, "A Simple Mesh Generator
in MATLAB", SIAM Review 46(2)) of a hexagonal lattice with the boundary
vertices fixed, re-triangulated by Delaunay each iteration and clipped to the
panel. No random numbers are used, so a mesh is a pure function of the shirt
parameters and the MeshConfig. h is chosen so the whole shirt has about
`target_vertices` vertices whatever its size.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace

import numpy as np
from matplotlib.path import Path as MplPath
from scipy.spatial import Delaunay

from training.garment import flat_shirt as fs

FRONT, BACK, SEAM = 0, 1, 2
PANEL_NAMES = ("front", "back", "seam")

# One panel's outline, counter-clockwise seen from above, as (name, start keypoint, end keypoint, kind).
# The neck is the half-ellipse of flat_shirt (front or back drop); the rest are straight.
SEGMENTS: tuple[tuple[str, str, str, str], ...] = (
    ("hem", "hem_left", "hem_right", "open"),
    ("side_right", "hem_right", "armpit_right", "seam"),
    ("underarm_right", "armpit_right", "sleeve_hem_bottom_right", "seam"),
    ("sleeve_opening_right", "sleeve_hem_bottom_right", "sleeve_hem_top_right", "open"),
    ("sleeve_top_right", "sleeve_hem_top_right", "shoulder_right", "seam"),
    ("shoulder_right", "shoulder_right", "hps_right", "seam"),
    ("neck", "hps_right", "hps_left", "open"),
    ("shoulder_left", "hps_left", "shoulder_left", "seam"),
    ("sleeve_top_left", "shoulder_left", "sleeve_hem_top_left", "seam"),
    ("sleeve_opening_left", "sleeve_hem_top_left", "sleeve_hem_bottom_left", "open"),
    ("underarm_left", "sleeve_hem_bottom_left", "armpit_left", "seam"),
    ("side_left", "armpit_left", "hem_left", "seam"),
)
SEAM_NAMES = tuple(s[0] for s in SEGMENTS if s[3] == "seam")
# Openings: the open outline segment of each panel; together they close one boundary loop.
OPENINGS = {"hem": "hem", "sleeve_right": "sleeve_opening_right", "sleeve_left": "sleeve_opening_left", "collar": "neck"}
# Segments whose midpoint is a keypoint: hem_centre, sleeve_tip_*, collar_front / collar_back.
_EVEN = {"hem", "sleeve_opening_right", "sleeve_opening_left", "neck"}
# Keypoints that are the midpoint of an open segment (distinct front and back vertices).
_MIDPOINT_KEYPOINTS = {"hem_centre": "hem", "sleeve_tip_right": "sleeve_opening_right", "sleeve_tip_left": "sleeve_opening_left"}

_SQRT3_2 = math.sqrt(3.0) / 2.0


class MeshError(RuntimeError):
    """The panel triangulation failed a validity check (boundary edge missing, area mismatch)."""


@dataclass(frozen=True)
class MeshConfig:
    """Mesh resolution and the stacked flat-lay geometry (metres).

    target_vertices: about this many vertices in the whole shirt (spec 6: 1,000-2,000).
    layer_gap: front mid-surface minus back mid-surface, flat state (decision 027).
    back_height: back mid-surface above the table, flat state.
    relax_iterations: DistMesh relaxation steps per panel.
    """

    target_vertices: int = 1500
    layer_gap: float = 0.005
    back_height: float = 0.002
    relax_iterations: int = 80

    def validate(self) -> None:
        if not 100 <= self.target_vertices <= 100_000:
            raise ValueError(f"target_vertices {self.target_vertices} outside [100, 100000]")
        if not (self.layer_gap > 0 and self.back_height > 0):
            raise ValueError("layer_gap and back_height must be positive")
        if self.relax_iterations < 0:
            raise ValueError("relax_iterations must be >= 0")


@dataclass
class GarmentMesh:
    """A sewn two-panel shirt mesh in the shirt frame.

    rest: (N, 3) flat stacked rest positions (the flex's reference shape).
    initial: (N, 3) start positions (rest plus any wrinkle / tuck perturbation).
    triangles: (F, 3) vertex ids, oriented outward.
    vertex_panel: (N,) FRONT, BACK or SEAM (shared by both panels).
    triangle_panel: (F,) FRONT or BACK.
    keypoints: name -> {"front": id or None, "back": id or None}; seam keypoints have one shared id.
    seams: seam name -> vertex ids from its start keypoint to its end keypoint (SEGMENTS order).
    openings: opening name -> closed boundary loop of vertex ids (front edge, then back edge).
    edge_length: the target edge length h the mesher used.
    """

    params: fs.ShirtParams
    config: MeshConfig
    rest: np.ndarray
    initial: np.ndarray
    triangles: np.ndarray
    vertex_panel: np.ndarray
    triangle_panel: np.ndarray
    keypoints: dict[str, dict[str, int | None]]
    seams: dict[str, list[int]]
    openings: dict[str, list[int]]
    edge_length: float
    meta: dict = field(default_factory=dict)

    @property
    def n_vertices(self) -> int:
        return len(self.rest)

    def edges(self) -> np.ndarray:
        """Unique undirected edges (E, 2), lower id first, sorted."""
        return unique_edges(self.triangles)

    def rest_edge_lengths(self) -> np.ndarray:
        e = self.edges()
        return np.linalg.norm(self.rest[e[:, 0]] - self.rest[e[:, 1]], axis=1)

    def keypoint_positions(self, which: str = "front", positions: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Keypoint name -> position (rest by default) of its front (or back) vertex; names without one are left out."""
        pos = self.rest if positions is None else positions
        return {k: pos[v[which]] for k, v in self.keypoints.items() if v[which] is not None}

    def placed(self, x: float, y: float, yaw: float, table_z: float = 0.0) -> GarmentMesh:
        """A copy moved rigidly: shirt frame -> (x, y, yaw) on a table at height table_z (tier1.shirt_to_zone)."""
        c, s = math.cos(yaw), math.sin(yaw)
        r = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        t = np.array([x, y, table_z])
        meta = dict(self.meta)
        meta["placement"] = {"x": float(x), "y": float(y), "yaw": float(yaw), "table_z": float(table_z)}
        return replace(self, rest=self.rest @ r.T + t, initial=self.initial @ r.T + t, meta=meta)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def unique_edges(tris: np.ndarray) -> np.ndarray:
    e = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    e.sort(axis=1)
    return np.unique(e, axis=0)


def _tri_areas_2d(p: np.ndarray, t: np.ndarray) -> np.ndarray:
    a, b, c = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
    return 0.5 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))


def _neck_points(p: fs.ShirtParams, drop: float, n: int) -> np.ndarray:
    """n + 1 points on flat_shirt's half-ellipse neckline (hps_right -> hps_left), equal arc length."""
    top = p.body_length / 2
    a = p.collar_width / 2
    t = np.linspace(0.0, math.pi, 4001)
    xy = np.column_stack([a * np.cos(t), top - drop * np.sin(t)])
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
    tk = np.interp(np.linspace(0.0, s[-1], n + 1), s, t)
    out = np.column_stack([a * np.cos(tk), top - drop * np.sin(tk)])
    out[0] = [a, top]
    out[-1] = [-a, top]
    out[n // 2] = [0.0, top - drop]  # n is even: the midpoint is the collar keypoint exactly
    return out


def _neck_length(p: fs.ShirtParams, drop: float) -> float:
    return float(np.linalg.norm(np.diff(_neck_points(p, drop, 512), axis=0), axis=1).sum())


def _n_pieces(length: float, h: float, even: bool) -> int:
    """Pieces of an outline segment: spacing at most h (and an even count where the midpoint is a keypoint)."""
    if even:
        return max(2, 2 * math.ceil(length / (2 * h) - 1e-9))
    return max(1, math.ceil(length / h - 1e-9))


def _segment_points(p: fs.ShirtParams, k: dict[str, np.ndarray], seg: tuple[str, str, str, str], h: float, drop: float) -> np.ndarray:
    name, a, b, _ = seg
    if name == "neck":
        return _neck_points(p, drop, _n_pieces(_neck_length(p, drop), h, True))
    pa, pb = k[a], k[b]
    n = _n_pieces(float(np.linalg.norm(pb - pa)), h, name in _EVEN)
    pts = pa + np.outer(np.arange(n + 1) / n, pb - pa)
    pts[0], pts[-1] = pa, pb
    return pts


@dataclass(frozen=True)
class _Boundary:
    pts: np.ndarray  # (M, 2), CCW, first point not repeated
    keys: list[tuple]  # per node: ("seam", segment, k) shared by both panels, or ("open", segment, k)
    segment_nodes: dict[str, list[int]]  # segment -> local node ids, start .. end inclusive


def _boundary(p: fs.ShirtParams, h: float, drop: float) -> _Boundary:
    k = fs.keypoints(p)
    pts: list[np.ndarray] = []
    keys: list[tuple] = []
    seg_nodes: dict[str, list[int]] = {}
    for seg in SEGMENTS:
        sp = _segment_points(p, k, seg, h, drop)
        ids = []
        for j in range(len(sp) - 1):  # the last point is the next segment's first
            ids.append(len(pts))
            pts.append(sp[j])
            shared = seg[3] == "seam" or j == 0
            keys.append(("seam" if shared else "open", seg[0], j))
        seg_nodes[seg[0]] = ids
    m = len(pts)
    names = [s[0] for s in SEGMENTS]
    for i, name in enumerate(names):  # close each segment with the next one's first node
        seg_nodes[name] = seg_nodes[name] + [seg_nodes[names[(i + 1) % len(names)]][0] % m]
    return _Boundary(np.array(pts), keys, seg_nodes)


def _closest_on_segments(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Distance to the closest segment, the closest point, and that segment's id (vectorised)."""
    ab = b - a
    ap = pts[:, None, :] - a[None, :, :]
    t = np.clip(np.einsum("nmk,mk->nm", ap, ab) / np.einsum("mk,mk->m", ab, ab)[None, :], 0.0, 1.0)
    q = a[None, :, :] + t[..., None] * ab[None, :, :]
    d = np.linalg.norm(pts[:, None, :] - q, axis=2)
    j = np.argmin(d, axis=1)
    rows = np.arange(len(pts))
    return d[rows, j], q[rows, j], j


def _encroaching(pts: np.ndarray, sa: np.ndarray, sb: np.ndarray) -> np.ndarray:
    """True for points inside (or within 5% of) the diametral circle of any outline segment.

    With no point there, every outline segment is a Gabriel edge, and so an
    edge of the Delaunay triangulation: clipping by centroid then gives a
    triangulation of the polygon.
    """
    if len(pts) == 0:
        return np.zeros(0, dtype=bool)
    pa = sa[None, :, :] - pts[:, None, :]
    pb = sb[None, :, :] - pts[:, None, :]
    ab2 = np.einsum("mk,mk->m", sb - sa, sb - sa)
    return (np.einsum("nmk,nmk->nm", pa, pb) < 0.05 * ab2[None, :]).any(axis=1)


def _clip_triangulate(p: np.ndarray, path: MplPath, h: float) -> np.ndarray:
    """Delaunay triangles of p whose centroid is inside the panel, counter-clockwise, non-degenerate."""
    t = Delaunay(p).simplices
    c = p[t].mean(axis=1)
    t = t[path.contains_points(c)]
    area = _tri_areas_2d(p, t)
    t = t[np.abs(area) > 1e-6 * h * h]
    area = _tri_areas_2d(p, t)
    t[area < 0] = t[area < 0][:, [0, 2, 1]]
    return t.astype(np.int64)


def _mesh_polygon(poly: np.ndarray, h: float, iters: int) -> tuple[np.ndarray, np.ndarray]:
    """Points (the polygon's nodes first, fixed, then the free interior) and CCW triangles of a CCW polygon."""
    path = MplPath(np.vstack([poly, poly[:1]]), closed=True)
    sa, sb = poly, np.roll(poly, -1, axis=0)
    tangent = (sb - sa) / np.linalg.norm(sb - sa, axis=1)[:, None]
    inward = np.column_stack([-tangent[:, 1], tangent[:, 0]])  # left normal of a CCW outline
    lo, hi = poly.min(0), poly.max(0)
    ys = np.arange(lo[1] + 0.5 * h * _SQRT3_2, hi[1], h * _SQRT3_2)
    lattice = [np.empty((0, 2))]
    for r, y in enumerate(ys):
        xs = np.arange(lo[0] + (0.5 if r % 2 else 0.0) * h, hi[0] + h, h)
        lattice.append(np.column_stack([xs, np.full_like(xs, y)]))
    free = np.vstack(lattice)
    if len(free):
        d, _, _ = _closest_on_segments(free, sa, sb)
        free = free[path.contains_points(free) & (d > 0.5 * h)]
        free = free[~_encroaching(free, sa, sb)]
    fixed = poly.copy()
    nf = len(fixed)
    for _ in range(iters if len(free) else 0):
        pts = np.vstack([fixed, free])
        t = _clip_triangulate(pts, path, h)
        e = unique_edges(t)
        vec = pts[e[:, 0]] - pts[e[:, 1]]
        length = np.linalg.norm(vec, axis=1)
        l0 = 1.2 * math.sqrt(float(np.mean(length**2)))
        f = np.maximum(l0 - length, 0.0)
        fv = (f / length)[:, None] * vec
        ftot = np.zeros_like(pts)
        np.add.at(ftot, e[:, 0], fv)
        np.add.at(ftot, e[:, 1], -fv)
        free = free + 0.2 * ftot[nf:]
        d, q, j = _closest_on_segments(free, sa, sb)
        bad = ~path.contains_points(free) | (d < 0.3 * h)
        free[bad] = q[bad] + 0.3 * h * inward[j[bad]]
        d, _, _ = _closest_on_segments(free, sa, sb)
        free = free[path.contains_points(free) & (d >= 0.3 * h - 1e-12)]
        free = free[~_encroaching(free, sa, sb)]
    pts = np.vstack([fixed, free])
    t = _clip_triangulate(pts, path, h)
    _check_triangulation(pts, t, list(range(nf)))
    return pts, t


def _check_triangulation(pts: np.ndarray, t: np.ndarray, outline: list[int]) -> None:
    """A valid triangulation of the polygon pts[outline] (CCW): areas add up, outline edges used once, others twice."""
    area = fs.polygon_area(pts[outline])
    tri_area = float(_tri_areas_2d(pts, t).sum())
    if not math.isclose(tri_area, area, rel_tol=1e-9):
        raise MeshError(f"triangle area {tri_area} != polygon area {area}")
    if _tri_areas_2d(pts, t).min() <= 0:
        raise MeshError("non-positive triangle area")
    e = np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    directed = {(int(a), int(b)) for a, b in e}
    if len(directed) != len(e):
        raise MeshError("a directed edge is used twice (non-manifold or inverted triangle)")
    n = len(outline)
    for i in range(n):
        a, b = outline[i], outline[(i + 1) % n]
        if (a, b) not in directed or (b, a) in directed:
            raise MeshError(f"outline edge {a}-{b} is not a boundary edge of the triangulation")
    _, counts = np.unique(np.sort(e, axis=1), axis=0, return_counts=True)
    if counts.max() > 2:
        raise MeshError("an edge has more than two triangles")
    if int((counts == 1).sum()) != n:
        raise MeshError(f"{int((counts == 1).sum())} boundary edges, expected {n} (a hole or a crossing)")


def edge_length_for(p: fs.ShirtParams, target_vertices: int) -> float:
    """Edge length h that gives about target_vertices vertices in the whole shirt.

    A near-equilateral mesh has one vertex per sqrt(3)/2 h^2 of area, and the
    open edges (hem, sleeve openings, collar; counted in both panels) add about
    one vertex per 2 h of their length: N(h) = A / (sqrt(3)/2 h^2) + P_open / (2 h),
    solved for h. A = front + back panel areas.
    """
    front, back = fs.outline(p, "front"), fs.outline(p, "footprint")
    area = fs.polygon_area(front) + fs.polygon_area(back)
    k = fs.keypoints(p)
    p_open = 2 * (
        float(np.linalg.norm(k["hem_right"] - k["hem_left"]))
        + 2 * float(np.linalg.norm(k["sleeve_hem_top_right"] - k["sleeve_hem_bottom_right"]))
    ) + _neck_length(p, p.collar_depth) + _neck_length(p, p.back_collar_depth)
    a = area / _SQRT3_2
    b = p_open / 2
    x = (-b + math.sqrt(b * b + 4 * a * target_vertices)) / (2 * a)  # x = 1/h
    return 1.0 / x


# ---------------------------------------------------------------------------
# Mesh
# ---------------------------------------------------------------------------


def build_mesh(p: fs.ShirtParams, config: MeshConfig = MeshConfig(), edge_length: float | None = None) -> GarmentMesh:
    """The sewn flat-laid shirt for `p` (deterministic: no random numbers).

    edge_length overrides the h derived from config.target_vertices.
    """
    p.validate()
    config.validate()
    if not p.collar_depth > p.back_collar_depth:
        raise ValueError("the mesh needs collar_depth > back_collar_depth (the band between the necklines)")
    h = edge_length_for(p, config.target_vertices) if edge_length is None else float(edge_length)
    if not (math.isfinite(h) and h > 0):
        raise ValueError(f"edge length must be positive, got {h}")
    bf = _boundary(p, h, p.collar_depth)  # front outline
    bb = _boundary(p, h, p.back_collar_depth)  # back outline: same nodes except the neck
    pf, tf = _mesh_polygon(bf.pts, h, config.relax_iterations)
    n_f = len(pf)
    # The back panel is the front panel's own triangulation (every front-only
    # vertex copied straight below) plus the band between the front and back
    # necklines. Identical triangulations keep a front triangle exactly over its
    # back twin, so near a seam no front triangle overlaps a back triangle it
    # shares no vertex with (independently meshed panels touched at the seams).
    shared = {key: i for i, key in enumerate(bf.keys) if key[0] == "seam"}
    seam_ids = np.array(sorted(shared.values()), dtype=np.int64)
    back_of = np.arange(n_f, dtype=np.int64)  # front id -> back-panel id
    own = np.ones(n_f, dtype=bool)
    own[seam_ids] = False
    back_of[own] = n_f + np.arange(int(own.sum()))
    nxt = n_f + int(own.sum())
    fneck = bf.segment_nodes["neck"]  # hps_right .. hps_left, front ids
    bneck_xy = bb.pts[bb.segment_nodes["neck"][:-1]]  # hps_right .. last node before hps_left
    band_poly = np.vstack([pf[fneck[::-1]], bneck_xy[1:]])  # CCW: front neck left -> right, back neck right -> left
    pband, tband = _mesh_polygon(band_poly, h, config.relax_iterations)
    band_map = np.empty(len(pband), dtype=np.int64)
    band_map[: len(fneck)] = back_of[fneck[::-1]]
    n_bneck = len(bneck_xy) - 1
    band_map[len(fneck): len(fneck) + n_bneck] = nxt + np.arange(n_bneck)
    nxt += n_bneck
    n_band_inner = len(pband) - len(fneck) - n_bneck
    band_map[len(fneck) + n_bneck:] = nxt + np.arange(n_band_inner)
    nxt += n_band_inner
    n = nxt
    xy = np.zeros((n, 2))
    xy[:n_f] = pf
    xy[back_of[own]] = pf[own]
    xy[band_map] = pband
    panel = np.full(n, BACK, dtype=np.int8)
    panel[:n_f] = FRONT
    panel[seam_ids] = SEAM
    z = np.where(panel == FRONT, config.back_height + config.layer_gap,
                 np.where(panel == BACK, config.back_height, config.back_height + 0.5 * config.layer_gap))
    rest = np.column_stack([xy, z])
    tri_b2d = np.vstack([back_of[tf], band_map[tband]])
    tri_f = tf
    tri_b = tri_b2d[:, [0, 2, 1]]  # outward normal of the back layer points down
    triangles = np.vstack([tri_f, tri_b]).astype(np.int64)
    triangle_panel = np.concatenate([np.full(len(tri_f), FRONT, np.int8), np.full(len(tri_b), BACK, np.int8)])

    # The back outline in back-panel ids (same keys as the front except the neck).
    def back_id(i_local: int) -> int:
        key = bb.keys[i_local]
        if key[1] == "neck" and key[2] > 0:
            return int(band_map[len(fneck) + key[2] - 1])
        return int(back_of[bf.keys.index(key)])

    back_outline = [back_id(i) for i in range(len(bb.pts))]
    if not np.allclose(xy[back_outline], bb.pts, atol=1e-15):
        raise MeshError("back outline ids do not match the back outline")
    _check_triangulation(xy, tri_b2d, back_outline)
    back_nodes = {seg: [back_outline[i] for i in ids] for seg, ids in bb.segment_nodes.items()}

    # Seams (start keypoint -> end keypoint) and openings (front edge then back edge, one loop).
    seams = {name: [int(i) for i in bf.segment_nodes[name]] for name in SEAM_NAMES}
    openings: dict[str, list[int]] = {}
    for oname, seg in OPENINGS.items():
        front_chain = [int(i) for i in bf.segment_nodes[seg]]
        back_chain = back_nodes[seg]
        if front_chain[0] != back_chain[0] or front_chain[-1] != back_chain[-1]:
            raise MeshError(f"opening {oname}: front and back edges do not share their ends")
        openings[oname] = front_chain + back_chain[-2:0:-1]

    # Keypoints, named as flat_shirt.keypoints().
    kp_xy = fs.keypoints(p)
    keypoints: dict[str, dict[str, int | None]] = {}
    for name, v in kp_xy.items():
        if name in _MIDPOINT_KEYPOINTS:
            seg = _MIDPOINT_KEYPOINTS[name]
            fchain, bchain = bf.segment_nodes[seg], back_nodes[seg]
            keypoints[name] = {"front": int(fchain[len(fchain) // 2]), "back": int(bchain[len(bchain) // 2])}
        elif name == "collar_front":  # its back twin is the back copy straight below
            i = int(fneck[len(fneck) // 2])
            keypoints[name] = {"front": i, "back": int(back_of[i])}
        elif name == "collar_back":  # inside the front panel's neck opening: no front vertex
            bchain = back_nodes["neck"]
            keypoints[name] = {"front": None, "back": int(bchain[len(bchain) // 2])}
        else:  # corners on the seams: one shared vertex
            i = int(seam_ids[np.argmin(np.linalg.norm(xy[seam_ids] - v, axis=1))])
            keypoints[name] = {"front": i, "back": i}
    for name, ids in keypoints.items():
        for side, i in ids.items():
            if i is not None and np.linalg.norm(xy[i] - kp_xy[name]) > 1e-9:
                raise MeshError(f"keypoint {name} ({side}) is {np.linalg.norm(xy[i] - kp_xy[name])} m from flat_shirt's")

    return GarmentMesh(
        params=p,
        config=config,
        rest=rest,
        initial=rest.copy(),
        triangles=triangles,
        vertex_panel=panel,
        triangle_panel=triangle_panel,
        keypoints=keypoints,
        seams=seams,
        openings=openings,
        edge_length=h,
        meta={},
    )


# ---------------------------------------------------------------------------
# Topology and quality
# ---------------------------------------------------------------------------


def boundary_loops(tris: np.ndarray) -> list[list[int]]:
    """Boundary edges (one triangle) chained into closed loops, each starting at its smallest vertex id."""
    e = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    und = np.sort(e, axis=1)
    u, counts = np.unique(und, axis=0, return_counts=True)
    bset = {tuple(x) for x in u[counts == 1]}
    nxt: dict[int, int] = {}
    for a, b in e:
        if tuple(sorted((int(a), int(b)))) in bset:
            if int(a) in nxt:
                raise MeshError(f"vertex {a} starts two boundary edges (non-manifold boundary)")
            nxt[int(a)] = int(b)
    loops = []
    seen: set[int] = set()
    for start in sorted(nxt):
        if start in seen:
            continue
        loop = [start]
        seen.add(start)
        v = nxt[start]
        while v != start:
            if v in seen or v not in nxt:
                raise MeshError("boundary edges do not form closed loops")
            loop.append(v)
            seen.add(v)
            v = nxt[v]
        loops.append(loop)
    return loops


def triangle_quality(pos: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(radius ratio 2 r_in / r_circ, 1 for equilateral; smallest angle in degrees) per triangle."""
    a = np.linalg.norm(pos[tris[:, 1]] - pos[tris[:, 2]], axis=1)
    b = np.linalg.norm(pos[tris[:, 2]] - pos[tris[:, 0]], axis=1)
    c = np.linalg.norm(pos[tris[:, 0]] - pos[tris[:, 1]], axis=1)
    s = (a + b + c) / 2
    area = np.sqrt(np.maximum(s * (s - a) * (s - b) * (s - c), 0.0))
    q = 2 * (area / s) / (a * b * c / (4 * area))
    sides = np.sort(np.column_stack([a, b, c]), axis=1)
    x, y, z = sides[:, 0], sides[:, 1], sides[:, 2]
    min_angle = np.degrees(np.arccos(np.clip((y * y + z * z - x * x) / (2 * y * z), -1.0, 1.0)))
    return q, min_angle


def mesh_stats(m: GarmentMesh) -> dict[str, object]:
    """Counts, rest edge lengths (3-D, metres), triangle quality and topology numbers."""
    e = m.edges()
    length = m.rest_edge_lengths()
    xy = m.rest[:, :2]
    length_2d = np.linalg.norm(xy[e[:, 0]] - xy[e[:, 1]], axis=1)
    q, ang = triangle_quality(m.rest, m.triangles)
    loops = boundary_loops(m.triangles)
    chi = m.n_vertices - len(e) + len(m.triangles)
    return {
        "n_vertices": int(m.n_vertices),
        "n_front": int((m.vertex_panel == FRONT).sum()),
        "n_back": int((m.vertex_panel == BACK).sum()),
        "n_seam": int((m.vertex_panel == SEAM).sum()),
        "n_triangles": int(len(m.triangles)),
        "n_edges": int(len(e)),
        "euler_characteristic": int(chi),
        "n_boundary_loops": len(loops),
        "edge_length_target_m": float(m.edge_length),
        "edge_length_m": {"min": float(length.min()), "mean": float(length.mean()), "max": float(length.max())},
        "edge_length_in_panel_m": {"min": float(length_2d.min()), "mean": float(length_2d.mean()), "max": float(length_2d.max())},
        "radius_ratio": {"min": float(q.min()), "mean": float(q.mean()), "p05": float(np.percentile(q, 5))},
        "min_angle_deg": {"min": float(ang.min()), "mean": float(ang.mean()), "p05": float(np.percentile(ang, 5))},
        "area_m2": {
            "front": float(fs.polygon_area(fs.outline(m.params, "front"))),
            "back": float(fs.polygon_area(fs.outline(m.params, "footprint"))),
        },
    }


def strain(m: GarmentMesh, positions: np.ndarray | None = None) -> dict[str, float]:
    """Edge length / rest length - 1 over every edge (positions default to m.initial)."""
    pos = m.initial if positions is None else positions
    e = m.edges()
    r = np.linalg.norm(pos[e[:, 0]] - pos[e[:, 1]], axis=1) / m.rest_edge_lengths() - 1.0
    return {"min": float(r.min()), "max": float(r.max()), "mean_abs": float(np.abs(r).mean())}


def params_dict(p: fs.ShirtParams) -> dict[str, float | None]:
    return {k: (None if v is None else float(v)) for k, v in asdict(p).items()}
