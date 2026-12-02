"""Initial-state perturbations of a flat-laid shirt: natural wrinkles and one tucked sleeve or corner.

Decision 027. Spec section 1: the Tier-1 shirt lies flattened "with natural
wrinkles and at most one sleeve or corner tucked under".

Both are GEOMETRIC pre-deformations of the rest mesh (no simulation). They
change only `GarmentMesh.initial`; the rest shape (`GarmentMesh.rest`, the
flex's reference configuration) stays flat. A simulator starts from `initial`
and settles under gravity (training.garment.export.set_initial_state writes it
into MuJoCo's qpos); the edge strain the pre-deformation leaves is reported by
mesh.strain() and bounded by the tests.

Tuck (applied first, to the flat stacked state)
-----------------------------------------------
A fold line cuts off a flap (a sleeve end or a hem corner): the mesh vertices
strictly on the flap side of the line, in the connected piece that holds the
target keypoint. The flap wraps 180 degrees around the line and goes under
the shirt. Layer heights, bottom to top, where the flap lies: flap front,
flap back, shirt back, shirt front, each `layer_gap` apart, the bottom one at
`back_height`. So the shirt over the flap's landing area is lifted by
2 x layer_gap, with a cosine ramp `ramp_edges` x h wide around it, and the
flap wraps around a fold axis at height back_height + 1.5 x layer_gap
(apply_tuck gives the wrap). A tucked start is not contact-free at the fold
at this mesh resolution (apply_tuck says why); flat and wrinkled starts are.

Wrinkles (applied second, as a map of the plane)
------------------------------------------------
Each wrinkle is a ridge: a cos^2 bump of amplitude A and cross-section width
lambda, centred on a point, whose crest runs `length` long with a cos^2
envelope. A point at ridge coordinates (s across, t along) rises by
A e(t) phi(s) and moves across the ridge to
    s' = integral_0^s sqrt(1 - (A e(t) phi'(sigma))^2) d sigma,
so a straight ridge (e = 1) is an isometry of the flat sheet (the cloth
buckles instead of stretching); the envelope and crossing ridges leave a
small strain. Every vertex with the same (x, y) gets the same displacement,
so the layers stay stacked. Bumps only rise, so nothing goes below the table.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from training.garment.mesh import GarmentMesh, unique_edges

TUCK_TARGETS = ("sleeve_left", "sleeve_right", "hem_left", "hem_right")
_GL_X, _GL_W = np.polynomial.legendre.leggauss(32)


@dataclass(frozen=True)
class Ridge:
    """One wrinkle. Shirt frame, metres and radians.

    centre: a point on the crest. angle: direction ACROSS the ridge (the crest
    runs at angle + pi/2). width: cross-section width lambda. length: crest
    length. amplitude: peak rise A, with A pi / lambda < 1 (slope below 45 deg).
    """

    centre: tuple[float, float]
    angle: float
    width: float
    length: float
    amplitude: float

    def validate(self) -> None:
        if not (self.width > 0 and self.length > 0 and self.amplitude >= 0):
            raise ValueError(f"bad ridge {self}")
        if self.amplitude * math.pi / self.width >= 1.0:
            raise ValueError(f"ridge slope A pi / lambda = {self.amplitude * math.pi / self.width} must be < 1")


@dataclass(frozen=True)
class Tuck:
    """One flap folded under along a line.

    target: which flap (TUCK_TARGETS); the connected piece holding its keypoint moves.
    point: a point on the fold line (shirt frame). normal: unit vector pointing INTO the flap.
    ramp_edges: width of the lift ramp around the flap's landing area, in edge lengths h.
    """

    target: str
    point: tuple[float, float]
    normal: tuple[float, float]
    ramp_edges: float = 3.0

    def validate(self) -> None:
        if self.target not in TUCK_TARGETS:
            raise ValueError(f"tuck target must be one of {TUCK_TARGETS}, got {self.target!r}")
        if not math.isclose(math.hypot(*self.normal), 1.0, rel_tol=1e-9):
            raise ValueError("tuck normal must be a unit vector")


def ridge_map(ridge: Ridge, pos: np.ndarray) -> np.ndarray:
    """Apply one ridge to (N, 3) positions (a map of the plane: depends on x, y only)."""
    ridge.validate()
    c = np.asarray(ridge.centre, dtype=float)
    u = np.array([math.cos(ridge.angle), math.sin(ridge.angle)])
    v = np.array([-u[1], u[0]])
    d = pos[:, :2] - c
    s = d @ u
    t = d @ v
    lam, ell = ridge.width, ridge.length
    env = np.where(np.abs(t) < ell / 2, np.cos(math.pi * t / ell) ** 2, 0.0)
    a = ridge.amplitude * env
    phi = np.where(np.abs(s) < lam / 2, np.cos(math.pi * s / lam) ** 2, 0.0)
    # s' = sign(s) * integral_0^{|s|} sqrt(1 - (a phi')^2), phi' = -(pi / lam) sin(2 pi sigma / lam) on |sigma| < lam / 2.
    reach = np.minimum(np.abs(s), lam / 2)
    sig = 0.5 * reach[:, None] * (_GL_X[None, :] + 1.0)
    slope = a[:, None] * (math.pi / lam) * np.sin(2 * math.pi * sig / lam)
    integral = 0.5 * reach * (np.sqrt(1.0 - slope**2) @ _GL_W)
    s_new = np.sign(s) * (integral + (np.abs(s) - reach))
    out = pos.copy()
    out[:, :2] = c + np.outer(s_new, u) + np.outer(t, v)
    out[:, 2] = pos[:, 2] + a * phi
    return out


def _tuck_seed_vertex(mesh: GarmentMesh, target: str) -> int:
    kp = {"sleeve_left": "sleeve_tip_left", "sleeve_right": "sleeve_tip_right", "hem_left": "hem_left", "hem_right": "hem_right"}
    return int(mesh.keypoints[kp[target]]["front"])


def flap_vertices(mesh: GarmentMesh, tuck: Tuck, positions: np.ndarray | None = None) -> np.ndarray:
    """Boolean mask of the vertices that fold under: flap side of the line, connected to the target keypoint."""
    tuck.validate()
    pos = mesh.rest if positions is None else positions
    side = (pos[:, :2] - np.asarray(tuck.point)) @ np.asarray(tuck.normal) > 0
    seed = _tuck_seed_vertex(mesh, tuck.target)
    if not side[seed]:
        raise ValueError(f"tuck {tuck.target}: its keypoint is not on the flap side of the fold line")
    e = unique_edges(mesh.triangles)
    keep = side[e[:, 0]] & side[e[:, 1]]
    e = e[keep]
    n = len(pos)
    g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    _, label = connected_components(g, directed=False)
    flap = side & (label == label[seed])
    if flap.sum() * 2 > n:
        raise ValueError(f"tuck {tuck.target}: the flap holds {flap.sum()} of {n} vertices (fold line does not cut off a flap)")
    return flap


def _inside_triangles(pts: np.ndarray, tri_xy: np.ndarray) -> np.ndarray:
    """True for points inside (or on) any of the (K, 3, 2) triangles."""
    a, b, c = tri_xy[:, 0], tri_xy[:, 1], tri_xy[:, 2]
    v0, v1 = b - a, c - a
    den = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
    out = np.zeros(len(pts), dtype=bool)
    for i0 in range(0, len(pts), 256):
        p = pts[i0:i0 + 256, None, :] - a[None]
        l1 = (p[..., 0] * v1[None, :, 1] - p[..., 1] * v1[None, :, 0]) / den[None]
        l2 = (v0[None, :, 0] * p[..., 1] - v0[None, :, 1] * p[..., 0]) / den[None]
        eps = -1e-9
        out[i0:i0 + 256] = ((l1 >= eps) & (l2 >= eps) & (l1 + l2 <= 1 - eps)).any(axis=1)
    return out


def apply_tuck(mesh: GarmentMesh, tuck: Tuck, positions: np.ndarray | None = None) -> np.ndarray:
    """Positions with the flap folded under (see the module docstring).

    Each layer wraps around the fold axis (height c = back_height +
    1.5 layer_gap, on the fold line) on its own circle: radius rho = its
    lifted height above c, so 0.5 layer_gap for the back layer, layer_gap for
    the seams and 1.5 layer_gap for the front. A flap point at distance w past
    the line sits at angle theta = w / rho on its circle (horizontal offset
    rho sin theta past the line, height c + rho cos theta) and, once
    theta > pi, at w - pi rho back under the shirt at height c - rho. Arc
    length is kept in every layer and the layers keep their order on the fold;
    the outer layer travels further, so the flap's layers shear against each
    other where the seams join them (decision 027 gives the measured strain).

    At this mesh resolution the start is NOT contact-free at the fold: an
    edge (about 2 cm) spans most of a fold whose radius is a few millimetres,
    so its chord cuts through the inner layers (decision 027).
    """
    pos = (mesh.rest if positions is None else positions).copy()
    flap = flap_vertices(mesh, tuck, pos)
    g = mesh.config.layer_gap
    q = np.asarray(tuck.point, dtype=float)
    n = np.asarray(tuck.normal, dtype=float)
    axis_z = mesh.config.back_height + 1.5 * g
    rho = pos[flap, 2] + 2 * g - axis_z
    if (rho <= 0).any():
        raise ValueError("apply_tuck needs the flat stacked state (every flap vertex above back_height - 0.5 layer_gap)")
    w_flap = (pos[flap, :2] - q) @ n
    theta = w_flap / rho
    wrapped = theta <= math.pi
    offset = np.where(wrapped, rho * np.sin(np.minimum(theta, math.pi)), -(w_flap - math.pi * rho))
    flap_xy = pos[flap, :2] + np.outer(offset - w_flap, n)
    # Landing area of the flap: its triangles at their folded (x, y).
    folded_xy = pos[:, :2].copy()
    folded_xy[flap] = flap_xy
    ftri = mesh.triangles[flap[mesh.triangles].all(axis=1)]
    land = folded_xy[ftri.reshape(-1)].reshape(-1, 3, 2)
    rest_side = ~flap
    over = np.zeros(len(pos), dtype=bool)
    over[rest_side] = _inside_triangles(pos[rest_side, :2], land)
    lift = np.zeros(len(pos))
    lift[over] = 2 * g
    ramp = tuck.ramp_edges * mesh.edge_length
    others = rest_side & ~over
    if over.any() and others.any():
        dist, _ = cKDTree(pos[over, :2]).query(pos[others, :2])
        lift[others] = np.where(dist < ramp, 2 * g * 0.5 * (1 + np.cos(math.pi * dist / ramp)), 0.0)
    pos[rest_side, 2] += lift[rest_side]
    pos[flap, :2] = flap_xy
    pos[flap, 2] = np.where(wrapped, axis_z + rho * np.cos(np.minimum(theta, math.pi)), axis_z - rho)
    return pos


def perturb(mesh: GarmentMesh, ridges: list[Ridge] | tuple[Ridge, ...] = (), tuck: Tuck | None = None) -> np.ndarray:
    """Initial positions: the rest mesh with the tuck (if any), then each ridge in order."""
    pos = mesh.rest.copy() if tuck is None else apply_tuck(mesh, tuck)
    for r in ridges:
        pos = ridge_map(r, pos)
    return pos


def ridge_dict(r: Ridge) -> dict:
    d = asdict(r)
    d["centre"] = [float(x) for x in r.centre]
    return d


def tuck_dict(t: Tuck | None) -> dict | None:
    if t is None:
        return None
    d = asdict(t)
    d["point"] = [float(x) for x in t.point]
    d["normal"] = [float(x) for x in t.normal]
    return d
