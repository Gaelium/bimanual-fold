"""A small 3-D frame finite-element model: Euler-Bernoulli beams, rigid offset masses, joint springs.

Used for the camera stand's stiffness (decision 032): the first natural frequencies, the static deflection
under the stand's own weight and under stated forces, and from these the camera's pose change.

Conventions. Every node has six degrees of freedom [ux, uy, uz, rx, ry, rz] in the world frame (m, rad).
A beam element joins two nodes with a prismatic section (area A, second moments Iy and Iz about its
local axes, torsion constant J, mass per metre). Its local x runs from node i to node j; local y is the
component of `ref` perpendicular to x (default world z, or world x for a vertical member) and local z
completes the right-handed frame. Stiffness and consistent mass are the textbook 12 x 12 matrices
(Przemieniecki, Theory of Matrix Structural Analysis, ch. 5 and 11; the same matrices as any 3-D frame
code); torsional rotary inertia uses the polar moment Iy + Iz. Shear deformation is neglected, which is
right for members over 10 section depths long, as every metal member of the stand is.

A rigid offset mass sits at a point p, carried rigidly by a node n: its velocity is v_n + w_n x (p - x_n).
A joint spring joins two nodes with translational and rotational stiffness (diagonal, world axes): a
semi-rigid connection when the two nodes coincide.

Array sizes depend only on the number of nodes (6 per node), which the caller fixes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import linalg

G0 = 9.80665  # standard gravity (m/s^2)


@dataclass(frozen=True)
class Section:
    """A prismatic member's section and material (SI units: m^2, m^4, kg/m, Pa)."""

    name: str
    A: float
    Iy: float
    Iz: float
    J: float
    mass_per_m: float
    E: float
    G: float


@dataclass(frozen=True)
class Element:
    i: int
    j: int
    section: Section
    ref: tuple[float, float, float] | None = None
    name: str = ""


@dataclass(frozen=True)
class OffsetMass:
    node: int
    point: tuple[float, float, float]
    mass: float
    inertia: tuple[float, float, float] = (0.0, 0.0, 0.0)  # about the point, world axes (kg m^2)
    name: str = ""


@dataclass(frozen=True)
class Spring:
    i: int
    j: int
    k_trans: tuple[float, float, float]
    k_rot: tuple[float, float, float]
    name: str = ""


@dataclass
class Frame:
    nodes: list[np.ndarray] = field(default_factory=list)
    node_names: list[str] = field(default_factory=list)
    elements: list[Element] = field(default_factory=list)
    masses: list[OffsetMass] = field(default_factory=list)
    springs: list[Spring] = field(default_factory=list)
    fixed: dict[int, tuple[int, ...]] = field(default_factory=dict)  # node -> fixed dof indices (0..5)

    def add_node(self, xyz, name: str = "") -> int:
        self.nodes.append(np.asarray(xyz, dtype=float).copy())
        self.node_names.append(name)
        return len(self.nodes) - 1

    def node(self, name: str) -> int:
        return self.node_names.index(name)

    def add_beam(self, a: int, b: int, section: Section, n_sub: int = 1, ref=None, name: str = "") -> list[int]:
        """A member from node a to node b, split into n_sub elements (new nodes between). Returns its node chain."""
        if n_sub < 1:
            raise ValueError("n_sub must be >= 1")
        pa, pb = self.nodes[a], self.nodes[b]
        chain = [a]
        for k in range(1, n_sub):
            chain.append(self.add_node(pa + (pb - pa) * k / n_sub, f"{name}#{k}"))
        chain.append(b)
        for p, q in zip(chain[:-1], chain[1:]):
            self.elements.append(Element(p, q, section, None if ref is None else tuple(ref), name))
        return chain

    def fix(self, node: int, dofs=(0, 1, 2, 3, 4, 5)) -> None:
        self.fixed[node] = tuple(sorted(set(self.fixed.get(node, ())) | set(dofs)))

    @property
    def ndof(self) -> int:
        return 6 * len(self.nodes)

    def structural_mass_kg(self) -> float:
        return float(sum(e.section.mass_per_m * np.linalg.norm(self.nodes[e.j] - self.nodes[e.i]) for e in self.elements))

    def total_mass_kg(self) -> float:
        return self.structural_mass_kg() + float(sum(m.mass for m in self.masses))


# ---------------------------------------------------------------------------
# Element matrices
# ---------------------------------------------------------------------------


def local_axes(p: np.ndarray, q: np.ndarray, ref=None) -> np.ndarray:
    """Rows: local x, y, z in world coordinates."""
    x = q - p
    L = float(np.linalg.norm(x))
    if L <= 0.0:
        raise ValueError("zero-length element")
    x = x / L
    if ref is None:
        ref = np.array([0.0, 0.0, 1.0]) if abs(x[2]) < 0.99 else np.array([1.0, 0.0, 0.0])
    ref = np.asarray(ref, float)
    y = ref - (ref @ x) * x
    ny = float(np.linalg.norm(y))
    if ny < 1e-9:
        raise ValueError("ref is parallel to the element")
    y = y / ny
    z = np.cross(x, y)
    return np.vstack([x, y, z])


def beam_stiffness_local(L: float, s: Section) -> np.ndarray:
    E, G, A, Iy, Iz, J = s.E, s.G, s.A, s.Iy, s.Iz, s.J
    k = np.zeros((12, 12))
    a = E * A / L
    k[0, 0] = k[6, 6] = a
    k[0, 6] = k[6, 0] = -a
    t = G * J / L
    k[3, 3] = k[9, 9] = t
    k[3, 9] = k[9, 3] = -t
    # Bending in the local x-y plane (displacement v, rotation rz): indices 1, 5, 7, 11.
    b = E * Iz
    idx = [1, 5, 7, 11]
    kb = np.array([[12, 6 * L, -12, 6 * L],
                   [6 * L, 4 * L * L, -6 * L, 2 * L * L],
                   [-12, -6 * L, 12, -6 * L],
                   [6 * L, 2 * L * L, -6 * L, 4 * L * L]]) * b / L**3
    k[np.ix_(idx, idx)] += kb
    # Bending in the local x-z plane (displacement w, rotation ry): indices 2, 4, 8, 10; ry = -dw/dx.
    b = E * Iy
    idx = [2, 4, 8, 10]
    kb = np.array([[12, -6 * L, -12, -6 * L],
                   [-6 * L, 4 * L * L, 6 * L, 2 * L * L],
                   [-12, 6 * L, 12, 6 * L],
                   [-6 * L, 2 * L * L, 6 * L, 4 * L * L]]) * b / L**3
    k[np.ix_(idx, idx)] += kb
    return k


def beam_mass_local(L: float, s: Section) -> np.ndarray:
    mu = s.mass_per_m
    m = np.zeros((12, 12))
    ax = mu * L / 6.0 * np.array([[2.0, 1.0], [1.0, 2.0]])
    m[np.ix_([0, 6], [0, 6])] += ax
    jp = (s.Iy + s.Iz) / s.A  # rotary inertia per unit mass about the axis (m^2)
    m[np.ix_([3, 9], [3, 9])] += ax * jp
    c = mu * L / 420.0
    mb = np.array([[156, 22 * L, 54, -13 * L],
                   [22 * L, 4 * L * L, 13 * L, -3 * L * L],
                   [54, 13 * L, 156, -22 * L],
                   [-13 * L, -3 * L * L, -22 * L, 4 * L * L]]) * c
    m[np.ix_([1, 5, 7, 11], [1, 5, 7, 11])] += mb
    mz = np.array([[156, -22 * L, 54, 13 * L],
                   [-22 * L, 4 * L * L, -13 * L, -3 * L * L],
                   [54, -13 * L, 156, 22 * L],
                   [13 * L, -3 * L * L, 22 * L, 4 * L * L]]) * c
    m[np.ix_([2, 4, 8, 10], [2, 4, 8, 10])] += mz
    return m


def _T(R: np.ndarray) -> np.ndarray:
    T = np.zeros((12, 12))
    for b in range(4):
        T[3 * b:3 * b + 3, 3 * b:3 * b + 3] = R
    return T


def _skew(r: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -r[2], r[1]], [r[2], 0.0, -r[0]], [-r[1], r[0], 0.0]])


def rigid_offset(r: np.ndarray) -> np.ndarray:
    """3 x 6 map from a node's [u, theta] to the displacement of a point at offset r: u + theta x r."""
    return np.hstack([np.eye(3), -_skew(np.asarray(r, float))])


# ---------------------------------------------------------------------------
# Assembly and solution
# ---------------------------------------------------------------------------


def assemble(frame: Frame) -> tuple[np.ndarray, np.ndarray]:
    n = frame.ndof
    K = np.zeros((n, n))
    M = np.zeros((n, n))
    for e in frame.elements:
        p, q = frame.nodes[e.i], frame.nodes[e.j]
        L = float(np.linalg.norm(q - p))
        T = _T(local_axes(p, q, e.ref))
        dofs = np.r_[6 * e.i:6 * e.i + 6, 6 * e.j:6 * e.j + 6]
        K[np.ix_(dofs, dofs)] += T.T @ beam_stiffness_local(L, e.section) @ T
        M[np.ix_(dofs, dofs)] += T.T @ beam_mass_local(L, e.section) @ T
    for m in frame.masses:
        r = np.asarray(m.point, float) - frame.nodes[m.node]
        B = rigid_offset(r)
        dofs = np.r_[6 * m.node:6 * m.node + 6]
        M[np.ix_(dofs, dofs)] += m.mass * B.T @ B
        Ir = np.zeros((6, 6))
        Ir[3:, 3:] = np.diag(m.inertia)
        M[np.ix_(dofs, dofs)] += Ir
    for s in frame.springs:
        k = np.diag(np.r_[s.k_trans, s.k_rot])
        di, dj = np.r_[6 * s.i:6 * s.i + 6], np.r_[6 * s.j:6 * s.j + 6]
        K[np.ix_(di, di)] += k
        K[np.ix_(dj, dj)] += k
        K[np.ix_(di, dj)] -= k
        K[np.ix_(dj, di)] -= k
    return K, M


def free_dofs(frame: Frame) -> np.ndarray:
    fixed = {6 * n + d for n, ds in frame.fixed.items() for d in ds}
    return np.array([i for i in range(frame.ndof) if i not in fixed], dtype=int)


def solve_static(frame: Frame, F: np.ndarray) -> np.ndarray:
    """Displacements (ndof,) under the load vector F (ndof,), fixed dofs at zero."""
    K, _ = assemble(frame)
    f = free_dofs(frame)
    u = np.zeros(frame.ndof)
    u[f] = linalg.solve(K[np.ix_(f, f)], F[f], assume_a="sym")
    return u


def gravity_load(frame: Frame, g: float = G0) -> np.ndarray:
    """Consistent nodal loads of self-weight and the offset masses' weight (gravity along -z)."""
    _, M = assemble(frame)
    a = np.zeros(frame.ndof)
    a[2::6] = -g  # every node accelerates -g along z; rotations zero (a rigid translation)
    return M @ a


def point_load(frame: Frame, node: int, force, at=None) -> np.ndarray:
    """A force (N) applied at a point `at` carried rigidly by `node` (default the node itself)."""
    F = np.zeros(frame.ndof)
    r = np.zeros(3) if at is None else np.asarray(at, float) - frame.nodes[node]
    F[6 * node:6 * node + 6] += rigid_offset(r).T @ np.asarray(force, float)
    return F


def modes(frame: Frame, n: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """The n lowest natural frequencies (Hz) and mode shapes (ndof, n), mass-normalised."""
    K, M = assemble(frame)
    f = free_dofs(frame)
    Kf, Mf = K[np.ix_(f, f)], M[np.ix_(f, f)]
    n = min(n, len(f))
    # Joint hubs between springs carry no mass, so M may be singular; K (supported) is positive definite.
    # Solve M v = (1 / w^2) K v and keep the n largest 1 / w^2 (the n lowest frequencies).
    lam, v = linalg.eigh(Mf, Kf, subset_by_index=[len(f) - n, len(f) - 1])
    order = np.argsort(-lam)
    lam, v = lam[order], v[:, order]
    w2 = 1.0 / lam
    v = v / np.sqrt(np.einsum("ij,ij->j", v, Mf @ v))  # mass-normalise
    shapes = np.zeros((frame.ndof, v.shape[1]))
    shapes[f] = v
    return np.sqrt(np.maximum(w2, 0.0)) / (2 * math.pi), shapes


def node_pose_change(u: np.ndarray, node: int) -> tuple[np.ndarray, np.ndarray]:
    """(translation, small rotation vector) of a node."""
    return u[6 * node:6 * node + 3].copy(), u[6 * node + 3:6 * node + 6].copy()
