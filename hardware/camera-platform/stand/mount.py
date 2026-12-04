"""The kinematic mount between the cradle and the adapter: a Maxwell three-groove coupling (decision 032).

Three 1/4 in steel balls sit in the cradle's top face. Each meets a vee made of two more steel balls set
sqrt(2) d apart in the adapter's lower face, so each ball touches its pair with contact normals 45 deg off the
preload direction: six point contacts, one per rigid-body freedom (exact constraint). Each vee's axis points at
the incentre of the ball triangle, so the normals of the planes of each ball's two contact forces bisect the
triangle's angles (Slocum 2010's stability rule, params.SOURCES["slocum_2010"]). Magnets above the vees pull the
cradle's balls up into them (Kim, Slocum and Scott 2022 preload their Maxwell clamp the same way); their pull is
UNVERIFIED (the vendor publishes none), so the contact stiffness below is computed at a stated design preload.

Repeatability is not computed from first principles: Slocum 2010 reports steel-on-steel couplings near one
micron when new and about ten microns after hundreds of cycles, and tens of microns for compliant (sheet-metal)
vees; this coupling has steel contacts on printed seats, so its repeatability is UNVERIFIED and the hardware phase
measures it (README, check H2). image_error() turns a contact-repeatability level into pixels.
"""

from __future__ import annotations

import math

import numpy as np

from . import geometry as G
from . import optics
from . import params as P


def _incentre(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    la, lb, lc = np.linalg.norm(b - c), np.linalg.norm(c - a), np.linalg.norm(a - b)
    return (la * a + lb * b + lc * c) / (la + lb + lc)


def layout() -> dict:
    """Ball centres (zone frame, m), vee axes and the six contacts (points, unit normals on the cradle)."""
    cp = G.camera_pose()
    st = G.stack()
    x0, y0 = float(cp["centre"][0]), float(cp["centre"][1])
    balls = np.array([[x0 + bx, y0 + by, st["ball_z"]] for bx, by in P.COUPLING_BALLS_XY])
    inc = _incentre(*[b[:2] for b in balls])
    r = P.BALL_D / 2
    axes, pairs, contacts, normals = [], [], [], []
    for b in balls:
        ax = inc - b[:2]
        ax = ax / np.linalg.norm(ax)
        perp = np.array([-ax[1], ax[0]])
        axes.append(ax)
        for s in (-1, 1):
            pc = np.array([b[0] + s * st["pair_offset"] * perp[0], b[1] + s * st["pair_offset"] * perp[1], st["pair_z"]])
            pairs.append(pc)
            n = (pc - b) / np.linalg.norm(pc - b)  # from the cradle ball toward the pair ball
            contacts.append(b + n * r)
            normals.append(-n)  # the force the adapter's ball puts on the cradle points away from it
    return {"balls": balls, "pairs": np.array(pairs), "axes": np.array(axes), "incentre": inc,
            "contacts": np.array(contacts), "normals": np.array(normals), "camera_centre": np.asarray(cp["centre"], float)}


def constraint_matrix(lay: dict | None = None, about: np.ndarray | None = None) -> np.ndarray:
    """6 x 6: row i = [n_i, (p_i - o) x n_i], the wrench line of contact i about point o (default: the camera centre)."""
    lay = lay or layout()
    o = lay["camera_centre"] if about is None else np.asarray(about, float)
    return np.array([np.r_[n, np.cross(p - o, n)] for p, n in zip(lay["contacts"], lay["normals"])])


def check_constraint() -> dict:
    A = constraint_matrix()
    s = np.linalg.svd(A, compute_uv=False)
    return {"rank": int(np.linalg.matrix_rank(A, tol=1e-9)), "condition": float(s[0] / s[-1]),
            "exact_constraint": bool(np.linalg.matrix_rank(A, tol=1e-9) == 6)}


def hertz_ball_ball(force_n: float) -> dict:
    """Hertz contact of two equal steel balls (params.BALL_D) under a normal force: approach and stiffness."""
    R = P.BALL_D / 2
    R_eff = R / 2
    E_star = 1.0 / (2 * (1 - P.STEEL_POISSON**2) / P.STEEL_E_PA)
    delta = (9 * force_n**2 / (16 * R_eff * E_star**2)) ** (1 / 3)
    a = (3 * force_n * R_eff / (4 * E_star)) ** (1 / 3)
    p0 = 3 * force_n / (2 * math.pi * a * a)
    return {"approach_m": delta, "stiffness_n_per_m": 1.5 * force_n / delta, "contact_radius_m": a, "peak_pressure_pa": p0}


def coupling_stiffness(preload_per_ball_n: float = P.DESIGN_PRELOAD_N) -> dict:
    """The coupling's 6 x 6 stiffness at the camera centre and the camera's move under a 1 N force at its centre."""
    lay = layout()
    c45 = math.cos(math.radians(P.VEE_HALF_ANGLE_DEG))
    fc = preload_per_ball_n / (2 * c45)
    h = hertz_ball_ball(fc)
    A = constraint_matrix(lay)
    K = h["stiffness_n_per_m"] * A.T @ A
    C = np.linalg.inv(K)
    moves = {}
    for k, ax in enumerate("xyz"):
        f = np.zeros(6)
        f[k] = P.DISTURBANCE_FORCE
        u = C @ f
        moves[ax] = {"translation_um": float(np.linalg.norm(u[:3]) * 1e6), "rotation_urad": float(np.linalg.norm(u[3:]) * 1e6)}
    return {"preload_per_ball_n": preload_per_ball_n, "contact_force_n": fc, "hertz": h, "camera_move_per_1N": moves}


def image_error(sigma_m: float, n_trials: int = 2000, seed: int = 0) -> dict:
    """Camera pose scatter (and image shift) when each of the six contacts seats with an independent normal error
    of standard deviation sigma_m (m): the first-order pose change solves A dq = eps."""
    lay = layout()
    A = constraint_matrix(lay)
    Ainv = np.linalg.inv(A)
    rng = np.random.default_rng(seed)
    cam = optics.Camera()
    mx, rms, rot, trans = [], [], [], []
    for _ in range(n_trials):
        dq = Ainv @ rng.normal(0.0, sigma_m, 6)
        s = cam.shift_px(dq[:3], dq[3:])
        mx.append(s["max_px"])
        rms.append(s["rms_px"])
        trans.append(np.linalg.norm(dq[:3]))
        rot.append(np.linalg.norm(dq[3:]))
    return {"sigma_um": sigma_m * 1e6, "trials": n_trials, "seed": seed,
            "max_px_p50": float(np.percentile(mx, 50)), "max_px_p95": float(np.percentile(mx, 95)),
            "rms_px_p95": float(np.percentile(rms, 95)), "translation_um_p95": float(np.percentile(trans, 95) * 1e6),
            "rotation_urad_p95": float(np.percentile(rot, 95) * 1e6)}
