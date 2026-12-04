"""ChArUco board, detection and the camera's extrinsics on the table plane (decision 035).

Spec 9 E3, "Camera": extrinsics from a printed ChArUco board on the work surface,
cross-checked by gripper touches; residual <= 3 mm on the table plane.

Board (one page, hardware/calibration/charuco-board-<paper>.pdf): OpenCV's
DICT_4X4_50, 5 x 7 squares of 27 mm, 20 mm markers, so 24 interior corners on a
4 x 6 lattice. OpenCV's board frame O has its origin at the board's top-left
corner, x to the right and y down the page (z into the table). The sheet frame
S used everywhere else has its origin at the board's centre, x to the page's
right, y up the page, z up out of the table.

Why several placements: one page seen from 0.94 m pins the board's own plane
poorly in tilt, and a tilt error grows with distance from the board. Five
placements spread over the table, fitted together with one camera pose and the
board lying on one plane, keep points 0.35 m from the reference board several
times closer to the truth than one placement does (decision 035; numbers in its
registered study, real.calibration.study). The reference placement R0 (at the
zone origin, where both arms touch T1..T4) fixes the in-plane frame; the others
only shape the plane and are free in x, y and yaw.

The cross-check (spec E3): both arms touch the check corners C1..C4 of the
board at R0; the camera's back-projection of those corners onto the table and
the arms' touch points (both in the zone frame W) must agree to <= 3 mm RMS
(cross_check_summary).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from real.calibration import frames as fr

DICTIONARY = cv2.aruco.DICT_4X4_50
SQUARES = (5, 7)  # across, down the page
SQUARE_M = 0.027
MARKER_M = 0.020
RESIDUAL_BAR_M = 0.003  # spec 9 E3: residual <= 3 mm on the table plane
# Shared touch points T1..T4: printed crosses outside the board, 160 x 200 mm apart (top-left, top-right,
# bottom-left, bottom-right), in the sheet frame S. Both arms touch them (shared.py). They are printed outside
# the board, not on its corners, for leverage: the board's outermost interior corners are only 81 x 135 mm
# apart, which leaves the relative yaw of the two arms 1.7x noisier (decision 035, registered study).
TOUCH_POINTS_S = ((-0.080, 0.100), (0.080, 0.100), (-0.080, -0.100), (0.080, -0.100))
TOUCH_LABELS = ("T1", "T2", "T3", "T4")
# Interior corners (ids: row-major from the top-left of the page, 4 per row) touched for the camera cross-check
# only, never fitted: C1..C4.
CHECK_CORNERS = (5, 10, 13, 18)
CHECK_LABELS = ("C1", "C2", "C3", "C4")
# Placements in the zone frame W (x, y in m, yaw in deg): R0 is the reference the arms touch; the rest shape the
# plane. Any spot within about 3 cm and 15 deg of these does: the fit solves for each placement's pose.
PLACEMENTS_W = ((0.0, 0.0, 0.0), (-0.22, 0.20, 0.0), (0.22, 0.20, 0.0), (-0.22, -0.20, 0.0), (0.22, -0.20, 0.0))


def dictionary():
    return cv2.aruco.getPredefinedDictionary(DICTIONARY)


def board() -> cv2.aruco.CharucoBoard:
    b = cv2.aruco.CharucoBoard(SQUARES, SQUARE_M, MARKER_M, dictionary())
    b.setLegacyPattern(False)
    return b


def board_size_m() -> tuple[float, float]:
    return SQUARES[0] * SQUARE_M, SQUARES[1] * SQUARE_M


def T_S_O() -> np.ndarray:
    """Sheet frame S from OpenCV's board frame O (x_S = x_O - W/2, y_S = H/2 - y_O, z_S = -z_O)."""
    w, h = board_size_m()
    return np.array([[1.0, 0, 0, -w / 2], [0, -1.0, 0, h / 2], [0, 0, -1.0, 0], [0, 0, 0, 1.0]])


def touch_points_S() -> np.ndarray:
    """(4, 3) shared touch crosses T1..T4 in the sheet frame S (z = 0)."""
    return np.array([[x, y, 0.0] for x, y in TOUCH_POINTS_S])


def corners_O() -> np.ndarray:
    """(24, 3) interior corners in O, indexed by ChArUco corner id."""
    return np.asarray(board().getChessboardCorners(), dtype=float)


def corners_S() -> np.ndarray:
    """(24, 3) interior corners in the sheet frame S (z = 0), indexed by corner id."""
    return fr.apply(T_S_O(), corners_O())


def marker_cells() -> list[tuple[int, np.ndarray, np.ndarray]]:
    """Per marker: (id, top-left corner in O (x, y), its (6, 6) bit image: 1 = white, 0 = black, border included)."""
    b = board()
    d = dictionary()
    out = []
    for mid, pts in zip(np.asarray(b.getIds()).ravel(), b.getObjPoints()):
        bits = cv2.aruco.generateImageMarker(d, int(mid), 6, borderBits=1) // 255
        out.append((int(mid), np.asarray(pts, float)[0, :2], bits))
    return out


def black_squares() -> list[tuple[int, int]]:
    """(column, row) of the black squares, from the top-left of the page (OpenCV's non-legacy layout)."""
    nx, ny = SQUARES
    # Markers sit in the white squares; OpenCV >= 4.6 (non-legacy) starts with a black square at the top-left.
    return [(c, r) for r in range(ny) for c in range(nx) if (r + c) % 2 == 0]


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------


@dataclass
class Detection:
    corners_px: np.ndarray  # (N, 2) pixel coordinates (OpenCV: x right, y down, centre of pixel 0 at 0)
    ids: np.ndarray  # (N,) interior corner ids
    n_markers: int


def detect(image: np.ndarray) -> Detection:
    """ChArUco interior corners in an 8-bit grey or BGR/RGB image (rectified, so no distortion)."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    cp = cv2.aruco.CharucoParameters()
    dp = cv2.aruco.DetectorParameters()
    det = cv2.aruco.CharucoDetector(board(), cp, dp)
    corners, ids, mcorners, mids = det.detectBoard(gray)
    if ids is None or len(ids) == 0:
        return Detection(np.zeros((0, 2)), np.zeros(0, int), 0 if mids is None else len(mids))
    return Detection(np.asarray(corners, float).reshape(-1, 2), np.asarray(ids, int).ravel(), 0 if mids is None else len(mids))


# ---------------------------------------------------------------------------
# Camera pose on the table plane
# ---------------------------------------------------------------------------


def project(p_c: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Pinhole projection of camera-frame points (OpenCV axes) to pixels."""
    uv = p_c[:, :2] / p_c[:, 2:3]
    return uv @ k[:2, :2].T + k[:2, 2]


def pose_single(det: Detection, k: np.ndarray) -> np.ndarray:
    """T_C_S (camera from sheet) of one placement: IPPE, then Levenberg-Marquardt refinement."""
    if len(det.ids) < 4:
        raise ValueError(f"need at least 4 corners, got {len(det.ids)}")
    obj = corners_S()[det.ids]
    ok, rv, tv = cv2.solvePnP(obj, det.corners_px, k, None, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        raise RuntimeError("solvePnP (IPPE) failed")
    rv, tv = cv2.solvePnPRefineLM(obj, det.corners_px, k, None, rv, tv)
    return fr.hom(cv2.Rodrigues(rv)[0], tv.ravel())


@dataclass
class CameraFit:
    T_S0_C: np.ndarray  # camera pose in the reference placement's sheet frame (OpenCV camera axes)
    placements_S0: list[np.ndarray]  # T_S0_Sk for every placement (k = 0 is the identity)
    reproj_px: np.ndarray  # all corner reprojection errors after the fit (pixels)
    plane_residual_m: np.ndarray  # per corner: |detected corner back-projected to the plane - its model position| (table plane)
    n_corners: list[int]
    extra: dict = field(default_factory=dict)

    @property
    def reproj_rms_px(self) -> float:
        return float(np.sqrt(np.mean(self.reproj_px**2)))

    @property
    def plane_rms_m(self) -> float:
        return float(np.sqrt(np.mean(self.plane_residual_m**2)))

    @property
    def plane_max_m(self) -> float:
        return float(np.max(self.plane_residual_m))


def fit_camera(dets: list[Detection], k: np.ndarray, *, ref: int = 0) -> CameraFit:
    """One camera pose and the in-plane pose of every placement, all boards on one plane (the reference's z = 0).

    Parameters: the camera's rotation vector and centre in S0 (6), then (x, y, yaw) of every other placement in
    S0. Minimises the corner reprojection error (pixels). The reference placement fixes the frame.
    """
    if not 0 <= ref < len(dets):
        raise ValueError("bad reference index")
    order = [ref] + [i for i in range(len(dets)) if i != ref]
    obj = corners_S()
    t_c_s0 = pose_single(dets[ref], k)
    t_s0_c = fr.inv(t_c_s0)
    x0 = list(Rotation.from_matrix(t_s0_c[:3, :3]).as_rotvec()) + list(t_s0_c[:3, 3])
    for i in order[1:]:
        t_s0_si = t_s0_c @ pose_single(dets[i], k)
        x0 += [t_s0_si[0, 3], t_s0_si[1, 3], fr.yaw_of(t_s0_si[:3, :3])]

    def placement(x, j):  # j-th entry of `order`
        if j == 0:
            return np.eye(4)
        a, b, c = x[6 + 3 * (j - 1):9 + 3 * (j - 1)]
        return fr.planar(a, b, c)

    def cam(x):
        return fr.hom(Rotation.from_rotvec(x[:3]).as_matrix(), x[3:6])

    def residual(x):
        t_c_s0_ = fr.inv(cam(x))
        out = []
        for j, i in enumerate(order):
            p = fr.apply(t_c_s0_ @ placement(x, j), obj[dets[i].ids])
            out.append((project(p, k) - dets[i].corners_px).ravel())
        return np.concatenate(out)

    sol = least_squares(residual, np.array(x0), method="lm", xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=2000)
    t_s0_c = cam(sol.x)
    pl = [None] * len(dets)
    for j, i in enumerate(order):
        pl[i] = placement(sol.x, j)
    res = residual(sol.x).reshape(-1, 2)
    plane = []
    for i, d in enumerate(dets):
        on_plane = pixel_to_plane(d.corners_px, k, t_s0_c)
        model = fr.apply(pl[i], obj[d.ids])
        plane.append(np.linalg.norm(on_plane[:, :2] - model[:, :2], axis=1))
    return CameraFit(t_s0_c, pl, np.linalg.norm(res, axis=1), np.concatenate(plane), [len(d.ids) for d in dets],
                     {"nfev": int(sol.nfev), "status": int(sol.status)})


def pixel_to_plane(uv: np.ndarray, k: np.ndarray, t_w_c: np.ndarray, z: float = 0.0) -> np.ndarray:
    """Intersect the pixel rays with the plane z = z of frame W (t_w_c: camera pose in W, OpenCV axes)."""
    uv = np.atleast_2d(np.asarray(uv, float))
    rays_c = np.linalg.solve(k, np.c_[uv, np.ones(len(uv))].T).T
    rays_w = rays_c @ t_w_c[:3, :3].T
    c = t_w_c[:3, 3]
    s = (z - c[2]) / rays_w[:, 2]
    return c + rays_w * s[:, None]


def cross_check(uv: np.ndarray, arm_points_w: np.ndarray, k: np.ndarray, t_w_c: np.ndarray) -> np.ndarray:
    """Table-plane distance (m) between where the camera puts each pixel and where the arm touched it (both in W)."""
    cam_pts = pixel_to_plane(uv, k, t_w_c)
    return np.linalg.norm(cam_pts[:, :2] - np.asarray(arm_points_w, float)[:, :2], axis=1)


RETOUCH_M = 0.005  # a single check touch this far off is re-touched before the residual is read (a slipped touch)


def cross_check_summary(res_m: np.ndarray) -> dict:
    """Spec E3's camera bar on the cross-check residuals of every check touch (both arms): RMS <= 3 mm.

    The residual is read as the RMS over the touches (decision 035): one touch carries the touch noise (PRIOR
    1 mm per axis, so a single touch passes 3 mm about 1% of the time on noise alone), the RMS the calibration.
    """
    r = np.asarray(res_m, float).ravel()
    rms = float(np.sqrt(np.mean(r**2)))
    return {"rms_mm": rms * 1e3, "max_mm": float(r.max() * 1e3), "n": int(r.size), "pass": rms <= RESIDUAL_BAR_M,
            "retouch": [int(i) for i in np.flatnonzero(r > RETOUCH_M)]}
