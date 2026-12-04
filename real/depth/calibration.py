"""ZED factory calibration files and stereo rectification (spec 9 E1; decision 034).

The ZED Mini streams raw, unrectified side-by-side images over UVC on the Mac (spec 2). The Mac pipeline rectifies them
with the unit's factory calibration, a per-serial `SN<serial>.conf` file from `https://calib.stereolabs.com/?SN=<serial>`.
The real serial arrives in the hardware phase; until then the parser is tested on synthetic files.

File format (sources fetched 2026-12-04, SOURCES below): a plain-text INI file.
- `[LEFT_CAM_<RES>]`, `[RIGHT_CAM_<RES>]` per resolution, `<RES>` in 2K, FHD, HD, VGA for the ZED Mini (HD2K 2208 x 1242,
  HD1080 1920 x 1080, HD720 1280 x 720, WVGA 672 x 376): `fx`, `fy`, `cx`, `cy` in pixels and a radial-tangential
  distortion `k1`, `k2`, `p1`, `p2`, `k3`.
- Optional resolution-independent `[LEFT_DISTO]`, `[RIGHT_DISTO]`: radial-tangential `k1`-`k6`, `p1`, `p2`, or a fisheye
  model with `k1`-`k4` only. When present they replace the per-resolution coefficients.
- `[STEREO]`: `Baseline` (mm, stored as its absolute value), `TY`, `TZ` (mm; some files write `TY_<RES>`, `TZ_<RES>`), and
  per resolution `RX_<RES>`, `CV_<RES>` (also written `RY_<RES>`), `RZ_<RES>`: a Rodrigues rotation vector.
- `[MISC]`: metadata (`Sensor_ID`), ignored.

How the stereo block becomes OpenCV's (R, T): Stereolabs' own OpenCV path for raw UVC frames, zed-open-capture's
`initCalibration`, builds R = Rodrigues(RX, CV, RZ) and T = (Baseline, TY, TZ) and calls `cv::stereoRectify` with
`CALIB_ZERO_DISPARITY`, alpha 0 and the image size. This module passes T = -(Baseline, TY, TZ) instead: OpenCV's
convention is x_right = R x_left + T, whose x component is negative for a right camera to the right of the left one (the
Stereolabs forum: the file stores the absolute baseline and the SDK uses -abs(baseline)). Negating the whole vector gives
the same rectifying rotations R1 and R2 (stereoRectify aligns +T or -T with the x axis), the same P1, and OpenCV's usual
sign for P2 (P2[0, 3] < 0, positive disparities); `tests/test_depth_calibration.py` checks that equivalence. Whether TY,
TZ and R carry the signs this reading gives them is **UNVERIFIED** until a real unit's file and frames: the hardware
phase runs `rectification_row_error` on a real rectified pair (vertical offset of matched features, expected well under
0.5 px) before any accuracy capture.

Which TY and TZ keys. zed-open-capture reads only `ty_<res>` and `tz_<res>` (default 0) and never an unsuffixed `TY` or
`TZ`; the help article's example writes `TY=0` and `TZ=0` with no suffix. This module takes `TY_<res>` / `TZ_<res>` when
present, else the unsuffixed `TY` / `TZ` (`_stereo_value`). So on a file whose only TY is an unsuffixed nonzero value it
does NOT give zed-open-capture's rectification (zed-open-capture would use 0). The equivalence test above feeds this
module's own parsed TY into the zed-open-capture reference, so it shows the sign convention, not this key choice. Which
reading a real file needs is part of the same **UNVERIFIED** reading, settled by the same row-error check.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

FETCHED = "2026-12-04"
SOURCES = {
    "calibration_file": {
        "url": "https://support.stereolabs.com/hc/en-us/articles/360007497173-What-is-the-calibration-file",
        "title": "What is the calibration file? (Stereolabs Help Center)",
        "sha256": "7d822ea826937b8c3e9aaf7cb4dbd8891fde172dfa3771960b596fb7120fd952",
        "used_for": "[LEFT_CAM_2K] fx, fy, cx, cy, k1, k2, p1, p2, k3; [STEREO] Baseline (mm), TY, TZ, CV_* (also RY_*), RX_*, "
                    "RZ_* in Rodrigues notation; 'the position of the right sensor from the left sensor'",
    },
    "camera_calibration_docs": {
        "url": "https://www.stereolabs.com/docs/video/camera-calibration/",
        "title": "Camera Calibration (Stereolabs documentation)",
        "sha256": "883f6732c334d397f5304400b378c8450b060372a501695c3532c863ab9897ce",
        "used_for": "file structure: [LEFT_CAM_<RES>]/[RIGHT_CAM_<RES>] (2K, FHD, HD, VGA), [LEFT_DISTO]/[RIGHT_DISTO] (radial-"
                    "tangential k1-k6, p1, p2, or fisheye k1-k4), [STEREO], [MISC]; download URL "
                    "https://calib.stereolabs.com/?SN=<serial>; the ZED Mini's calibration is not stored on the camera",
    },
    "baseline_sign": {
        "url": "https://community.stereolabs.com/t/baseline-value-in-conf-calibration-file/283",
        "title": "Baseline value in .conf calibration file (Stereolabs forum; answer by a Stereolabs staff member)",
        "sha256": "58d07c4885d2247bc477abae55b3cb5bac5196b003502998d38d64cd77287fb4",
        "used_for": "'in the conf file, we stored the abs value (and then use -abs(baseline) in the SDK ...)'",
    },
    "zed_open_capture": {
        "url": "https://raw.githubusercontent.com/stereolabs/zed-open-capture/master/examples/include/calibration.hpp",
        "title": "zed-open-capture examples/include/calibration.hpp (Stereolabs, MIT)",
        "sha256": "2fdcb93ac981678b516c7e758b8569f6c53e50e1e94b694ece83f712ae39c239",
        "used_for": "resolution names by image width (2208 -> 2k, 1920 -> fhd, 1280 -> hd, 672 -> vga); keys read "
                    "case-insensitively; R = Rodrigues(rx, cv, rz); T = (baseline, ty_<res>, tz_<res>); stereoRectify "
                    "with CALIB_ZERO_DISPARITY, alpha 0, same size; initUndistortRectifyMap CV_32FC1; a file whose k1 and "
                    "k2 are all zero is treated as a misread (decimal comma)",
    },
}

# ZED Mini capture modes (models/rig/camera.json, Stereolabs focal-length article) -> the file's resolution name.
RESOLUTIONS: dict[str, tuple[str, int, int]] = {
    "HD2K": ("2K", 2208, 1242),
    "HD1080": ("FHD", 1920, 1080),
    "HD720": ("HD", 1280, 720),
    "WVGA": ("VGA", 672, 376),
}
LENS_MODELS = ("radtan5", "radtan8", "fisheye4")
_FLOAT = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$")


@dataclass(frozen=True)
class Intrinsics:
    """One sensor at one resolution: pinhole K and its distortion (OpenCV order)."""

    fx: float
    fy: float
    cx: float
    cy: float
    model: str = "radtan5"  # radtan5: (k1, k2, p1, p2, k3); radtan8: (k1, k2, p1, p2, k3, k4, k5, k6); fisheye4: (k1..k4)
    dist: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)

    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])

    def D(self) -> np.ndarray:
        return np.asarray(self.dist, dtype=np.float64)


@dataclass(frozen=True)
class StereoCalibration:
    """A stereo pair at one resolution, in OpenCV's convention (x_right = R x_left + T, metres)."""

    mode: str
    width: int
    height: int
    left: Intrinsics
    right: Intrinsics
    baseline_m: float  # the file's absolute baseline
    ty_m: float = 0.0
    tz_m: float = 0.0
    rvec: tuple[float, float, float] = (0.0, 0.0, 0.0)  # (RX, CV, RZ), Rodrigues (rad)
    serial: str | None = None
    source: str = ""

    @property
    def size(self) -> tuple[int, int]:
        return (self.width, self.height)

    def R(self) -> np.ndarray:
        R, _ = cv2.Rodrigues(np.asarray(self.rvec, dtype=np.float64).reshape(3, 1))
        return R

    def T(self) -> np.ndarray:
        """OpenCV's T: minus zed-open-capture's (Baseline, TY, TZ) (module docstring), in metres."""
        return -np.array([abs(self.baseline_m), self.ty_m, self.tz_m], dtype=np.float64)


def parse_conf(text: str) -> dict[str, dict[str, float]]:
    """INI text -> {SECTION (upper case): {key (lower case): float}}. Comments start with '#' or ';'.

    A value written with a decimal comma ('0,5') raises ValueError: zed-open-capture guards against that locale misread."""
    out: dict[str, dict[str, float]] = {}
    sec: str | None = None
    for n, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line[0] in "#;":
            continue
        if line.startswith("[") and line.endswith("]"):
            sec = line[1:-1].strip().upper()
            out.setdefault(sec, {})
            continue
        if "=" not in line or sec is None:
            raise ValueError(f"line {n}: not a key=value line inside a section: {raw!r}")
        k, v = (s.strip() for s in line.split("=", 1))
        if not _FLOAT.match(v):
            if sec == "MISC":
                continue  # metadata may be text
            raise ValueError(f"line {n}: [{sec}] {k} = {v!r} is not a number (decimal comma?)")
        out[sec][k.lower()] = float(v)
    return out


def _stereo_value(st: dict[str, float], key: str, res: str) -> float:
    """[STEREO] key per resolution (KEY_RES) or global (KEY); CV is also written RY. The global fallback is this module's
    reading: zed-open-capture reads TY and TZ only per resolution (module docstring, "Which TY and TZ keys")."""
    names = [f"{key}_{res}".lower(), key.lower()]
    if key.upper() == "CV":
        names += [f"ry_{res}".lower(), "ry"]
    for nm in names:
        if nm in st:
            return st[nm]
    return 0.0


def _intrinsics(cam: dict[str, float], disto: dict[str, float] | None, lens_model: str) -> Intrinsics:
    for k in ("fx", "fy", "cx", "cy"):
        if k not in cam:
            raise ValueError(f"camera section misses {k}")
    if disto:
        has_radtan_only = any(k in disto for k in ("p1", "p2", "k5", "k6"))
        model = lens_model
        if model == "auto":
            if has_radtan_only:
                model = "radtan8"
            else:
                raise ValueError("a [*_DISTO] section with k1-k4 only may be fisheye or radial-tangential: pass "
                                 "lens_model='fisheye4' or 'radtan8' (the ZED SDK reports it as lens_distortion_model)")
        if model == "fisheye4":
            dist = tuple(disto.get(f"k{i}", 0.0) for i in range(1, 5))
        elif model == "radtan8":
            dist = tuple(disto.get(k, 0.0) for k in ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6"))
        else:
            raise ValueError(f"lens model {model!r} does not fit a [*_DISTO] section")
    else:
        model = "radtan5"
        dist = tuple(cam.get(k, 0.0) for k in ("k1", "k2", "p1", "p2", "k3"))
    return Intrinsics(cam["fx"], cam["fy"], cam["cx"], cam["cy"], model, dist)


def load_calibration(source: str | Path, mode: str = "HD2K", lens_model: str = "auto", serial: str | None = None) -> StereoCalibration:
    """A ZED .conf (path or text) at one capture mode. lens_model: 'auto', 'radtan8' or 'fisheye4' ([*_DISTO] only)."""
    if mode not in RESOLUTIONS:
        raise ValueError(f"unknown mode {mode!r}; one of {sorted(RESOLUTIONS)}")
    if lens_model not in ("auto", *LENS_MODELS):
        raise ValueError(f"lens_model must be 'auto' or one of {LENS_MODELS}")
    p = Path(source) if not isinstance(source, str) or "\n" not in source else None
    text = p.read_text() if p is not None else str(source)
    if serial is None and p is not None:
        m = re.match(r"SN(\d+)\.conf$", p.name)
        serial = m.group(1) if m else None
    ini = parse_conf(text)
    res, w, h = RESOLUTIONS[mode]
    try:
        lc, rc, st = ini[f"LEFT_CAM_{res}"], ini[f"RIGHT_CAM_{res}"], ini["STEREO"]
    except KeyError as e:
        raise ValueError(f"calibration file has no section {e.args[0]} for {mode}") from None
    left = _intrinsics(lc, ini.get("LEFT_DISTO"), lens_model)
    right = _intrinsics(rc, ini.get("RIGHT_DISTO"), lens_model)
    if left.model == "radtan5" and right.model == "radtan5" and not any(left.dist[:2] + right.dist[:2]):
        # zed-open-capture's "Safety check A": real factory files always carry k1/k2; all zero means a misread file.
        # A synthetic ideal file (ideal_calibration) is allowed: it says so in its [MISC] block.
        if ini.get("MISC", {}).get("synthetic_ideal", 0.0) != 1.0:
            raise ValueError("k1 and k2 are zero on both sensors: misread file (zed-open-capture's check)")
    if "baseline" not in st:
        raise ValueError("[STEREO] has no Baseline")
    return StereoCalibration(
        mode=mode, width=w, height=h, left=left, right=right,
        baseline_m=abs(st["baseline"]) / 1000.0,
        ty_m=_stereo_value(st, "TY", res) / 1000.0,
        tz_m=_stereo_value(st, "TZ", res) / 1000.0,
        rvec=(_stereo_value(st, "RX", res), _stereo_value(st, "CV", res), _stereo_value(st, "RZ", res)),
        serial=serial, source=str(p.name) if p is not None else "text",
    )


def ideal_calibration(mode: str, fx: float, fy: float, cx: float, cy: float, baseline_m: float) -> StereoCalibration:
    """The rendered pair of the simulator: two identical distortion-free pinholes, parallel, baseline along x."""
    _, w, h = RESOLUTIONS[mode]
    cam = Intrinsics(float(fx), float(fy), float(cx), float(cy))
    return StereoCalibration(mode, w, h, cam, cam, float(baseline_m), source="ideal (simulator)")


def to_conf_text(calibs: list[StereoCalibration], synthetic_ideal: bool = False) -> str:
    """Write calibrations (one per mode) as a ZED .conf; the inverse of load_calibration for radtan5 files."""
    lines: list[str] = []
    stereo: list[str] = []
    for c in calibs:
        res = RESOLUTIONS[c.mode][0]
        if c.left.model != "radtan5" or c.right.model != "radtan5":
            raise ValueError("to_conf_text writes per-resolution radtan5 coefficients only")
        for side, cam in (("LEFT", c.left), ("RIGHT", c.right)):
            lines.append(f"[{side}_CAM_{res}]")
            for k, v in (("fx", cam.fx), ("fy", cam.fy), ("cx", cam.cx), ("cy", cam.cy),
                         *zip(("k1", "k2", "p1", "p2", "k3"), cam.dist)):
                lines.append(f"{k}={v!r}")
            lines.append("")
        stereo += [f"TY_{res}={c.ty_m * 1000.0!r}", f"TZ_{res}={c.tz_m * 1000.0!r}", f"CV_{res}={c.rvec[1]!r}",
                   f"RX_{res}={c.rvec[0]!r}", f"RZ_{res}={c.rvec[2]!r}"]
    base = {round(c.baseline_m * 1000.0, 9) for c in calibs}
    if len(base) != 1:
        raise ValueError("one file holds one baseline")
    lines += ["[STEREO]", f"Baseline={base.pop()!r}", *stereo, ""]
    lines += ["[MISC]", "Sensor_ID=0", *(["synthetic_ideal=1"] if synthetic_ideal else []), ""]
    return "\n".join(lines)


@dataclass
class Rectifier:
    """Rectification maps of one calibration (zed-open-capture's recipe; module docstring)."""

    calib: StereoCalibration
    alpha: float
    R1: np.ndarray
    R2: np.ndarray
    P1: np.ndarray
    P2: np.ndarray
    Q: np.ndarray
    maps: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] = field(repr=False)

    @property
    def K(self) -> np.ndarray:
        """Rectified left camera matrix (both rectified images share it)."""
        return self.P1[:3, :3].copy()

    @property
    def baseline_m(self) -> float:
        return float(-self.P2[0, 3] / self.P2[0, 0])

    @property
    def size(self) -> tuple[int, int]:
        return self.calib.size

    def rectify(self, left: np.ndarray, right: np.ndarray, interpolation: int = cv2.INTER_LINEAR) -> tuple[np.ndarray, np.ndarray]:
        lx, ly, rx, ry = self.maps
        return (cv2.remap(left, lx, ly, interpolation, borderMode=cv2.BORDER_CONSTANT),
                cv2.remap(right, rx, ry, interpolation, borderMode=cv2.BORDER_CONSTANT))

    def identity_error_px(self) -> float:
        """Largest distance (px) between a rectified pixel and the raw pixel it samples, over both maps: 0 for the
        simulator's ideal pair, whose rendered images are already rectified."""
        w, h = self.size
        u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        lx, ly, rx, ry = self.maps
        return float(max(np.abs(lx - u).max(), np.abs(ly - v).max(), np.abs(rx - u).max(), np.abs(ry - v).max()))


def make_rectifier(calib: StereoCalibration, alpha: float = 0.0) -> Rectifier:
    """stereoRectify (CALIB_ZERO_DISPARITY, alpha, same size) and the four CV_32FC1 maps. Maps are sized by the image."""
    size = calib.size
    if calib.left.model == "fisheye4" or calib.right.model == "fisheye4":
        if calib.left.model != calib.right.model:
            raise ValueError("mixed lens models")
        R1, R2, P1, P2, Q = cv2.fisheye.stereoRectify(calib.left.K(), calib.left.D(), calib.right.K(), calib.right.D(),
                                                      size, calib.R(), calib.T(), flags=cv2.CALIB_ZERO_DISPARITY,
                                                      newImageSize=size, balance=alpha)
        lx, ly = cv2.fisheye.initUndistortRectifyMap(calib.left.K(), calib.left.D(), R1, P1, size, cv2.CV_32FC1)
        rx, ry = cv2.fisheye.initUndistortRectifyMap(calib.right.K(), calib.right.D(), R2, P2, size, cv2.CV_32FC1)
    else:
        R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(calib.left.K(), calib.left.D(), calib.right.K(), calib.right.D(), size,
                                                    calib.R(), calib.T().reshape(3, 1), flags=cv2.CALIB_ZERO_DISPARITY, alpha=alpha,
                                                    newImageSize=size)
        lx, ly = cv2.initUndistortRectifyMap(calib.left.K(), calib.left.D(), R1, P1, size, cv2.CV_32FC1)
        rx, ry = cv2.initUndistortRectifyMap(calib.right.K(), calib.right.D(), R2, P2, size, cv2.CV_32FC1)
    return Rectifier(calib, float(alpha), R1, R2, P1, P2, Q, (lx, ly, rx, ry))


def rectification_row_error(left_rect: np.ndarray, right_rect: np.ndarray, max_features: int = 4000) -> dict:
    """Vertical offset (px) of ORB matches between a rectified pair: the hardware-phase check of the calibration reading.

    A correct rectification puts every match on the same row; |dy| is reported as median and 95th percentile over
    matches that pass a ratio test and lie within the disparity sign (left x >= right x)."""
    g = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) if im.ndim == 3 else im for im in (left_rect, right_rect)]
    orb = cv2.ORB.create(nfeatures=int(max_features))
    k1, d1 = orb.detectAndCompute(g[0], None)
    k2, d2 = orb.detectAndCompute(g[1], None)
    if d1 is None or d2 is None:
        return {"matches": 0, "median_abs_dy_px": None, "p95_abs_dy_px": None}
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    dy = []
    for pair in bf.knnMatch(d1, d2, k=2):
        if len(pair) < 2 or pair[0].distance >= 0.75 * pair[1].distance:
            continue
        a, b = k1[pair[0].queryIdx].pt, k2[pair[0].trainIdx].pt
        if a[0] - b[0] < 0:
            continue
        dy.append(a[1] - b[1])
    if not dy:
        return {"matches": 0, "median_abs_dy_px": None, "p95_abs_dy_px": None}
    ady = np.abs(np.asarray(dy))
    return {"matches": int(ady.size), "median_abs_dy_px": float(np.median(ady)), "p95_abs_dy_px": float(np.percentile(ady, 95)),
            "median_dy_px": float(np.median(dy))}


def degrees(rvec: tuple[float, float, float]) -> float:
    return math.degrees(float(np.linalg.norm(rvec)))
