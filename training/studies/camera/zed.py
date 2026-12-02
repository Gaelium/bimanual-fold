"""ZED Mini priors and the stereo depth-error model (spec 2, 8, 9 E1; decision 008).

Every number below comes from a page fetched on 2026-12-02 (SOURCES, with the
sha256 of the copy that was read; every page was fetched again after the
machine crash of that afternoon and gave the same bytes, except the Intel
page, see its entry) and is a PRIOR: the unit's factory
calibration, looked up by its serial number, replaces the intrinsics in the
hardware phase (spec 9, E1 and E3).

- Optics. Stereolabs' focal-length article gives typical focal lengths in
  pixels of the RECTIFIED images per resolution for the ZED Mini (3.06 mm
  lens): HD2K 1492, HD1080 1478, HD720 736, WVGA 367; and the rectified fields
  of view (H x V) 73 x 46, 66 x 40, 82 x 52, 85 x 54 deg. The study uses the
  focal lengths; the fields of view follow from them by the article's own
  formula to 0.5 deg, except HD2K's vertical one: 2 atan(621 / 1492) =
  45.2 deg, not 46 (the narrower value is the one used). The ZED Mini got new
  lenses in late 2022 ("rev2", 3.06 mm, fisheye calibration model); the 2019
  datasheet lists the original 2.8 mm lens. Which one Connor's unit has is
  UNVERIFIED. The rev2 values are the primary prior (they give the narrower
  field of view, the harder case for coverage); `focal_px_rev1` is the rev1
  lens's focal length divided by the pixel pitch of each mode (2.8 mm / 2 um
  = 1400 px at HD2K), a DERIVED prior the article warns differs from the
  rectified value.
- Pixel pitch per mode (same article): HD2K and HD1080 crop the 2 um sensor,
  HD720 bins 2 x 2 (4 um), WVGA 4 x 4 (8 um).
- Frame rates (datasheet Rev1.4 and the article): HD2K 15; HD1080 15, 30;
  HD720 15, 30, 60; WVGA 15, 30, 60, 100.
- Baseline 63 mm, depth range from 0.1 m, 62.9 g, 124.5 x 30.5 x 26.5 mm,
  fixed focus at 1.45 m (datasheet Rev1.4).
- Mounting (datasheet Rev1.4, page 4, technical drawings): the callout
  "Ø2 02x Mounting holes, Use M2X0.4, Max Length 2.3mm" appears on the top
  view (two holes 56 mm apart along the long axis) and on the back view.
  The spec's link to a separate drawing returned "Page Not Found" on
  2026-12-02.

Depth error (spec 9 E1). For a rectified pair, z = f B / d, so a disparity
error sigma_d (px) gives sigma_z = z^2 sigma_d / (f B) (Intel's RealSense
tuning guide states this "Depth RMS error" formula with "Subpixel" as
sigma_d). PRIORS for sigma_d, all from that guide, which describes Intel's
D4 matcher, not OpenCV's SGBM (for SGBM they are UNVERIFIED): 0.05 px ("for a
well-textured target ... approaching 0.05"), 0.1 px ("A well-calibrated
camera should produce a Subpixel RMS error of less than 0.1") and 0.2 px
("if the RMS error is > ~0.2 pixels ... recalibration may be needed"). The
study also measures OpenCV SGBM on rendered pairs (sgbm_sim.py), a noise-free
lower bound.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

FETCHED = "2026-12-02"
SOURCES = {
    "datasheet": {
        "url": "https://cdn.sanity.io/files/s18ewfw4/staging/42d4565bf4075b166968566a75d8a8f2294e56e0.pdf/ZED%20Mini%20-%20Datasheet.pdf",
        "found_at": "https://www.stereolabs.com/datasheets",
        "title": "ZED Mini Camera Overview & Datasheet, Rev1.4 (revision history: 1.2 'Added: Dimensions on technical drawings', 1.4 'Added: Focus distance')",
        "sha256": "1024298d4dc89b7b69afd593a240ef0780ff15d1bda2cbfcf86582ce325f3c02",
        "used_for": "resolutions and frame rates, 102 x 57 x 118 deg max FOV, 3.06 mm f/2.0, focus distance 1.45 m, 63 mm baseline, "
                    "0.1-15 m depth range, 124.5 x 30.5 x 26.5 mm, 62.9 g, M2 mounting holes (page 4)",
    },
    "datasheet_2019": {
        "url": "https://www.generationrobots.com/media/zed-mini-camera-datasheet.pdf",
        "title": "ZED Mini Datasheet_2019_rev1 (Stereolabs datasheet, reseller copy)",
        "sha256": "8e6b0b40dc2ab9f2e85458ec9024886d3dec6a010edddaccd2a7b18eb78b47ce",
        "used_for": "the original lens: 2.8 mm f/2.0, max FOV 90 x 60 x 100 deg; same baseline, mass and size as Rev1.4",
    },
    "datasheet_spec_link": {
        "url": "https://www.mouser.lt/datasheet/2/1520/StereoLabs_ZED_Mini_Datasheet-3401337.pdf",
        "note": "the spec's link (section 2); it returned an 'Access to this page has been denied' page to an automated fetch "
                "on 2026-12-02, so the Stereolabs copies above were read instead (same baseline, mass and size)",
    },
    "focal_fov": {
        "url": "https://support.stereolabs.com/hc/en-us/articles/360007395634",
        "title": "What is the camera focal length and field of view? (Stereolabs Help Center)",
        "sha256": "ed004c5f73758af17cb1c9107962aea4fe0e7007ea7ea8abbb87c218bab23e94",
        "used_for": "typical rectified focal length in px and FOV per resolution (ZED Mini 3.06 mm), pixel pitch and "
                    "crop/binning per mode, frame rates per mode",
    },
    "lens_rev2": {
        "url": "https://support.stereolabs.com/hc/en-us/articles/9994106575-why-are-the-lenses-of-my-new-zed-mini-different",
        "title": "Why are the lenses of my new ZED Mini different? (Stereolabs Help Center)",
        "sha256": "1cadfdc817f83bfae430098975d6359b63e3917d32d371839f31ea04803eca7e",
        "used_for": "rev2 (late 2022): 3.06 mm lens, fisheye calibration model for external recalibration",
    },
    "depth_range": {
        "url": "https://support.stereolabs.com/hc/en-us/articles/9175329825-for-the-depth-sensing-what-is-the-range-for-the-zed-cameras-in-terms-of-measuring-distances-and-the-accuracy-of-the-detection",
        "title": "For the depth sensing, what is the range for the ZED cameras ... (Stereolabs Help Center)",
        "sha256": "6f51d0feeb279abce4ca7017b2aac79cb05cffac59cf5afe9388b3457f44d9b9",
        "used_for": "ZED SDK depth accuracy '< 1.0% at 2 m' (the SDK's matcher, not SGBM; context only)",
    },
    "drawing_spec_link": {
        "url": "https://support.stereolabs.com/hc/article_attachments/27901442262551",
        "note": "the spec's technical-drawing link; it returned a 'Page Not Found' page on 2026-12-02. The datasheet Rev1.4 "
                "(page 4) has the drawings and the mounting-hole callout",
    },
    "intel_bkm": {
        "url": "https://dev.realsenseai.com/docs/tuning-depth-cameras-for-best-performance",
        "title": "Tuning depth cameras for best performance (RealSense documentation)",
        "sha256": "9aab082678e384bad72c4fc6fe5dd57c97db00c341b7cd1870e859a18a350696",
        "formula_image": "https://dev.realsenseai.com/wp-content/uploads/2026/02/aaafe19-b6-1.png",
        "formula_image_sha256": "37f76fb22dc7c8f692459c3e5fa73418e52b76f96246026bf4f9939d0c67576e",
        "used_for": "Depth RMS error (mm) = Distance(mm)^2 x Subpixel / (focal length(pixels) x Baseline(mm)) (the formula "
                    "image on the page); Subpixel priors 0.05 / 0.1 / 0.2 px (quoted in the module docstring). Intel's D4 "
                    "matcher, not SGBM. The page is served dynamically: the copy read first (sha256 a649b653...) and the "
                    "re-fetch after the 2 Dec crash differ in bytes; the quoted sentences and the formula image are in both",
    },
    "opencv_sgbm": {
        "url": "opencv-python 5.1.0.95 (pinned in pyproject.toml): cv2.StereoSGBM.create, StereoMatcher.compute, getValidDisparityROI docstrings",
        "used_for": "numDisparities 'must be divisible by 16'; the disparity map has '4 fractional bits'; the valid "
                    "disparity region (computed with cv2.getValidDisparityROI)",
    },
}

BASELINE_M = 0.063
MIN_DEPTH_M = 0.10
MAX_DEPTH_M = 15.0
MASS_KG = 0.0629
BODY_M = (0.1245, 0.0305, 0.0265)  # width (along the baseline) x depth (along the optical axis) x height, datasheet "Dimensions"
FOCUS_DISTANCE_M = 1.45
LENS_FOCAL_MM = {"rev2": 3.06, "rev1": 2.8}
MOUNTING = {
    "callout": "Ø2 02x Mounting holes, Use M2X0.4, Max Length 2.3mm",
    "top_view_spacing_m": 0.056,
    "drawing_body_m": [0.1252, 0.03025, 0.0266],
    "back_view_screw_pattern_m": [0.1167, 0.0181],
    "source": "datasheet Rev1.4 page 4 (technical drawings)",
    "status": "the drawing places the callout on the top view (two holes 56 mm apart) and on the back view; which face is "
              "meant for mounting is UNVERIFIED (Phase C reads the drawing with the camera in hand)",
}
# Disparity-error priors (px), Intel's tuning guide (SOURCES["intel_bkm"]); UNVERIFIED for OpenCV SGBM.
SIGMA_D_PRIORS = {"best": 0.05, "nominal": 0.1, "pessimistic": 0.2}


@dataclass(frozen=True)
class Mode:
    name: str
    width: int
    height: int
    fps: tuple[int, ...]
    focal_px: float  # typical rectified focal length, rev2 lens (SOURCES["focal_fov"])
    fov_deg: tuple[float, float]  # typical rectified H x V (same article, rounded to 1 deg)
    pixel_um: float  # sensor pixel pitch after crop/binning (same article)
    readout: str

    @property
    def focal_px_rev1(self) -> float:
        """Derived prior for the original 2.8 mm lens: focal length / pixel pitch (not a rectified value)."""
        return LENS_FOCAL_MM["rev1"] * 1000.0 / self.pixel_um

    def fov_from_focal(self, focal_px: float | None = None) -> tuple[float, float]:
        f = self.focal_px if focal_px is None else focal_px
        return (math.degrees(2 * math.atan(self.width / (2 * f))), math.degrees(2 * math.atan(self.height / (2 * f))))


MODES: dict[str, Mode] = {
    "HD2K": Mode("HD2K", 2208, 1242, (15,), 1492.0, (73.0, 46.0), 2.0, "crop of the 2 um sensor"),
    "HD1080": Mode("HD1080", 1920, 1080, (15, 30), 1478.0, (66.0, 40.0), 2.0, "crop of the 2 um sensor"),
    "HD720": Mode("HD720", 1280, 720, (15, 30, 60), 736.0, (82.0, 52.0), 4.0, "2 x 2 binning (4 um)"),
    "WVGA": Mode("WVGA", 672, 376, (15, 30, 60, 100), 367.0, (85.0, 54.0), 8.0, "4 x 4 binning (8 um)"),
}


def intrinsics(mode: Mode, focal_px: float | None = None) -> np.ndarray:
    """3x3 pinhole K of a rectified image: fx = fy = focal, principal point at the image centre (a prior)."""
    f = mode.focal_px if focal_px is None else float(focal_px)
    return np.array([[f, 0.0, (mode.width - 1) / 2], [0.0, f, (mode.height - 1) / 2], [0.0, 0.0, 1.0]])


def disparity_px(z: np.ndarray | float, focal_px: float, baseline: float = BASELINE_M) -> np.ndarray | float:
    return focal_px * baseline / np.asarray(z, float)


def sigma_depth(z: np.ndarray | float, focal_px: float, sigma_d: float, baseline: float = BASELINE_M) -> np.ndarray | float:
    """RMS depth error (m) at depth z (m) for a disparity error sigma_d (px): z^2 sigma_d / (f B)."""
    z = np.asarray(z, float)
    return z * z * sigma_d / (focal_px * baseline)


def sgbm_disparity_range(z_near: float, z_far: float, focal_px: float, baseline: float = BASELINE_M) -> tuple[int, int]:
    """(minDisparity, numDisparities) that cover depths z_near..z_far; numDisparities a multiple of 16 (OpenCV)."""
    if not 0 < z_near < z_far:
        raise ValueError("need 0 < z_near < z_far")
    d_lo = float(disparity_px(z_far, focal_px, baseline))
    d_hi = float(disparity_px(z_near, focal_px, baseline))
    min_d = int(math.floor(d_lo)) - 1
    num = int(math.ceil((d_hi - min_d + 1) / 16.0)) * 16
    return min_d, num


def valid_disparity_roi(mode: Mode, min_disparity: int, num_disparities: int, block: int) -> tuple[int, int, int, int]:
    """OpenCV's valid region of the left image's disparity map: (x, y, w, h) in pixels."""
    import cv2

    full = (0, 0, mode.width, mode.height)
    return tuple(int(v) for v in cv2.getValidDisparityROI(full, full, int(min_disparity), int(num_disparities), int(block)))
