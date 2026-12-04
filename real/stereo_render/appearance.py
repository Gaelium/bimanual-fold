"""Randomized appearance of a rendered ZED Mini capture: table and shirt textures, lighting, sensor (decision 034).

Spec 9 E1 asks for "randomized textures and lighting"; spec 11 asks for real shirts "in solid colours that contrast with
the surface". Every range below is a DESIGN RANGE for the simulator pre-check, neither cited nor measured (UNVERIFIED);
the hardware phase's captures of the empty surface, the flat shirt and a folded shirt (spec 11, session 2) replace them.

- Table: one of three procedural families on 1 mm texels, a random base colour and a relative contrast:
  "speckle" (2, 6 and 20 mm blobs, as decision 008's study table), "grain" (wood-like stripes, 3-10 mm period, warped,
  at a uniform random angle: grain along the baseline gives the matcher no horizontal texture, a real worst case),
  "plain" (a near-uniform surface: 1-4% contrast).
- Shirt: a solid colour whose luminance differs from the table's mean by at least SHIRT_MIN_CONTRAST, times a fine
  fabric texture (1-3 mm noise) of relative amplitude `shirt_texture` in [0, SHIRT_TEXTURE_MAX]: 0 is a perfectly solid,
  textureless shirt, the case spec 11's shirts approach.
- Light: a directional key light (elevation 45-85 deg, any azimuth, shadows on) and the camera headlight's ambient fill.
- Sensor: Gaussian blur, additive Gaussian noise and a right/left gain mismatch, applied after the 2x area-averaged
  render (real/stereo_render/renderer.py).
- Camera pose: the nominal pose moved inside decision 008's mounting tolerance (+-1 cm, +-1 deg per axis, uniform),
  which also moves the table's disparity through its fractional values (decision 008's pixel-locking finding). This is
  a pose VARIATION known to the pipeline, not an error: real/depth/e1_sim.py gives the pipeline the rendered pose
  (a perfect extrinsic calibration).
"""

from __future__ import annotations

import colorsys
import math
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from training.seeds import training_seed

APPEARANCE_STREAM = 34  # spawn key of the appearance stream (decision 034's number), separate from any episode stream
TABLE_KINDS = ("speckle", "grain", "plain")
TABLE_CONTRAST = {"speckle": (0.15, 0.6), "grain": (0.1, 0.4), "plain": (0.01, 0.04)}
TABLE_KIND_P = (0.45, 0.35, 0.20)
SHIRT_TEXTURE_MAX = 0.08
SHIRT_MIN_CONTRAST = 0.15  # |luminance(shirt) - luminance(table mean)| on a 0-1 scale
POSE_TOL_M = 0.01  # decision 008's mounting tolerance (design tolerance, not a prior)
POSE_TOL_DEG = 1.0
TEX_TABLE_PX = 1024  # 1.024 m at 1 mm texels (repeated over the work surface)
TEX_TABLE_M = 1.024
TEX_SHIRT_PX = 1024  # over SHIRT_TEX_M of the shirt's rest frame (0.78 mm texels)
SHIRT_TEX_M = 0.8


@dataclass(frozen=True)
class Appearance:
    seed: int
    table_kind: str
    table_rgb: tuple[float, float, float]
    table_contrast: float
    shirt_rgb: tuple[float, float, float]
    shirt_texture: float
    light_elevation_deg: float
    light_azimuth_deg: float
    light_diffuse: float
    ambient: float
    blur_sigma_px: float
    noise_sigma: float  # grey levels (0-255)
    right_gain: float
    pose_dpos_m: tuple[float, float, float]
    pose_drot_deg: tuple[float, float, float]

    def to_dict(self) -> dict:
        return asdict(self)

    def with_shirt_texture(self, a: float) -> "Appearance":
        return Appearance(**{**asdict(self), "shirt_texture": float(a)})


def appearance_rng(seed: int) -> np.random.Generator:
    s = training_seed(seed)
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(s, spawn_key=(APPEARANCE_STREAM,))))


def luminance(rgb) -> float:
    r, g, b = rgb
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def sample_appearance(seed: int) -> Appearance:
    """The appearance of one training-range seed (rejects reserved-range seeds)."""
    rng = appearance_rng(seed)
    kind = TABLE_KINDS[int(rng.choice(len(TABLE_KINDS), p=TABLE_KIND_P))]
    table = colorsys.hsv_to_rgb(rng.random(), rng.uniform(0.0, 0.6), rng.uniform(0.3, 0.9))
    contrast = rng.uniform(*TABLE_CONTRAST[kind])
    yt = luminance(table)
    for _ in range(64):
        shirt = colorsys.hsv_to_rgb(rng.random(), rng.uniform(0.3, 1.0), rng.uniform(0.15, 0.95))
        if abs(luminance(shirt) - yt) >= SHIRT_MIN_CONTRAST:
            break
    else:  # pragma: no cover - 64 draws always find one in practice
        shirt = (0.05, 0.05, 0.05) if yt > 0.5 else (0.95, 0.95, 0.95)
    return Appearance(
        seed=int(seed), table_kind=kind, table_rgb=tuple(float(x) for x in table), table_contrast=float(contrast),
        shirt_rgb=tuple(float(x) for x in shirt), shirt_texture=float(rng.uniform(0.0, SHIRT_TEXTURE_MAX)),
        light_elevation_deg=float(rng.uniform(45.0, 85.0)), light_azimuth_deg=float(rng.uniform(0.0, 360.0)),
        light_diffuse=float(rng.uniform(0.35, 0.7)), ambient=float(rng.uniform(0.2, 0.45)),
        blur_sigma_px=float(rng.uniform(0.0, 0.6)), noise_sigma=float(rng.uniform(0.5, 2.5)),
        right_gain=float(rng.uniform(0.97, 1.03)),
        pose_dpos_m=tuple(float(x) for x in rng.uniform(-POSE_TOL_M, POSE_TOL_M, 3)),
        pose_drot_deg=tuple(float(x) for x in rng.uniform(-POSE_TOL_DEG, POSE_TOL_DEG, 3)),
    )


def _noise(rng: np.random.Generator, n: int, scales_px: tuple[float, ...], weights: tuple[float, ...]) -> np.ndarray:
    """n x n multi-scale value noise in [0, 1] (bilinear-upsampled uniform noise at each scale)."""
    img = np.zeros((n, n), np.float32)
    for s, w in zip(scales_px, weights):
        m = max(2, int(math.ceil(n / s)) + 1)
        small = rng.random((m, m)).astype(np.float32)
        img += w * cv2.resize(small, (int(round(m * s)), int(round(m * s))), interpolation=cv2.INTER_LINEAR)[:n, :n]
    lo, hi = float(img.min()), float(img.max())
    return (img - lo) / max(hi - lo, 1e-6)


def _to_rgb8(base_rgb, pattern: np.ndarray, contrast: float) -> np.ndarray:
    """base colour times (1 + contrast (2 pattern - 1)), as uint8 RGB."""
    f = 1.0 + contrast * (2.0 * pattern - 1.0)
    img = np.clip(np.asarray(base_rgb, np.float32)[None, None, :] * f[..., None] * 255.0, 0, 255)
    return img.astype(np.uint8)


def table_texture(app: Appearance, n: int = TEX_TABLE_PX) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(training_seed(app.seed), spawn_key=(APPEARANCE_STREAM, 1))))
    if app.table_kind == "grain":
        period = rng.uniform(3.0, 10.0)
        yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
        th = rng.uniform(0.0, np.pi)
        across = np.cos(th) * yy + np.sin(th) * xx
        along = -np.sin(th) * yy + np.cos(th) * xx
        warp = _noise(rng, n, (64.0, 16.0), (0.7, 0.3)) * rng.uniform(5.0, 20.0)
        pat = 0.5 + 0.5 * np.sin(2 * np.pi * (across + warp) / period + 0.3 * np.sin(along / rng.uniform(40, 120)))
        pat = 0.7 * pat + 0.3 * _noise(rng, n, (2.0, 6.0), (0.5, 0.5))
    else:
        pat = _noise(rng, n, (2.0, 6.0, 20.0), (0.5, 0.3, 0.2))
    return _to_rgb8(app.table_rgb, pat, app.table_contrast)


def step_texture(app: Appearance, n: int = 256) -> np.ndarray:
    """The 10 mm step block's top: the table's family and colour from its own stream (200 mm over n texels)."""
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(training_seed(app.seed), spawn_key=(APPEARANCE_STREAM, 2))))
    pat = _noise(rng, n, (2.5, 8.0), (0.6, 0.4))
    return _to_rgb8(app.table_rgb, pat, max(app.table_contrast, 0.1))


def shirt_texture(app: Appearance, n: int = TEX_SHIRT_PX) -> np.ndarray:
    """Grey multiplier texture around 1 (white = the material colour), amplitude app.shirt_texture."""
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(training_seed(app.seed), spawn_key=(APPEARANCE_STREAM, 3))))
    pat = _noise(rng, n, (1.3, 2.6, 3.9), (0.5, 0.3, 0.2))
    f = 1.0 - app.shirt_texture * pat  # in [1 - a, 1]: a white texture times the material's rgba gives the shirt colour
    g = np.clip(f * 255.0, 0, 255).astype(np.uint8)
    return np.repeat(g[..., None], 3, axis=2)


def light_direction(app: Appearance) -> np.ndarray:
    """Unit direction the key light travels (pointing down)."""
    el, az = math.radians(app.light_elevation_deg), math.radians(app.light_azimuth_deg)
    return -np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])


def apply_sensor(img_rgb: np.ndarray, app: Appearance, gain: float, rng: np.random.Generator) -> np.ndarray:
    """Blur, gain and additive noise on a float/uint8 RGB image -> uint8."""
    x = img_rgb.astype(np.float32) * np.float32(gain)
    if app.blur_sigma_px > 0.05:
        x = cv2.GaussianBlur(x, (0, 0), app.blur_sigma_px)
    x += rng.normal(0.0, app.noise_sigma, size=x.shape).astype(np.float32)
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)
