"""Parametric flat T-shirt: outline, labelled keypoints, the three-step fold and its target.

Decision 005 (docs/decisions/005-target-shirt-and-tier1-zone.md) records the
choices made here.

Shirt frame
-----------
2-D, in metres, on the table plane. The shirt lies flat, front up.

- Origin: the BODY CENTRE, on the centre line halfway between the high-point-
  shoulder (HPS) line and the hem. The hem fold line passes through it, so the
  target rectangle is [-W/4, W/4] x [0, L/2].
- +y points from the hem toward the collar. +x completes a right-handed frame
  with z up (out of the table), so +x is to the right of a viewer who stands
  at the hem and looks toward the collar.
- "left" and "right" in keypoint and fold names are that VIEWER's sides
  (left = -x, right = +x). With the default Tier-1 orientation (collar away
  from the arms) this is the arms' view. It is the opposite of the wearer's
  left and right, because the front faces up.

Outline construction (all lengths are ShirtParams fields)
---------------------------------------------------------
- Body: a straight tube (side seams vertical), width W, from the hem
  y = -L/2 up to the armpits.
- HPS (neck side) points at (+-NW/2, L/2); shoulder points at
  (+-S/2, L/2 - shoulder_drop); armpits at (+-W/2, L/2 - armhole_depth).
- Sleeve (right side; the left mirrors it): the top fold leaves the shoulder
  point at angle `alpha` below the +x axis, d = (cos a, -sin a), for
  sleeve_length SL; the hem is perpendicular to d with width SO, toward
  n = (-sin a, -cos a); the underarm edge joins the hem's lower corner to
  the armpit. Unless `sleeve_angle` is given, alpha makes the underarm edge
  parallel to the top fold (the sleeve is a band of constant width SO):
  (P_shoulder - P_armpit) . (-n) = SO, solved in closed form.
- Neck: half-ellipses with semi-axes NW/2 and the drop. The FRONT panel
  outline dips by the front drop (collar_depth); the FOOTPRINT (what a top
  camera sees: front over back) dips only by the back drop, because the back
  panel shows through the front neck opening.

Folds (spec section 1: left side and sleeve to the centre line, right side and
sleeve to the centre line, hem up to the collar)
--------------------------------------------------------------------------
1. left_side: fold line x = -W/4. The part with x < -W/4 is mirrored onto
   x' = -W/2 - x, so the left side seam lands on the centre line.
2. right_side: fold line x = +W/4, mirrored likewise.
3. hem_up: fold line y = 0. The part with y < 0 is mirrored onto y' = -y, so
   the hem lands on the HPS line (the top of the collar).
Target rectangle: [-W/4, W/4] x [0, L/2], i.e. half the body width by half
the body length. Measured against the flat sleeve-tip span it is about one
third of the flat width (spec: "about one third of the flat width and half the
flat length"); `target_metrics()` reports both ratios.

Sleeves are longer than the band they fold onto. A side fold's mirror image of
a sleeve point can land past the far edge of the target band; `place_in_target`
folds it back into the band (a second mirror at the band edge), which is
where a folded-back sleeve lies.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

INCH = 0.0254
SIZE_PRIORS_PATH = Path(__file__).with_name("size_priors.json")
SIDES = ("left", "right")  # viewer's left = -x, right = +x
NECK_SAMPLES = 9  # points on each half-ellipse neckline, HPS to HPS inclusive


@dataclass(frozen=True)
class ShirtParams:
    """Flat T-shirt dimensions in metres (garment measured flat).

    body_width: flat width across the chest one inch below the armhole (half chest).
    body_length: high point shoulder (HPS) to the finished hem.
    shoulder_width: shoulder point to shoulder point.
    sleeve_length: shoulder point to the sleeve hem along the sleeve's top fold.
    sleeve_opening: flat width straight across the sleeve hem.
    armhole_depth: VERTICAL distance from the HPS line down to the armpit.
    collar_width: neck width, neckband seam at one HPS to the other.
    collar_depth: front neck drop, HPS line to the neck seam at centre front.
    back_collar_depth: back neck drop, HPS line to the neck seam at centre back.
    shoulder_drop: vertical drop from the HPS line to the shoulder point.
    sleeve_angle: sleeve top fold below horizontal (rad); None = constant-width sleeve.
    """

    body_width: float
    body_length: float
    shoulder_width: float
    sleeve_length: float
    sleeve_opening: float
    armhole_depth: float
    collar_width: float
    collar_depth: float
    back_collar_depth: float
    shoulder_drop: float = 0.0
    sleeve_angle: float | None = None

    def scaled(self, s: float) -> ShirtParams:
        """All lengths multiplied by `s` (angles unchanged): the spec's +-10% size randomization."""
        if not (math.isfinite(s) and s > 0):
            raise ValueError(f"scale must be positive, got {s}")
        d = asdict(self)
        for k, v in d.items():
            if k != "sleeve_angle":
                d[k] = v * s
        return ShirtParams(**d)

    def validate(self) -> None:
        """Raise ValueError if the dimensions cannot form a flat T-shirt outline."""
        for k, v in asdict(self).items():
            if k == "sleeve_angle":
                continue
            if not math.isfinite(v) or (v <= 0 and k != "shoulder_drop") or v < 0:
                raise ValueError(f"{k} must be positive and finite, got {v}")
        W, S = self.body_width, self.shoulder_width
        if not self.collar_width < S:
            raise ValueError("collar_width must be smaller than shoulder_width")
        if not self.back_collar_depth <= self.collar_depth < self.armhole_depth:
            raise ValueError("need back_collar_depth <= collar_depth < armhole_depth")
        if not self.shoulder_drop < self.armhole_depth:
            raise ValueError("shoulder_drop must be smaller than armhole_depth")
        if not self.armhole_depth < self.body_length / 2:
            raise ValueError("armhole_depth must be less than half the body length (armpits above the hem fold)")
        if not 0.5 * W < S < 1.5 * W:
            raise ValueError("shoulder_width must be between 0.5 and 1.5 body widths")
        a = sleeve_angle(self)
        if not 0.0 <= a < math.pi / 2:
            raise ValueError(f"sleeve angle {a} rad outside [0, pi/2)")
        if self.sleeve_angle is None and underarm_length(self) <= 0:
            raise ValueError("sleeve too short or opening too wide: the underarm edge has no length")


def sleeve_angle(p: ShirtParams) -> float:
    """Angle of the sleeve's top fold below horizontal (rad).

    Default (p.sleeve_angle is None): the angle a that makes the underarm edge
    parallel to the top fold. With delta = (S - W)/2 and h = armhole_depth -
    shoulder_drop (the shoulder point minus the armpit is (delta, h) on the
    right side), the sleeve width measured along n = (-sin a, -cos a) is
    h cos a + delta sin a = r cos(a - phi) with r = hypot(h, delta) and
    phi = atan2(delta, h), which must equal the opening SO. The root with the
    sleeve pointing down and out is
        a = atan2(delta, h) + acos(SO / r).
    """
    if p.sleeve_angle is not None:
        return float(p.sleeve_angle)
    delta = (p.shoulder_width - p.body_width) / 2
    h = p.armhole_depth - p.shoulder_drop
    r = math.hypot(h, delta)
    if p.sleeve_opening > r:
        raise ValueError(f"sleeve_opening {p.sleeve_opening} exceeds the armhole span {r}")
    return math.atan2(delta, h) + math.acos(p.sleeve_opening / r)


def underarm_length(p: ShirtParams) -> float:
    """Length of the sleeve's underarm edge (hem lower corner to armpit), metres."""
    k = _right_side_points(p)
    return float(np.linalg.norm(k["sleeve_hem_bottom"] - k["armpit"]))


def _right_side_points(p: ShirtParams) -> dict[str, np.ndarray]:
    a = sleeve_angle(p)
    top = p.body_length / 2
    d = np.array([math.cos(a), -math.sin(a)])
    n = np.array([-math.sin(a), -math.cos(a)])
    shoulder = np.array([p.shoulder_width / 2, top - p.shoulder_drop])
    hem_top = shoulder + p.sleeve_length * d
    hem_bottom = hem_top + p.sleeve_opening * n
    return {
        "hps": np.array([p.collar_width / 2, top]),
        "shoulder": shoulder,
        "sleeve_hem_top": hem_top,
        "sleeve_hem_bottom": hem_bottom,
        "sleeve_tip": (hem_top + hem_bottom) / 2,
        "armpit": np.array([p.body_width / 2, top - p.armhole_depth]),
        "hem": np.array([p.body_width / 2, -p.body_length / 2]),
    }


def _mirror_x(v: np.ndarray) -> np.ndarray:
    return np.array([-v[0], v[1]])


def keypoints(p: ShirtParams) -> dict[str, np.ndarray]:
    """Labelled keypoints in the shirt frame (metres), flat state.

    Per side (left = -x, right = +x): hps, shoulder, sleeve_hem_top,
    sleeve_hem_bottom, sleeve_tip (sleeve hem midpoint), armpit, hem (hem
    corner). Centre line: collar_front (front neck seam at centre front),
    collar_back (back neck seam at centre back), hem_centre.
    """
    p.validate()
    r = _right_side_points(p)
    out: dict[str, np.ndarray] = {}
    for name, v in r.items():
        out[f"{name}_right"] = v
        out[f"{name}_left"] = _mirror_x(v)
    top = p.body_length / 2
    out["collar_front"] = np.array([0.0, top - p.collar_depth])
    out["collar_back"] = np.array([0.0, top - p.back_collar_depth])
    out["hem_centre"] = np.array([0.0, -p.body_length / 2])
    return out


# The fold keypoints the spec names (section 6, garment generator): shoulders,
# sleeve tips, armpits, hem corners, collar.
FOLD_KEYPOINTS = (
    "shoulder_left", "shoulder_right",
    "sleeve_tip_left", "sleeve_tip_right",
    "armpit_left", "armpit_right",
    "hem_left", "hem_right",
    "collar_front", "collar_back",
)


def _neck(p: ShirtParams, drop: float) -> list[np.ndarray]:
    """Neckline from the right HPS to the left HPS (CCW order), half-ellipse."""
    top = p.body_length / 2
    ts = np.linspace(0.0, math.pi, NECK_SAMPLES)
    return [np.array([p.collar_width / 2 * math.cos(t), top - drop * math.sin(t)]) for t in ts]


def outline(p: ShirtParams, panel: str = "footprint") -> np.ndarray:
    """Closed outline polygon (N, 2), counter-clockwise, first vertex not repeated.

    panel="footprint": the silhouette seen from above (neck dips by the back drop).
    panel="front": the front panel (neck dips by the front drop).
    """
    if panel not in ("footprint", "front"):
        raise ValueError("panel must be 'footprint' or 'front'")
    k = keypoints(p)
    drop = p.back_collar_depth if panel == "footprint" else p.collar_depth
    pts = [
        k["hem_left"], k["hem_right"], k["armpit_right"], k["sleeve_hem_bottom_right"],
        k["sleeve_hem_top_right"], k["shoulder_right"],
        *_neck(p, drop),  # hps_right ... hps_left
        k["shoulder_left"], k["sleeve_hem_top_left"], k["sleeve_hem_bottom_left"], k["armpit_left"],
    ]
    return np.array(pts)


def polygon_area(poly: np.ndarray) -> float:
    """Signed area (positive when counter-clockwise), shoelace formula."""
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


# ---------------------------------------------------------------------------
# Folds
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FoldLine:
    """A fold line through `point` with unit `normal` pointing INTO the moving part."""

    point: tuple[float, float]
    normal: tuple[float, float]

    def moving(self, x: np.ndarray) -> np.ndarray:
        """True for points strictly on the moving side."""
        x = np.atleast_2d(x)
        return (x - np.asarray(self.point)) @ np.asarray(self.normal) > 0

    def reflect(self, x: np.ndarray) -> np.ndarray:
        """Mirror image across the line."""
        x = np.asarray(x, dtype=float)
        n = np.asarray(self.normal)
        s = (x - np.asarray(self.point)) @ n
        return x - 2.0 * np.multiply.outer(s, n) if x.ndim > 1 else x - 2.0 * s * n

    def fold(self, x: np.ndarray) -> np.ndarray:
        """Reflect the points on the moving side; keep the rest."""
        x = np.atleast_2d(np.asarray(x, dtype=float))
        out = x.copy()
        m = self.moving(x)
        out[m] = self.reflect(x[m])
        return out


@dataclass(frozen=True)
class Rect:
    xmin: float
    xmax: float
    ymin: float
    ymax: float

    @property
    def width(self) -> float:
        return self.xmax - self.xmin

    @property
    def height(self) -> float:
        return self.ymax - self.ymin

    @property
    def area(self) -> float:
        return self.width * self.height

    def polygon(self) -> np.ndarray:
        return np.array([[self.xmin, self.ymin], [self.xmax, self.ymin], [self.xmax, self.ymax], [self.xmin, self.ymax]])

    def contains(self, x: np.ndarray, tol: float = 1e-9) -> np.ndarray:
        x = np.atleast_2d(x)
        return (
            (x[:, 0] >= self.xmin - tol) & (x[:, 0] <= self.xmax + tol)
            & (x[:, 1] >= self.ymin - tol) & (x[:, 1] <= self.ymax + tol)
        )


def _fold_into_band(v: float, lo: float, hi: float) -> float:
    """Mirror v at the band edges until it lies in [lo, hi] (a folded-back strip)."""
    for _ in range(64):
        if v > hi:
            v = 2 * hi - v
        elif v < lo:
            v = 2 * lo - v
        else:
            return v
    raise RuntimeError("fold into band did not converge")


@dataclass(frozen=True)
class FoldStep:
    """One fold: its line, the pick candidates (state BEFORE the fold) and place points.

    picks[k] is where keypoint k lies before this fold; places[k] is its mirror
    image across the fold line; place_in_target[k] additionally folds it back
    into the target rectangle's band (sleeves that would overhang the far edge).
    """

    name: str
    line: FoldLine
    picks: dict[str, np.ndarray] = field(repr=False)
    places: dict[str, np.ndarray] = field(repr=False)
    place_in_target: dict[str, np.ndarray] = field(repr=False)


def target_rect(p: ShirtParams) -> Rect:
    """The folded target rectangle in the shirt frame: [-W/4, W/4] x [0, L/2]."""
    return Rect(-p.body_width / 4, p.body_width / 4, 0.0, p.body_length / 2)


def fold_lines(p: ShirtParams) -> tuple[FoldLine, FoldLine, FoldLine]:
    q = p.body_width / 4
    return (
        FoldLine((-q, 0.0), (-1.0, 0.0)),  # left side: moving part x < -W/4
        FoldLine((q, 0.0), (1.0, 0.0)),  # right side: moving part x > +W/4
        FoldLine((0.0, 0.0), (0.0, -1.0)),  # hem up: moving part y < 0
    )


def fold_map(p: ShirtParams, x: np.ndarray) -> np.ndarray:
    """Where flat-state points end up after the three folds (sleeve overhang folded back).

    A piecewise isometry: each side fold mirrors the moving part across its line
    and then folds any overhang past the band [-W/4, W/4] back into it; the hem
    fold mirrors y < 0 onto y > 0.
    """
    rect = target_rect(p)
    pts = np.atleast_2d(np.asarray(x, dtype=float)).copy()
    for line in fold_lines(p)[:2]:
        moved = line.moving(pts)
        pts[moved] = line.reflect(pts[moved])
        pts[moved, 0] = [_fold_into_band(v, rect.xmin, rect.xmax) for v in pts[moved, 0]]
    return fold_lines(p)[2].fold(pts)


def fold_plan(p: ShirtParams) -> list[FoldStep]:
    """The three folds with pick candidates and place points (shirt frame, metres)."""
    k = keypoints(p)
    rect = target_rect(p)
    lines = fold_lines(p)
    steps: list[FoldStep] = []
    side_names = ("hem", "armpit", "shoulder", "sleeve_tip", "sleeve_hem_top", "sleeve_hem_bottom")
    state = {n: v.copy() for n, v in k.items()}
    for side, line in zip(SIDES, lines[:2]):
        names = [f"{n}_{side}" for n in side_names]
        picks = {n: state[n].copy() for n in names}
        places = {n: line.reflect(state[n]) for n in names}
        in_target = {
            n: np.array([_fold_into_band(v[0], rect.xmin, rect.xmax), v[1]]) for n, v in places.items()
        }
        steps.append(FoldStep(f"{side}_side", line, picks, places, in_target))
        for n in names:
            state[n] = in_target[n]
    # Hem up: after both side folds the bottom edge is the strip [-W/4, W/4] at y = -L/2.
    y_hem = -p.body_length / 2
    picks = {
        "bottom_left_corner": np.array([rect.xmin, y_hem]),
        "hem_centre": np.array([0.0, y_hem]),
        "bottom_right_corner": np.array([rect.xmax, y_hem]),
    }
    places = {n: lines[2].reflect(v) for n, v in picks.items()}
    steps.append(FoldStep("hem_up", lines[2], picks, places, {n: v.copy() for n, v in places.items()}))
    return steps


def flat_span(p: ShirtParams) -> tuple[float, float]:
    """(width, length) of the flat footprint's axis-aligned bounding box: sleeve tip to sleeve tip, hem to top."""
    o = outline(p)
    return float(o[:, 0].max() - o[:, 0].min()), float(o[:, 1].max() - o[:, 1].min())


def target_metrics(p: ShirtParams) -> dict[str, float]:
    """Target rectangle size and its ratios to the flat shirt (spec section 1 wording)."""
    rect = target_rect(p)
    span_w, span_l = flat_span(p)
    area = polygon_area(outline(p))
    return {
        "target_width_m": rect.width,
        "target_length_m": rect.height,
        "width_over_flat_span": rect.width / span_w,
        "width_over_body_width": rect.width / p.body_width,
        "length_over_body_length": rect.height / p.body_length,
        "area_over_flat_footprint": rect.area / area,
        "flat_span_width_m": span_w,
        "flat_span_length_m": span_l,
        "flat_footprint_area_m2": area,
        "sleeve_angle_deg": math.degrees(sleeve_angle(p)),
        "underarm_length_m": underarm_length(p),
    }


# ---------------------------------------------------------------------------
# Size priors (training/garment/size_priors.json, decision 005)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SizeCandidate:
    name: str
    params: ShirtParams
    source_url: str
    row: str
    provenance: dict[str, str]


def load_size_priors() -> dict:
    return json.loads(SIZE_PRIORS_PATH.read_text())


def shape_ratios(priors: dict | None = None) -> dict[str, float]:
    """Shape proportions from the tech-pack example (UNVERIFIED prior; see size_priors.json).

    Widths scale with the chest width, vertical measures with the body length.
    """
    s = (priors or load_size_priors())["sources"]["tech_pack_example"]["size_S_cm"]
    return {
        "shoulder_over_chest": s["shoulder_width"] / s["chest_width"],
        "sleeve_opening_over_chest": s["sleeve_opening"] / s["chest_width"],
        "collar_width_over_chest": s["neck_width"] / s["chest_width"],
        "armhole_straight_over_length": s["armhole_straight"] / s["body_length"],
        "collar_depth_over_length": s["front_neck_drop"] / s["body_length"],
        "back_collar_depth_over_length": s["back_neck_drop"] / s["body_length"],
    }


def params_from_chart(
    body_length_in: float, chest_in: float, sleeve_from_cb_in: float, ratios: dict[str, float]
) -> ShirtParams:
    """ShirtParams from a size-chart row (inches) plus the shape ratios.

    sleeve_length = sleeve-from-centre-back - shoulder_width/2: the chart's
    sleeve runs centre-back neck -> shoulder point -> sleeve hem, and the
    centre-back-to-shoulder-point leg is taken as half the shoulder width
    (ignoring the back neck drop and shoulder slope, which lengthen it slightly).
    armhole_depth (vertical) = sqrt(armhole_straight^2 - ((S - W)/2)^2) with
    shoulder_drop = 0 (UNVERIFIED: no fetched chart gives the shoulder slope).
    """
    W = chest_in * INCH
    L = body_length_in * INCH
    S = ratios["shoulder_over_chest"] * W
    ah = ratios["armhole_straight_over_length"] * L
    delta = (S - W) / 2
    return ShirtParams(
        body_width=W,
        body_length=L,
        shoulder_width=S,
        sleeve_length=sleeve_from_cb_in * INCH - S / 2,
        sleeve_opening=ratios["sleeve_opening_over_chest"] * W,
        armhole_depth=math.sqrt(ah * ah - delta * delta),
        collar_width=ratios["collar_width_over_chest"] * W,
        collar_depth=ratios["collar_depth_over_length"] * L,
        back_collar_depth=ratios["back_collar_depth_over_length"] * L,
        shoulder_drop=0.0,
    )


SLEEVE_FALLBACK_REFERENCE = "gildan_5000_adult_S"


def size_candidates() -> dict[str, SizeCandidate]:
    """Every size candidate in size_priors.json as ShirtParams, with per-field provenance.

    B3's reach study picks the target among these (spec section 12: "a kids'
    or adult S T-shirt whose flat size fits the reach study"). A chart without
    a sleeve row takes its sleeve-from-centre-back from the
    SLEEVE_FALLBACK_REFERENCE row scaled by chest width (UNVERIFIED).
    """
    pri = load_size_priors()
    ratios = shape_ratios(pri)
    ref = pri["candidates"][SLEEVE_FALLBACK_REFERENCE]
    fallback = ref["sleeve_length_from_center_back"] / ref["chest"]
    out: dict[str, SizeCandidate] = {}
    for name, row in pri["candidates"].items():
        src = pri["sources"][row["source"]]
        prov = {
            "body_width": f"chart: {row['source']} {row['row']} chest",
            "body_length": f"chart: {row['source']} {row['row']} body length at back",
            "shoulder_width": "UNVERIFIED shape prior (tech_pack_example ratio x chart chest)",
            "sleeve_opening": "UNVERIFIED shape prior (tech_pack_example ratio x chart chest)",
            "collar_width": "UNVERIFIED shape prior (tech_pack_example ratio x chart chest)",
            "armhole_depth": "UNVERIFIED shape prior (tech_pack_example armhole ratio x chart length)",
            "collar_depth": "UNVERIFIED shape prior (tech_pack_example ratio x chart length)",
            "back_collar_depth": "UNVERIFIED shape prior (tech_pack_example ratio x chart length)",
            "shoulder_drop": "UNVERIFIED: 0 (no fetched chart gives it)",
        }
        sleeve_cb = row["sleeve_length_from_center_back"]
        if sleeve_cb is None:
            sleeve_cb = fallback * row["chest"]
            prov["sleeve_length"] = (
                f"UNVERIFIED: {SLEEVE_FALLBACK_REFERENCE} sleeve-from-centre-back/chest x chart chest, minus half shoulder"
            )
        else:
            prov["sleeve_length"] = f"chart: {row['source']} {row['row']} sleeve from centre back, minus half shoulder"
        params = params_from_chart(row["body_length_at_back"], row["chest"], sleeve_cb, ratios)
        params.validate()
        out[name] = SizeCandidate(name, params, src["url"], row["row"], prov)
    return out


def size_scale_range() -> tuple[float, float]:
    lo, hi = load_size_priors()["randomization"]["size_scale_range"]
    return float(lo), float(hi)


def sample_size(base: ShirtParams, rng: np.random.Generator) -> tuple[ShirtParams, float]:
    """Uniform size scale in the spec's +-10% range (one rng.uniform draw)."""
    lo, hi = size_scale_range()
    s = float(rng.uniform(lo, hi))
    return base.scaled(s), s


def with_sleeve_angle(p: ShirtParams, angle_rad: float) -> ShirtParams:
    return replace(p, sleeve_angle=angle_rad)
