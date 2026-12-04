"""XPBD material calibration against decision 026's fit targets: a virtual cantilever and a two-point hang.

Decision 026 sets the cloth's priors as observables, not solver numbers: the
bending length c (ASTM D1388 option A: the overhang l at which the chord from
the clamp edge to the tip makes 41.5 deg, c = l / 2, B = w c^3 with
w = areal density x g) and the garment's hang elongation (hung by both
shoulders, body length against the flat length: 2.9% nominal, 0.77-4.03%).
"XPBD compliances are calibrated with the same cantilever and hang tests."
This module runs both tests on robot-sim's XPBD cloth through `xpbd-serve`
(the same server and protocol as the fold episodes) and reads the results.

- **Cantilever.** A near-equilateral strip, clamped by a gripper whose grasp
  volume covers the clamp part (gather off, so every caught vertex is pinned),
  hangs in the air (no table) until it is still. Instead of bisecting the
  overhang, the measured chord angle at a known overhang is inverted through
  the inextensible heavy elastica (`elastica_chord_deg`; at w l^3 / B = 8 the
  chord is 41.49 deg, the D1388 relation), which gives the strip's effective
  B and so its bending length. Strips run at a fine spacing (many cells per
  bending length: does the solver's B map to the continuum B?) and at the
  garment's spacing (what the garment mesh can show).
- **Two-point hang.** The nominal youth XS mesh (decision 027, unperturbed),
  flat in the air, is held at its two shoulder points (keypoints
  shoulder_left / shoulder_right, one shared front-back vertex each) at
  their flat distance, hangs until still, and the body length (mean height of
  the shoulder points minus the mean height of the hem-centre front and back
  vertices) is compared with the flat length. The stretch compliance is then
  interpolated (log-log) to the prior's nominal and range ends.

Calibration runs use a higher velocity damping than the fold (`CAL_DAMPING`)
so they settle in a few seconds; damping does not move a static equilibrium.
Everything is sized from the meshes; the server is started with max_envs =
the number of envs.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import shutil
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from training.cloth import priors
from training.cloth.xpbd_client import XpbdServer, positions, robot_sim_env_dir
from training.cloth.xpbd_episode import XpbdConfig, jaw_model_file

REPO_ROOT = Path(__file__).resolve().parents[2]
G = 9.81
CHORD_DEG = 41.5  # ASTM D1388 option A
CAL_DAMPING = 10.0  # 1/s, calibration only
HANG_HEIGHT = 1.0  # m, shoulder height of the hang (no table)
CANT_HEIGHT = 0.5  # m, clamp height of the cantilever (no table)
IDENTITY = [1.0, 0.0, 0.0, 0.0]
GARMENT_FORMAT = "bimanual-fold/garment-mesh"
READS, READ_SPAN_S = 5, 2.0  # readings at the end of the hold, spread over 2 s
LAMBDA_MIN, LAMBDA_MAX = 0.05, 40.0  # w l^3 / B range of the elastica inversion


# ---------------------------------------------------------------------------------------------------------------------
# priors (decision 026)
# ---------------------------------------------------------------------------------------------------------------------


def _prior(name: str) -> dict:
    return json.loads(priors.MATERIAL_PRIORS_PATH.read_text())["parameters"][name]


def hang_prior() -> tuple[float, tuple[float, float]]:
    """Decision 026's hang elongation: nominal and range (fractions)."""
    p = _prior("hang_elongation")
    return float(p["value"]), (float(p["range"][0]), float(p["range"][1]))


def bending_length(b: float, areal_density: float) -> float:
    """c = (B / w)^(1/3), w = areal density x g (decision 026's cantilever relation)."""
    return (b / (areal_density * G)) ** (1.0 / 3.0)


# ---------------------------------------------------------------------------------------------------------------------
# the heavy elastica (inextensible cantilever under its own weight)
# ---------------------------------------------------------------------------------------------------------------------


def _elastica_tip(lam: float, kappa0: float) -> tuple[float, float, float]:
    """Integrate theta'' = -lam (1 - s) cos(theta) on s in [0, 1], theta(0) = 0, theta'(0) = kappa0.

    Non-dimensional: s is arc length / l, lam = w l^3 / B, theta the downward slope. Returns (theta'(1), x(1), z(1)).
    """

    def f(s, y):
        th, k, x, z = y
        return [k, -lam * (1.0 - s) * math.cos(th), math.cos(th), -math.sin(th)]

    sol = solve_ivp(f, (0.0, 1.0), [0.0, kappa0, 0.0, 0.0], rtol=1e-10, atol=1e-12)
    th, k, x, z = sol.y[:, -1]
    return float(k), float(x), float(z)


def elastica_chord_deg(lam: float) -> float:
    """Chord angle below horizontal from the clamp edge to the tip of a heavy cantilever with w l^3 / B = lam."""
    if lam <= 0:
        return 0.0
    # theta'(0) = M(0)/B > 0; shoot on it so the free end has no moment (theta'(1) = 0). Upper bound: the straight
    # strip's moment, lam / 2.
    k0 = brentq(lambda k: _elastica_tip(lam, k)[0], 0.0, lam / 2.0 * (1.0 + 1e-6) + 1e-9, xtol=1e-13)
    _, x, z = _elastica_tip(lam, k0)
    return math.degrees(math.atan2(-z, x))


def lambda_for_chord(chord_deg: float) -> float:
    """Inverse of `elastica_chord_deg` for lam in [LAMBDA_MIN, LAMBDA_MAX] (chords of about 0.4 to 72 degrees)."""
    lo, hi = elastica_chord_deg(LAMBDA_MIN), elastica_chord_deg(LAMBDA_MAX)
    if not lo < chord_deg < hi:
        raise ValueError(f"chord {chord_deg:.3f} deg is outside the invertible range ({lo:.3f}, {hi:.3f})")
    return brentq(lambda lam: elastica_chord_deg(lam) - chord_deg, LAMBDA_MIN, LAMBDA_MAX, xtol=1e-10, rtol=1e-10)


# ---------------------------------------------------------------------------------------------------------------------
# meshes
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Strip:
    """A near-equilateral strip along +x: x in [-clamp, overhang], y in [0, width]; rows alternate a half-cell offset."""

    spacing: float
    overhang_cells: int
    clamp_cells: int = 3
    width_cells: int = 4

    @property
    def overhang(self) -> float:
        return self.overhang_cells * self.spacing

    def build(self) -> tuple[np.ndarray, np.ndarray]:
        """(vertices (N, 3) at z = 0, triangles (T, 3)). Rows of even index have whole-cell x, odd rows half-cell x
        plus both ends, so the clamp end and the tip are straight."""
        a = self.spacing
        x0, n = -self.clamp_cells * a, self.clamp_cells + self.overhang_cells
        hy = a * math.sqrt(3.0) / 2.0
        rows: list[list[int]] = []
        pts: list[tuple[float, float]] = []
        for j in range(self.width_cells + 1):
            if j % 2 == 0:
                xs = [x0 + i * a for i in range(n + 1)]
            else:
                xs = [x0] + [x0 + (i + 0.5) * a for i in range(n)] + [x0 + n * a]
            rows.append(list(range(len(pts), len(pts) + len(xs))))
            pts += [(x, j * hy) for x in xs]
        p = np.array([(x, y, 0.0) for x, y in pts])
        tris: list[tuple[int, int, int]] = []
        for lo, hi in zip(rows[:-1], rows[1:]):
            i = k = 0
            while i < len(lo) - 1 or k < len(hi) - 1:
                adv_lo = k == len(hi) - 1 or (i < len(lo) - 1 and p[lo[i + 1], 0] <= p[hi[k + 1], 0])
                if adv_lo:
                    tris.append((lo[i], lo[i + 1], hi[k]))
                    i += 1
                else:
                    tris.append((lo[i], hi[k + 1], hi[k]))
                    k += 1
        return p, np.array(tris, dtype=np.int64)

    def clamped(self, p: np.ndarray) -> np.ndarray:
        """Vertices at or behind the clamp edge (x <= 0)."""
        return np.flatnonzero(p[:, 0] <= 1e-9)

    def clamp_edge_x(self, p: np.ndarray) -> float:
        """The clamp edge: the mean over rows of the last clamped x (0 on whole-cell rows, -a/2 on half-cell rows)."""
        ys = np.unique(np.round(p[:, 1], 9))
        return float(np.mean([p[(np.abs(p[:, 1] - y) < 1e-9) & (p[:, 0] <= 1e-9), 0].max() for y in ys]))

    def tip(self, p: np.ndarray) -> np.ndarray:
        return np.flatnonzero(np.abs(p[:, 0] - p[:, 0].max()) < 1e-9)


def garment_mesh_json(rest: np.ndarray, initial: np.ndarray, triangles: np.ndarray, name: str) -> dict:
    """The fields of a garment-mesh v1 file the server reads (robot-sim src/clothXpbd/garmentMesh.ts)."""
    return {"format": GARMENT_FORMAT, "version": 1, "units": "metres", "name": name,
            "vertices": np.asarray(rest, float).tolist(), "initial_positions": np.asarray(initial, float).tolist(),
            "triangles": np.asarray(triangles, int).tolist(),
            "stats": {"n_vertices": int(len(rest)), "n_triangles": int(len(triangles))}}


def write_mesh(doc: dict, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, separators=(",", ":")) + "\n")
    return str(path)


def nominal_shirt():
    """Decision 027's youth XS mesh at x1.0, unperturbed (rest = flat), in the shirt frame."""
    from training.garment import mesh as gm
    from training.garment import randomize as rz

    return gm.build_mesh(rz.target_params())


# ---------------------------------------------------------------------------------------------------------------------
# requests
# ---------------------------------------------------------------------------------------------------------------------


def _material(cfg: XpbdConfig, bending: float | None = None, compliance: float | None = None) -> dict:
    return {"arealDensity": cfg.areal_density, "bendingRigidity": cfg.bending_rigidity if bending is None else bending,
            "stretchCompliance": cfg.stretch_compliance if compliance is None else compliance, "damping": CAL_DAMPING}


def _hold(pos, volume: tuple[list[float], list[float]], duration: float, dt_s: float) -> dict:
    """A gripper that closes at t = 0 where it is and holds for `duration` (gather off: every caught vertex pinned)."""
    pos = [float(v) for v in pos]
    return {"keyframes": [{"t": 0.0, "pos": pos, "quat": IDENTITY, "gripper": "open"},
                          {"t": dt_s, "pos": pos, "quat": IDENTITY, "gripper": "closed"},
                          {"t": duration, "pos": pos, "quat": IDENTITY, "gripper": "closed"}],
            "volume": {"lo": list(volume[0]), "hi": list(volume[1])}, "gather": False}


@dataclass
class Case:
    kind: str  # "cantilever" | "hang"
    label: str
    garment: str
    rest: np.ndarray
    grippers: dict  # reset grippers
    step: dict  # step grippers
    material: dict
    self_contact: dict | bool
    info: dict


def cantilever_case(strip: Strip, b: float, cfg: XpbdConfig, work: Path, jaw: str | None, duration: float, label: str) -> Case:
    p, tri = strip.build()
    start = p + np.array([0.0, 0.0, CANT_HEIGHT])
    key = f"strip-a{strip.spacing * 1e4:.0f}-o{strip.overhang_cells}-c{strip.clamp_cells}-w{strip.width_cells}"
    g = write_mesh(garment_mesh_json(p, start, tri, key), work / "meshes" / f"{key}.json")
    a = strip.spacing
    volume = ([-(strip.clamp_cells + 1) * a, -a, -0.005], [1e-6, (strip.width_cells + 1) * a, 0.005])
    grip = {"clamp": {"pos": [0.0, 0.0, CANT_HEIGHT], "quat": IDENTITY, "gripper": "open", **({"jaw": jaw} if jaw else {})}}
    return Case("cantilever", label, g, p, grip, {"clamp": _hold([0.0, 0.0, CANT_HEIGHT], volume, duration, cfg.dt)},
                _material(cfg, bending=b), False,
                {"bending_rigidity": b, "spacing_m": a, "overhang_cells": strip.overhang_cells, "width_cells": strip.width_cells,
                 "clamp_cells": strip.clamp_cells, "n_vertices": int(len(p)), "strip": asdict(strip),
                 "target_bending_length_m": bending_length(b, cfg.areal_density)})


def hang_case(compliance: float, cfg: XpbdConfig, work: Path, jaw: str | None, duration: float, label: str, mesh=None) -> Case:
    m = mesh if mesh is not None else nominal_shirt()
    rest = m.rest
    start = rest.copy()
    start[:, 2] = HANG_HEIGHT
    key = f"youth-xs-x1.0-flat-{len(rest)}"
    g = write_mesh(garment_mesh_json(rest, start, m.triangles, key), work / "meshes" / f"{key}.json")
    sl, sr = m.keypoints["shoulder_left"]["front"], m.keypoints["shoulder_right"]["front"]
    h = 0.004  # a 8 mm box: one vertex (edges are 1.45-2.84 cm)
    vol = ([-h, -h, -h], [h, h, h])
    grip, step = {}, {}
    for name, v in (("left", sl), ("right", sr)):
        grip[name] = {"pos": start[v].tolist(), "quat": IDENTITY, "gripper": "open", **({"jaw": jaw} if jaw else {})}
        step[name] = _hold(start[v], vol, duration, cfg.dt)
    self_c = ({"thickness": cfg.self_thickness, "margin": cfg.self_margin, "muStatic": cfg.self_mu, "muKinetic": cfg.self_mu}
              if cfg.self_contact else False)
    kp = {k: m.keypoints[k] for k in ("shoulder_left", "shoulder_right", "hem_centre", "hps_left", "hps_right", "collar_front",
                                      "collar_back")}
    return Case("hang", label, g, rest, grip, step, _material(cfg, compliance=compliance), self_c,
                {"stretch_compliance": compliance, "keypoints": kp, "n_vertices": int(len(rest)),
                 "flat_length_m": float(rest[sl, 1] - rest[m.keypoints["hem_centre"]["front"], 1]),
                 "shoulder_distance_m": float(np.linalg.norm(rest[sl] - rest[sr]))})


# ---------------------------------------------------------------------------------------------------------------------
# readings
# ---------------------------------------------------------------------------------------------------------------------


def read_cantilever(case: Case, x: np.ndarray, strip: Strip) -> dict:
    p = case.rest
    xc = strip.clamp_edge_x(p)
    tip = strip.tip(p)
    l_rest = float(p[tip, 0].mean() - xc)
    t = x[tip].mean(axis=0)
    chord = math.degrees(math.atan2(CANT_HEIGHT - t[2], t[0] - xc))
    out = {"overhang_m": l_rest, "chord_deg": chord, "tip": t.tolist(), "cells_per_bending_length":
           case.info["target_bending_length_m"] / strip.spacing}
    try:
        lam = lambda_for_chord(chord)
        w = case.material["arealDensity"] * G
        b_eff = w * l_rest**3 / lam
        out.update({"lambda": lam, "bending_rigidity_effective": b_eff, "bending_length_m": bending_length(b_eff, case.material["arealDensity"]),
                    "b_ratio": b_eff / case.info["bending_rigidity"]})
    except ValueError as e:
        out["error"] = str(e)
    return out


def read_hang(case: Case, x: np.ndarray) -> dict:
    kp = case.info["keypoints"]
    sh = x[[kp["shoulder_left"]["front"], kp["shoulder_right"]["front"]]]
    hem = x[[kp["hem_centre"]["front"], kp["hem_centre"]["back"]]]
    hung = float(sh[:, 2].mean() - hem[:, 2].mean())
    flat = case.info["flat_length_m"]
    z0 = float(sh[:, 2].mean())
    prof = {k: {s: (None if v is None else round(z0 - float(x[v, 2]), 5)) for s, v in kp[k].items()}
            for k in ("hps_left", "hps_right", "collar_front", "collar_back", "hem_centre")}
    return {"hung_length_m": hung, "flat_length_m": flat, "elongation": hung / flat - 1.0,
            "drop_below_shoulders_m": prof, "lowest_drop_m": float(z0 - x[:, 2].min()),
            "width_at_hem_m": float(np.ptp(x[:, 0][np.abs(x[:, 2] - hem[:, 2].mean()) < 0.01])) if len(x) else None}


# ---------------------------------------------------------------------------------------------------------------------
# running
# ---------------------------------------------------------------------------------------------------------------------


def run_cases(cases: list[Case], cfg: XpbdConfig, duration: float, work: Path, robot_sim_dir: Path | None = None,
              reads: int = READS, read_span: float = READ_SPAN_S) -> list[dict]:
    """Run the cases in one batch (one server, one open): hold for `duration`, then `reads` more reads, `read_span`
    seconds apart in all (the grippers keep holding). Returns per case the positions at each read and the stats."""
    out = [{"xs": [], "stats": [], "exploded": False, "maxSpeed": [], "grasps": None} for _ in cases]
    with XpbdServer.start(robot_sim_dir=robot_sim_dir or robot_sim_env_dir(), max_envs=len(cases),
                          stderr_path=work / "server.err") as srv:
        srv.open(envs=len(cases), **cfg.open_fields())
        resets = []
        for i, c in enumerate(cases):
            resets.append({"env": i, "garment": c.garment, "seed": 1, "settle": 0.0, "material": c.material, "table": None,
                           "self": c.self_contact, "colliderOffset": cfg.offset, "explodeStretch": cfg.explode_stretch,
                           "grippers": c.grippers})
        srv.reset(resets)
        replies = [srv.step([{"env": i, "duration": duration, "grippers": c.step} for i, c in enumerate(cases)])]
        for _ in range(reads):
            replies.append(srv.step([{"env": i, "duration": read_span / reads} for i in range(len(cases))]))
        for k, r in enumerate(replies):
            for o, e in zip(out, r["envs"]):
                if k == 0:
                    o["grasps"] = e.get("grasps")
                if k > 0 or reads == 0:
                    o["xs"].append(positions(e))
                    o["maxSpeed"].append(e.get("maxSpeed"))
                o["stats"].append(e.get("stats"))
                o["exploded"] = o["exploded"] or bool(e.get("exploded"))
    for o in out:
        o["x"] = o["xs"][-1]
        o["max_speed_last"] = o["maxSpeed"][-1]
        o["peak_stretch"] = max(float(st["maxEdgeStretch"]) for st in o["stats"] if st)
    return out


def _over_reads(fn, case: Case, r: dict, *extra) -> dict:
    """`fn` at the last read, with the mean and spread of its scalar readings over all reads."""
    rs = [fn(case, x, *extra) for x in r["xs"]]
    last = dict(rs[-1])
    for k, v in rs[-1].items():
        if isinstance(v, float):
            vals = [q[k] for q in rs if isinstance(q.get(k), float)]
            last[k + "_mean"] = float(np.mean(vals))
            last[k + "_spread"] = float(np.ptp(vals))
    return last


def interpolate_compliance(points: list[tuple[float, float]], target: float) -> float | None:
    """Log-log interpolation of compliance against elongation (only points with compliance > 0, elongation > 0)."""
    pts = sorted((a, e) for a, e in points if a > 0 and e > 0)
    for (a0, e0), (a1, e1) in zip(pts[:-1], pts[1:]):
        if min(e0, e1) <= target <= max(e0, e1) and e0 != e1:
            f = (math.log(target) - math.log(e0)) / (math.log(e1) - math.log(e0))
            return float(math.exp(math.log(a0) + f * (math.log(a1) - math.log(a0))))
    return None


GARMENT_SPACING_M = 0.0197  # decision 027's mean rest edge at x1.0 (run 20261202-084952-B-garment-mesh)
FINE_CELLS_PER_C = 8  # fine strips: 8 cells per bending length, overhang 2c = 16 cells
ALPHA_GRID = (0.0, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2, 1e-1)  # stretch compliance, m/N


def cantilever_cases(cfg: XpbdConfig, work: Path, jaw: str | None, duration: float) -> list[tuple[Case, Strip]]:
    """B at the prior's low end, nominal and high end, each on a fine strip and on a strip at the garment's spacing."""
    lo, hi = priors.prior_range("bending_rigidity")
    out = []
    for tag, b in (("low", lo), ("nominal", priors.nominal("bending_rigidity")), ("high", hi)):
        c = bending_length(b, cfg.areal_density)
        fine = Strip(spacing=c / FINE_CELLS_PER_C, overhang_cells=2 * FINE_CELLS_PER_C, clamp_cells=3, width_cells=6)
        coarse = Strip(spacing=GARMENT_SPACING_M, overhang_cells=max(1, round(2 * c / GARMENT_SPACING_M)), clamp_cells=2,
                       width_cells=4)
        for res, st in (("fine", fine), ("garment", coarse)):
            out.append((cantilever_case(st, b, cfg, work, jaw, duration, f"cantilever-{tag}-{res}"), st))
    return out


def calibrate(cfg: XpbdConfig, work: Path, duration: float = 6.0, alphas=ALPHA_GRID) -> dict:
    """One solver setting: the cantilevers and the hang over `alphas`, then the hang at the interpolated compliances."""
    work.mkdir(parents=True, exist_ok=True)
    from training.cloth.xpbd_client import XpbdServer as _S  # the jaw model comes from the server's hello

    with _S.start(robot_sim_dir=robot_sim_env_dir(), max_envs=1, stderr_path=work / "server.err") as srv:
        default_jaw = srv.info["defaults"]["jaw"]
    jaw = jaw_model_file("none", default_jaw, work)
    shirt = nominal_shirt()
    cants = cantilever_cases(cfg, work, jaw, duration)
    hangs = [hang_case(a, cfg, work, jaw, duration, f"hang-a{a:g}", mesh=shirt) for a in alphas]
    res = run_cases([c for c, _ in cants] + hangs, cfg, duration, work)
    rc, rh = res[: len(cants)], res[len(cants):]
    cant_out = []
    for (c, st), r in zip(cants, rc):
        cant_out.append({"label": c.label, **c.info, **_over_reads(read_cantilever, c, r, st), "exploded": r["exploded"],
                         "max_speed": r["max_speed_last"], "peak_stretch": r["peak_stretch"],
                         "held": [g.get("held") for g in (r["grasps"] or [])]})
    hang_out = []
    for c, r in zip(hangs, rh):
        hang_out.append({"label": c.label, "stretch_compliance": c.info["stretch_compliance"], **_over_reads(read_hang, c, r),
                         "exploded": r["exploded"], "max_speed": r["max_speed_last"], "peak_stretch": r["peak_stretch"],
                         "held": [g.get("held") for g in (r["grasps"] or [])]})
    nominal, (lo, hi) = hang_prior()
    pts = [(h["stretch_compliance"], h["elongation_mean"]) for h in hang_out]
    fitted = {k: interpolate_compliance(pts, e) for k, e in (("low", lo), ("nominal", nominal), ("high", hi))}
    check = []
    todo = [(k, a, cfg) for k, a in fitted.items() if a is not None]
    if not cfg.self_contact:  # the same hang with the server's default self-contact: does sustained contact settle?
        a_sc = fitted["nominal"] if fitted["nominal"] is not None else 0.0
        todo += [("self-contact", a_sc, replace(cfg, self_contact=True))]
    if todo:
        hc = [hang_case(a, c_cfg, work, jaw, duration, f"hang-fit-{k}", mesh=shirt) for k, a, c_cfg in todo]
        for (k, a, c_cfg), c, r in zip(todo, hc, run_cases(hc, cfg, duration, work)):
            check.append({"target": k, "stretch_compliance": a, "self_contact": c_cfg.self_contact,
                          **_over_reads(read_hang, c, r), "exploded": r["exploded"],
                          "max_speed": r["max_speed_last"], "peak_stretch": r["peak_stretch"]})
    return {"solver": cfg.open_fields(), "cal_damping": CAL_DAMPING, "duration_s": duration, "cantilever": cant_out,
            "hang": hang_out, "hang_targets": {"low": lo, "nominal": nominal, "high": hi}, "fitted_compliance": fitted,
            "fitted_check": check}


def main(argv: list[str] | None = None) -> int:
    from training.cloth.sweep import _raw_root, power_state
    from tools.robot_sim import run_record_fields
    from training.cloth.scene import config_hash

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--substeps", default="10,20,40", help="comma-separated substep counts (one server each)")
    ap.add_argument("--detect-every", default=None, help="comma-separated, one per substep count (default substeps/2)")
    ap.add_argument("--duration", type=float, default=6.0)
    ap.add_argument("--no-self", action="store_true", help="hang without self-contact")
    ap.add_argument("--self-thickness", type=float, default=None)
    ap.add_argument("--self-margin", type=float, default=None)
    ap.add_argument("--no-record", action="store_true")
    args = ap.parse_args(argv)
    subs = [int(s) for s in args.substeps.split(",")]
    dets = [int(s) for s in args.detect_every.split(",")] if args.detect_every else [max(1, s // 2) for s in subs]
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + "-B-xpbd-calibration"
    out = REPO_ROOT / "runs" / run_id
    rec = run_record_fields(REPO_ROOT)
    power = {"start": power_state()}
    t0 = dt.datetime.now()
    results = {}
    for s, d in zip(subs, dets):
        cfg = replace(XpbdConfig(), substeps=s, detect_every=d, self_contact=not args.no_self,
                      **({"self_thickness": args.self_thickness} if args.self_thickness else {}),
                      **({"self_margin": args.self_margin} if args.self_margin else {}))
        results[f"s{s}d{d}"] = calibrate(cfg, out / f"s{s}d{d}", args.duration)
        r = results[f"s{s}d{d}"]
        print(f"== s{s}d{d}: fitted compliance {r['fitted_compliance']}")
        for c in r["cantilever"]:
            print(f"   {c['label']:26s} cells/c {c['cells_per_bending_length']:.2f} chord {c['chord_deg']:.2f} "
                  f"(spread {c['chord_deg_spread']:.2f}) c {c.get('bending_length_m', float('nan')) * 100:.3f} cm (target {c['target_bending_length_m'] * 100:.3f}) "
                  f"B ratio {c.get('b_ratio', float('nan')):.3f} speed {c['max_speed']:.2e}")
        for h in r["hang"] + r["fitted_check"]:
            print(f"   hang a={h['stretch_compliance']:.4g} elongation {h['elongation_mean'] * 100:.3f}% "
                  f"(spread {h['elongation_spread'] * 100:.3f}) peak stretch {h['peak_stretch']:.3f} speed {h['max_speed']:.2e}")
    wall = (dt.datetime.now() - t0).total_seconds()
    power["end"] = power_state()
    cfg_rec = {"substeps": subs, "detect_every": dets, "hang_self_contact": not args.no_self,
               "self_thickness": args.self_thickness, "self_margin": args.self_margin, "duration_s": args.duration, "cal_damping": CAL_DAMPING,
               "alpha_grid": list(ALPHA_GRID), "fine_cells_per_bending_length": FINE_CELLS_PER_C,
               "garment_spacing_m": GARMENT_SPACING_M, "hang_height_m": HANG_HEIGHT, "cantilever_height_m": CANT_HEIGHT,
               "jaw": "stock jaw without colliders (grasp attachment only)", "material_priors": priors.SOURCE,
               "base": XpbdConfig().to_dict()}
    summary = {k: {"fitted_compliance": v["fitted_compliance"],
                   "cantilever_b_ratio": {c["label"]: c.get("b_ratio") for c in v["cantilever"]},
                   "cantilever_bending_length_cm": {c["label"]: (None if c.get("bending_length_m") is None
                                                                 else c["bending_length_m"] * 100) for c in v["cantilever"]},
                   "hang_elongation_at_alpha": {f"{h['stretch_compliance']:g}": h["elongation_mean"] for h in v["hang"]},
                   "hang_peak_stretch_at_alpha": {f"{h['stretch_compliance']:g}": h["peak_stretch"] for h in v["hang"]},
                   "fitted_check": {c["target"]: c["elongation_mean"] for c in v["fitted_check"]},
                   "self_contact_hang": [{k: c[k] for k in ("stretch_compliance", "elongation_mean", "elongation_spread",
                                                            "max_speed", "peak_stretch")}
                                         for c in v["fitted_check"] if c["self_contact"]]}
               for k, v in results.items()}
    out.mkdir(parents=True, exist_ok=True)
    (out / "calibration.json").write_text(json.dumps({"run_id": run_id, "config": cfg_rec, "results": results, "power": power,
                                                      "wall_s": wall}, indent=1, default=float) + "\n")
    print(json.dumps(summary, indent=1, default=float))
    if args.no_record:
        return 0
    line = {"run_id": run_id, "date": now.isoformat(timespec="seconds"), "kind": "study", "phase": "B", "gate": None, **rec,
            "config_hash": config_hash(cfg_rec), "config": cfg_rec, "seeds": None, "wall_time_s": round(wall, 1), "power": power,
            "metrics": summary,
            "logs": [f"runs/{run_id}/calibration.json", f"../bimanual-fold-raw/runs/{run_id}/"], "media": [],
            "notes": "XPBD material calibration (decision 029): virtual cantilever (fine and garment spacing, B low/nominal/high) "
                     "and two-point hang of the nominal youth XS over a stretch-compliance grid, per substep setting; "
                     "decision 026's fit targets. robot-sim xpbd-serve v1, no table, colliderless jaws. Not a Gate B run."}
    with (REPO_ROOT / "experiments" / "registry.jsonl").open("a") as f:
        f.write(json.dumps(line, separators=(",", ":"), default=float) + "\n")
    raw = _raw_root()
    if raw is not None:
        shutil.copytree(out, raw / "runs" / run_id)
    print(f"wrote runs/{run_id}/, registry line {run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
