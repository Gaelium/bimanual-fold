"""How MuJoCo 3.7.0's flex shell bending maps to a fabric's bending rigidity.

MuJoCo's 2D flex bending (``<elasticity elastic2d="bend">``) uses the
cotangent operator of Wardetzky et al. with a per-hinge coefficient
``3 * mu * thickness**3 / (24 * A)``, where ``mu = young / (2 * (1 + poisson))``
and ``A`` is the area of the two triangles sharing the hinge
(src/user/user_mesh.cc, ``ComputeBending``, tag 3.7.0). The bending rigidity
per unit width ``B`` (N m) that this produces is therefore
``B = k * mu * thickness**3`` for some dimensionless ``k`` that depends on the
mesh and the deformation, not on the material. Inside a sheet the operator's
own ``k`` does not depend on resolution: 1/8 on an equilateral mesh, and on
flexcomp's grid 1/8 along an axis, 3/8 across its diagonals
(``mujoco_flex_operator.py``). This study measures the cantilever-equivalent
``k`` with the test a fabric lab uses (ASTM D1388 option A): a strip overhangs a
platform edge, and the overhang ``l`` at which the line from the edge to the
tip makes 41.5 degrees with the platform gives the bending length
``c = l / 2`` and ``B = w * c**3`` (w = areal weight, N/m^2). For an
inextensible heavy elastica that convention is exact to 0.02%:
``elastica_chord_angle_deg(8.0)`` is 41.49 degrees.

Here the overhang is fixed at ``n_free`` grid cells and ``young`` is bisected
until the chord angle is 41.5 degrees. Everything else in the test scales, so
``k`` depends only on ``n_free`` (the bending length in cells is
``n_free / 2``), the Poisson ratio (to check that only ``mu`` matters) and the
mesh orientation.

Setup choices, all recorded in CONFIG:
- the strip is a flexcomp grid ``n_wide`` cells wide; flexcomp spreads
  ``mass`` equally over all points, so each vertex gets
  ``areal_density * cell**2 * n_wide / (n_wide + 1)``: a column of
  ``n_wide + 1`` vertices then weighs exactly ``areal_density`` times one cell
  of the strip's width. The remaining lumping error is a tip column one
  half-cell too heavy, which shrinks as ``n_free`` grows and is part of the
  measured ``k``. The ``half_tip`` rows repeat the test with the tip column's
  vertex masses halved after compiling (trapezoidal lumping), to separate that
  error from the rest of the test's resolution dependence (a few cells per
  bending length, and a strip that relaxes by twisting toward flexcomp's soft
  bending direction; free-strip limit 1/10); inextensible edges
  (``<edge equality="true"/>``, as in MuJoCo's poncho_edgeequality.xml),
  bending only, no contacts;
- MuJoCo 3.7.0 refuses pinned vertices on a bending flex ("pins are not
  supported for bending"), so the first ``n_clamp`` columns are held by
  ``connect`` equalities to the world instead; the platform edge is the last
  clamped column;
- the strip settles under joint damping (all flexcomp slider joints) until the
  largest joint speed is below ``settle_tol``; damping changes the path, not
  the static shape.

``--fine`` runs one row past CONFIG's range instead (``FINE_CONFIG``): 40
free cells (20 cells per bending length), tip column at half mass, at a
2.5e-5 s timestep because CONFIG's 1e-4 s diverges there. It bisects ``k``
as above and also records the chord angle and tip twist at three fixed
``k``: 3/32 (flexcomp's softest interior direction), 1/10 (its free-strip
value) and 1/8 (its interior factor along an axis).

Usage:
    python -m training.studies.cloth_priors.mujoco_bending [--fine] [--no-record] [--supersedes RUN_ID]
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import time
from pathlib import Path

import mujoco
import numpy as np

from tools import robot_sim

REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_PATH = REPO_ROOT / "models" / "cloth" / "mujoco-bending-check.json"
FINE_OUT_PATH = REPO_ROOT / "models" / "cloth" / "mujoco-bending-fine.json"

ASTM_ANGLE_DEG = 41.5  # ASTM D1388 option A: c = l / 2 at this chord angle

CONFIG: dict = {
    "mujoco": "3.7.0",
    "test": "ASTM D1388 option A in simulation: bisect young until the edge-to-tip chord angle is 41.5 deg",
    "areal_density_kg_m2": 0.18,
    "gravity_m_s2": 9.81,
    "thickness_m": 0.001,
    "cell_m": 0.01,
    "n_wide": 4,
    "n_clamp": 2,
    "n_free": [2, 3, 5, 10, 20],
    "poisson": [0.0, 0.3],
    "orientations": ["x", "y"],
    "orientation_check_n_free": 10,
    "width_check_n_wide": [2, 8],
    "width_check_n_free": 10,
    "half_tip_check_n_free": [2, 3, 5, 10, 20],
    "edge_equality": "true",
    "clamp_solref_s": 0.0004,
    "timestep_s": 1e-4,
    "integrator": "implicitfast",
    "joint_damping_time_s": 0.05,
    "settle_tol_m_s": 1e-6,
    "settle_max_s": 20.0,
    "angle_tol_deg": 0.05,
    "max_bisect": 40,
}

# One strip past CONFIG's range (module docstring, --fine). Every other value is CONFIG's.
FINE_CONFIG: dict = {
    **{
        key: CONFIG[key]
        for key in (
            "mujoco", "test", "areal_density_kg_m2", "gravity_m_s2", "thickness_m", "cell_m", "n_wide", "n_clamp",
            "edge_equality", "clamp_solref_s", "integrator", "joint_damping_time_s", "settle_tol_m_s", "settle_max_s",
            "angle_tol_deg", "max_bisect",
        )
    },
    "n_free": 40,
    "poisson": 0.0,
    "orientation": "x",
    "tip_lumping": "half",
    "timestep_s": 2.5e-5,
    "k_probes": [3.0 / 32.0, 1.0 / 10.0, 1.0 / 8.0],
}


def elastica_chord_angle_deg(lam: float) -> float:
    """Chord angle (deg) of an inextensible heavy cantilever with ``lam = w l^3 / B``.

    Non-dimensional moment balance ``phi'' = -lam (1 - s) cos(phi)``, ``phi(0) = 0``,
    ``phi'(1) = 0``; the chord runs from the clamp to the tip.
    """
    from scipy.integrate import cumulative_trapezoid, solve_bvp

    s = np.linspace(0.0, 1.0, 401)
    sol = solve_bvp(
        lambda x, y: np.vstack([y[1], -lam * (1.0 - x) * np.cos(y[0])]),
        lambda ya, yb: np.array([ya[0], yb[1]]),
        s,
        np.zeros((2, s.size)),
        tol=1e-10,
        max_nodes=100000,
    )
    if sol.status != 0:
        raise RuntimeError(f"elastica solve failed for lam={lam}: {sol.message}")
    phi = sol.sol(s)[0]
    x = cumulative_trapezoid(np.cos(phi), s, initial=0.0)
    z = cumulative_trapezoid(np.sin(phi), s, initial=0.0)
    return math.degrees(math.atan2(z[-1], x[-1]))


def strip_xml(
    n_free: int,
    young: float,
    poisson: float,
    cfg: dict = CONFIG,
    orientation: str = "x",
) -> str:
    """MJCF of a clamped strip: ``n_clamp`` held columns then ``n_free`` free cells."""
    h = cfg["cell_m"]
    nx = cfg["n_clamp"] + n_free
    ny = cfg["n_wide"] + 1
    m_vertex = cfg["areal_density_kg_m2"] * h * h * cfg["n_wide"] / (cfg["n_wide"] + 1)
    mass = m_vertex * nx * ny
    damping = m_vertex / cfg["joint_damping_time_s"]
    count = f"{nx} {ny} 1" if orientation == "x" else f"{ny} {nx} 1"
    body = f"""<mujoco model="cantilever">
<option timestep="{cfg['timestep_s']}" integrator="{cfg['integrator']}" solver="CG" tolerance="1e-10"
        iterations="200" gravity="0 0 {-cfg['gravity_m_s2']}"/>
<default><joint damping="{damping:.6e}"/></default>
<worldbody>
<flexcomp name="s" type="grid" count="{count}" spacing="{h} {h} {h}" dim="2" radius="0.0005" mass="{mass:.9e}">
<edge equality="{cfg['edge_equality']}"/>
<elasticity young="{young:.9e}" poisson="{poisson}" thickness="{cfg['thickness_m']}" elastic2d="bend"/>
<contact selfcollide="none" internal="false" contype="0" conaffinity="0"/>
</flexcomp>
</worldbody>
EQUALITY
</mujoco>"""
    probe = mujoco.MjModel.from_xml_string(body.replace("EQUALITY", ""))
    data = mujoco.MjData(probe)
    mujoco.mj_forward(probe, data)
    pos = data.flexvert_xpos.reshape(-1, 3)
    axis = 0 if orientation == "x" else 1
    lo = pos[:, axis].min()
    held = []
    for i in range(probe.nflexvert):
        if pos[i, axis] < lo + (cfg["n_clamp"] - 0.5) * h:
            name = mujoco.mj_id2name(probe, mujoco.mjtObj.mjOBJ_BODY, int(probe.flex_vertbodyid[i]))
            held.append(f'<connect body1="{name}" body2="world" anchor="0 0 0" solref="{cfg['clamp_solref_s']} 1"/>')
    return body.replace("EQUALITY", "<equality>" + "".join(held) + "</equality>")


def halve_tip_mass(model: mujoco.MjModel, rest: np.ndarray, orientation: str) -> int:
    """Halve the mass of the tip column's vertex bodies (trapezoidal lumping). Returns how many were changed."""
    axis = 0 if orientation == "x" else 1
    tip = np.isclose(rest[:, axis], rest[:, axis].max())
    for i in np.flatnonzero(tip):
        model.body_mass[int(model.flex_vertbodyid[i])] *= 0.5
    return int(tip.sum())


def settle(
    xml: str, cfg: dict = CONFIG, tip_lumping: str = "equal", orientation: str = "x"
) -> tuple[np.ndarray, np.ndarray, float, float, bool]:
    """Run to rest. Returns (rest vertex positions, final positions, max |qvel|, sim time, stable).

    ``tip_lumping``: "equal" keeps flexcomp's equal vertex masses; "half" halves the tip column's.
    """
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    rest = data.flexvert_xpos.reshape(-1, 3).copy()
    if tip_lumping == "half":
        halve_tip_mass(model, rest, orientation)
        mujoco.mj_setConst(model, data)
        mujoco.mj_forward(model, data)
    elif tip_lumping != "equal":
        raise ValueError(f"tip_lumping must be 'equal' or 'half', not {tip_lumping!r}")
    n_max = int(round(cfg["settle_max_s"] / model.opt.timestep))
    check = max(1, int(round(0.05 / model.opt.timestep)))
    vmax = math.inf
    for i in range(1, n_max + 1):
        mujoco.mj_step(model, data)
        if data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0:
            return rest, data.flexvert_xpos.reshape(-1, 3).copy(), math.inf, i * model.opt.timestep, False
        if i % check == 0:
            vmax = float(np.abs(data.qvel).max())
            if vmax < cfg["settle_tol_m_s"]:
                break
    return rest, data.flexvert_xpos.reshape(-1, 3).copy(), vmax, data.time, True


def chord_angle_deg(rest: np.ndarray, pos: np.ndarray, orientation: str, cfg: dict = CONFIG) -> float:
    """Angle below the platform of the line from the platform edge to the strip tip (centre of each column)."""
    axis = 0 if orientation == "x" else 1
    h = cfg["cell_m"]
    lo = rest[:, axis].min()
    col = np.rint((rest[:, axis] - lo) / h).astype(int)
    first = pos[col == 0].mean(axis=0)
    edge = pos[col == cfg["n_clamp"] - 1].mean(axis=0)
    tip = pos[col == col.max()].mean(axis=0)
    # The clamp is a soft equality, so the held columns can tilt a little: measure
    # the chord against the held segment (the "platform"), not against the world.
    platform = math.atan2(-(edge[2] - first[2]), edge[axis] - first[axis])
    chord = math.atan2(-(tip[2] - edge[2]), tip[axis] - edge[axis])
    return math.degrees(chord - platform)


def bending_factor(
    n_free: int, poisson: float, orientation: str = "x", cfg: dict = CONFIG, tip_lumping: str = "equal"
) -> dict:
    """Bisect young (log scale) to a 41.5 deg chord angle; return k = B / (mu t^3) and the run details."""
    h, t = cfg["cell_m"], cfg["thickness_m"]
    w = cfg["areal_density_kg_m2"] * cfg["gravity_m_s2"]
    overhang = n_free * h
    c = overhang / 2.0
    b_astm = w * c**3

    def mu_from(young: float) -> float:
        return young / (2.0 * (1.0 + poisson))

    def angle(young: float) -> tuple[float, dict]:
        rest, pos, vmax, t_sim, stable = settle(strip_xml(n_free, young, poisson, cfg, orientation), cfg, tip_lumping, orientation)
        info = {"young": young, "max_qvel_m_s": vmax, "sim_time_s": round(t_sim, 4), "stable": stable}
        if not stable:
            return math.nan, info
        return chord_angle_deg(rest, pos, orientation, cfg), info

    # Bracket: the angle falls as young rises. Start from k = 1/6 (plate theory, nu = 0).
    y0 = b_astm / ((1.0 / 6.0) * t**3) * 2.0 * (1.0 + poisson)
    lo, hi = y0 / 4.0, y0 * 4.0
    a_lo, _ = angle(lo)
    a_hi, _ = angle(hi)
    for _ in range(8):
        if a_lo > ASTM_ANGLE_DEG and a_hi < ASTM_ANGLE_DEG:
            break
        if not a_lo > ASTM_ANGLE_DEG:
            lo /= 4.0
            a_lo, _ = angle(lo)
        if not a_hi < ASTM_ANGLE_DEG:
            hi *= 4.0
            a_hi, _ = angle(hi)
    # Checked after the loop, so a bracket reached on the last widening counts.
    if not (a_lo > ASTM_ANGLE_DEG and a_hi < ASTM_ANGLE_DEG):
        raise RuntimeError(f"no bracket for n_free={n_free}, poisson={poisson}: {a_lo}, {a_hi}")
    trace = []
    young, a_mid, info = math.nan, math.nan, {}
    for _ in range(cfg["max_bisect"]):
        young = math.sqrt(lo * hi)
        a_mid, info = angle(young)
        trace.append((young, a_mid))
        if not math.isfinite(a_mid):
            raise RuntimeError(f"unstable at young={young}")
        if abs(a_mid - ASTM_ANGLE_DEG) < cfg["angle_tol_deg"]:
            break
        if a_mid > ASTM_ANGLE_DEG:
            lo = young
        else:
            hi = young
    k = b_astm / (mu_from(young) * t**3)
    return {
        "n_free": n_free,
        "n_wide": cfg["n_wide"],
        "bending_length_cells": n_free / 2.0,
        "poisson": poisson,
        "orientation": orientation,
        "tip_lumping": tip_lumping,
        "young_pa": young,
        "chord_angle_deg": a_mid,
        "b_astm_n_m": b_astm,
        "k_b_over_mu_t3": k,
        "k_over_plate_nu0": k / (1.0 / 6.0),
        "max_qvel_m_s": info.get("max_qvel_m_s"),
        "sim_time_s": info.get("sim_time_s"),
        "bisect_steps": len(trace),
    }


def tip_twist_m(rest: np.ndarray, pos: np.ndarray, orientation: str) -> float:
    """Height of the tip column's last vertex across the strip minus its first (m): the twist at the tip."""
    axis = 0 if orientation == "x" else 1
    tip = np.isclose(rest[:, axis], rest[:, axis].max())
    column = pos[tip][np.argsort(rest[tip][:, 1 - axis])]
    return float(column[-1, 2] - column[0, 2])


def fine_check(cfg: dict = FINE_CONFIG) -> dict:
    """Chord angle and tip twist at each of ``k_probes``, then the bisected k, for one strip (``--fine``)."""
    n, nu, orientation, lumping = cfg["n_free"], cfg["poisson"], cfg["orientation"], cfg["tip_lumping"]
    h, t = cfg["cell_m"], cfg["thickness_m"]
    b_astm = cfg["areal_density_kg_m2"] * cfg["gravity_m_s2"] * (n * h / 2.0) ** 3
    width = cfg["n_wide"] * h
    probes = []
    for k in cfg["k_probes"]:
        young = 2.0 * (1.0 + nu) * b_astm / (k * t**3)
        rest, pos, vmax, t_sim, stable = settle(strip_xml(n, young, nu, cfg, orientation), cfg, lumping, orientation)
        if not stable:
            raise RuntimeError(f"unstable at k={k}, young={young}")
        twist = tip_twist_m(rest, pos, orientation)
        probes.append(
            {
                "k": k,
                "young_pa": young,
                "chord_angle_deg": chord_angle_deg(rest, pos, orientation, cfg),
                "tip_twist_m": twist,
                "tip_twist_over_width": twist / width,
                "max_qvel_m_s": vmax,
                "sim_time_s": round(t_sim, 4),
            }
        )
    row = bending_factor(n, nu, orientation, cfg, tip_lumping=lumping)
    return {"probes": probes, "row": row, "k": row["k_b_over_mu_t3"]}


def run(cfg: dict = CONFIG) -> dict:
    rows = []
    for n_free in cfg["n_free"]:
        for nu in cfg["poisson"]:
            rows.append(bending_factor(n_free, nu, "x", cfg))
    for nu in cfg["poisson"]:
        rows.append(bending_factor(cfg["orientation_check_n_free"], nu, "y", cfg))
    for n_wide in cfg["width_check_n_wide"]:
        wide = {**cfg, "n_wide": n_wide}
        rows.append({**bending_factor(cfg["width_check_n_free"], 0.0, "x", wide), "n_wide": n_wide})
    for n_free in cfg["half_tip_check_n_free"]:
        rows.append(bending_factor(n_free, 0.0, "x", cfg, tip_lumping="half"))
    equal = [r for r in rows if r["tip_lumping"] == "equal"]
    ks = [r["k_b_over_mu_t3"] for r in equal]
    return {
        "elastica_chord_angle_deg_at_lam_8": elastica_chord_angle_deg(8.0),
        "rows": rows,
        "k_min": min(ks),
        "k_max": max(ks),
        "k_scope": "k_min, k_max and k_by_n_free cover the equal-lumping rows (flexcomp's own masses); k_half_tip_by_n_free has the tip column at half mass",
        "k_by_n_free": {
            str(n): [r["k_b_over_mu_t3"] for r in equal if r["n_free"] == n and r["orientation"] == "x" and r["n_wide"] == cfg["n_wide"]]
            for n in cfg["n_free"]
        },
        "k_half_tip_by_n_free": {
            str(n): [r["k_b_over_mu_t3"] for r in rows if r["n_free"] == n and r["tip_lumping"] == "half"]
            for n in cfg["half_tip_check_n_free"]
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-record", action="store_true", help="print only; no registry line or JSON")
    ap.add_argument("--supersedes", metavar="RUN_ID", help="run_id of the earlier run this one corrects (experiments/README.md)")
    ap.add_argument("--fine", action="store_true", help="the 20-cells-per-bending-length strip (FINE_CONFIG) instead of CONFIG")
    args = ap.parse_args(argv)
    cfg, name = (FINE_CONFIG, "FINE_CONFIG") if args.fine else (CONFIG, "CONFIG")
    if mujoco.__version__ != cfg["mujoco"]:
        raise SystemExit(f"MuJoCo {mujoco.__version__} is installed but {name} records {cfg['mujoco']}: not running")
    out_path = FINE_OUT_PATH if args.fine else OUT_PATH
    slug = "cloth-mujoco-bending-fine" if args.fine else "cloth-mujoco-bending-check"
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + "-B-" + slug
    # robot-sim is not used: record this repo only (experiments/README.md: robot_sim_commit null).
    rec = {"bimanual_fold_commit": robot_sim.head_commit(REPO_ROOT), "dirty": robot_sim.is_dirty(REPO_ROOT)}
    t0 = time.time()
    res = fine_check(cfg) if args.fine else run(cfg)
    wall = time.time() - t0
    text = json.dumps(res, indent=2)
    print(text)
    if args.no_record:
        return 0
    config_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    doc = {
        "run_id": run_id,
        "generated_by": "python -m training.studies.cloth_priors.mujoco_bending" + (" --fine" if args.fine else ""),
        "bimanual_fold_commit": rec["bimanual_fold_commit"],
        "dirty": rec["dirty"],
        "config_hash": config_hash,
        "config": cfg,
        **({"supersedes": args.supersedes} if args.supersedes else {}),
        **res,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2) + "\n")
    if args.fine:
        metrics = {
            "k_half_tip_20_cells": round(res["k"], 4),
            "chord_angle_deg_at_k_probes": {f"{p['k']:g}": round(p["chord_angle_deg"], 2) for p in res["probes"]},
            "tip_twist_mm_at_k_probes": {f"{p['k']:g}": round(1000.0 * p["tip_twist_m"], 2) for p in res["probes"]},
        }
        notes = (
            "MuJoCo 3.7.0 flex cantilever-equivalent bending factor at 20 cells per bending length (40 free cells, tip "
            "column at half mass, timestep 2.5e-5 s), with chord angles and tip twist at k = 3/32, 1/10, 1/8 (decision 026). "
            "Native MuJoCo only; robot-sim not used."
        )
    else:
        metrics = {
            "k_min": round(res["k_min"], 4),
            "k_max": round(res["k_max"], 4),
            "k_by_n_free": {n: [round(k, 4) for k in ks] for n, ks in res["k_by_n_free"].items()},
            "k_half_tip_by_n_free": {n: [round(k, 4) for k in ks] for n, ks in res["k_half_tip_by_n_free"].items()},
        }
        notes = "MuJoCo 3.7.0 flex bending factor k = B / (mu t^3) from a simulated ASTM D1388 cantilever (decision 026). Native MuJoCo only; robot-sim not used."
    line = {
        "run_id": run_id,
        "date": now.isoformat(timespec="seconds"),
        "kind": "study",
        "phase": "B",
        "gate": None,
        "bimanual_fold_commit": rec["bimanual_fold_commit"],
        "robot_sim_commit": None,
        "dirty": rec["dirty"],
        "config_hash": config_hash,
        "config": cfg,
        "seeds": [],
        "wall_time_s": round(wall, 1),
        "metrics": metrics,
        "logs": [str(out_path.relative_to(REPO_ROOT))],
        "media": [],
        "notes": notes,
    }
    if args.supersedes:
        line["supersedes"] = args.supersedes
    with (REPO_ROOT / "experiments" / "registry.jsonl").open("a") as f:
        f.write(json.dumps(line, separators=(",", ":")) + "\n")
    print(f"wrote {out_path.relative_to(REPO_ROOT)} and registry line {run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
