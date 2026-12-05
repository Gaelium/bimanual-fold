"""The stand's stiffness (decision 032): a 3-D frame model of geometry.members(), its modes, sag and image shift.

Model (frame.py): every metal member is a chain of Euler-Bernoulli elements along its centreline with the
cited section (params.S2020, S2040) and aluminium moduli (params.AL_E_PA, AL_G_PA). Members meet at joint hubs:
the first member through a joint is continuous there, every other member is tied to it by a joint spring of
translational stiffness k_trans (N/m) and rotational stiffness k_rot (Nm/rad); "rigid joints" merge the hub
instead. Neither stiffness is known (no fetched or measured value for printed gussets on M3 screws and printed
slot keys). Every diagonal end is cut to clear its hosts, so the bracing load passes through the gussets alone;
joint_translation_estimate() puts that path near 1e6 N/m (an order-of-magnitude estimate, not a measurement).
So the report gives the rigid joints, a rotational sweep with the translation stiff (K_TRANS, an ASSUMPTION) and
a grid over both (K_TRANS_LEVELS x K_LEVELS, PRIOR ranges) and over the boom saddles. The hardware-phase tap
test (README, check H1) measures the real first frequency.

The boom rests on the two top cross rails through printed L saddles. The baseline models each rail's pair as a
30 mm aluminium 2020 link (an ASSUMPTION: the boom bears directly on the rail, so the contact carries load like
the metal); the "petg" variant models the pair as its two printed vertical flanges each bending on its own (PETG
Z modulus), a rough soft bound (saddle_section()). The camera, cradle, coupling and adapter ride on the boom as one rigid mass at
the adapter's front screw (the printed parts are > 100 times stiffer than the boom tip, see interface_stiffness()).
The base corners are pinned (the clamps of the recommended base) or clamped.

Disturbances (params): a quasi-static table acceleration of 1 m/s^2 along x, y and z (the whole stand's mass
loaded by -m a), and a 1 N force at the camera centre along x, y and z. Image shift: optics.Camera at HD2K.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import linalg

from . import frame as fr
from . import geometry as G
from . import optics
from . import params as P

S2020 = fr.Section("2020", P.S2020["A"], P.S2020["I"], P.S2020["I"], P.S2020["J"], P.S2020["mass_per_m"], P.AL_E_PA, P.AL_G_PA)
# 2040 on edge, built with ref = world x: local y = x (lateral, weak axis, Iz), local z = up (strong axis, Iy).
S2040 = fr.Section("2040", P.S2040["A"], P.S2040["I_strong"], P.S2040["I_weak"], P.S2040["J"], P.S2040["mass_per_m"],
                   P.AL_E_PA, P.AL_G_PA)
S4040 = fr.Section("4040", P.S4040["A"], P.S4040["I"], P.S4040["I"], P.S4040["J"], P.S4040["mass_per_m"], P.AL_E_PA, P.AL_G_PA)
# Joint springs. K_TRANS is an ASSUMPTION (not measured, not cited): the joints stiff in translation, the baseline of
# the rotational sweep. K_LEVELS and K_TRANS_LEVELS are PRIOR ranges (no source): rotation from rigid to 100 Nm/rad,
# translation from stiff down to below joint_translation_estimate()'s ~1e6 N/m (bearing at the screws and the
# printed slot keys add compliance in series with the gusset plate).
K_TRANS = 1e9  # N/m, ASSUMPTION: "stiff in translation"
K_ROT_RIGID = 1e7  # Nm/rad: "rigid in rotation" when only the translation varies (matches merged joints, see tests)
K_LEVELS = (None, 3000.0, 1000.0, 300.0, 100.0)  # Nm/rad, PRIOR range; None = rigid
K_TRANS_LEVELS = (K_TRANS, 1e7, 3e6, 1e6, 3e5)  # N/m, PRIOR range
SADDLES = ("al2020", "petg")  # boom saddle model: the baseline ASSUMPTION and the rough PETG bound
GRID_K_LEVELS = (None, 1000.0, 100.0)  # the rotational levels of the full grid (the sweep above has all five)
PX_BUDGET = 1.0  # px: the image-shift budget of checks H2 and H3 (README), used to place H1's bar


def _key(p) -> tuple:
    return tuple(np.round(np.asarray(p, float), 5))


def saddle_section(kind: str = "al2020") -> fr.Section:
    """The boom saddle link's section. "al2020": the baseline ASSUMPTION (the boom bears on the rail, modelled as a
    30 mm 2020 link). "petg": the rough soft bound, the pair's two printed vertical flanges (parts_dims.saddles())
    each bending on its own (no composite action, no friction from the boom's weight on the rail). "petg_pair": the
    same two flanges acting as one section about the boom's centre (parallel-axis term). Both PETG readings use the
    Z modulus (the flanges bend across their layers), the shear modulus from the PRIOR Poisson ratio and
    thin-rectangle torsion constants."""
    if kind == "al2020":
        return S2020
    if kind not in ("petg", "petg_pair"):
        raise ValueError(kind)
    from . import parts_dims as D

    sd = D.saddles()[0]
    lo, hi = (np.asarray(v, float) for v in sd["flange_v"])
    t, w = float(hi[0] - lo[0]), float(hi[1] - lo[1])  # flange thickness (x) and width (y)
    d = abs(float((lo[0] + hi[0]) / 2) - P.X_BOOM)  # flange centre from the boom's centre plane
    E = P.PETG_E_Z_PA
    # vertical link: local y = world x (across the flanges), local z = world y (along the rail)
    Iz = 2 * (w * t**3 / 12 + (w * t * d * d if kind == "petg_pair" else 0.0))
    Iy = 2 * (t * w**3 / 12)
    J = 2 * (w * t**3 / 3)
    return fr.Section(f"{kind}_saddle", 2 * w * t, Iy, Iz, J, 2 * w * t * P.PETG_DENSITY_G_CM3 * 1000 * PRINT_FILL,
                      E, E / (2 * (1 + P.PETG_POISSON_PRIOR)))


def chains(saddle: str = "al2020") -> list[tuple[str, list[tuple], fr.Section, tuple | None]]:
    """Member centrelines as node chains through their joints (zone frame)."""
    X, YF, YB = P.X_POST, P.Y_FRONT, P.Y_BACK
    zb, zt, zm = G.Z_BASE_C, G.Z_TOP_C, G.Z_BOOM_C
    diag_tops = {}
    for w, (u0, u1) in G.DIAGONALS.items():
        m = G.member(f"diag_{w}")
        diag_tops[_key(m.p1[:2])] = m.p1
    out = []
    for sx in (-1, 1):
        for y in (YF, YB):
            pts = [(sx * X, y, zb)]
            if _key((sx * X, y)) in diag_tops:
                pts.append((sx * X, y, P.DIAG_TOP_Z))
            pts.append((sx * X, y, zt))
            out.append((f"post_{sx}_{y}", pts, S2020, None))
        for z, lvl in ((zb, "base"), (zt, "top")):
            out.append((f"rail_{lvl}_{sx}", [(sx * X, YF, z), (sx * X, YB, z)], S2020, None))
    for y in (YF, YB):
        out.append((f"cross_base_{y}", [(-X, y, zb), (X, y, zb)], S2020, None))
        out.append((f"cross_top_{y}", [(-X, y, zt), (P.X_BOOM, y, zt), (X, y, zt)], S2020, None))
        out.append((f"saddle_{y}", [(P.X_BOOM, y, zt), (P.X_BOOM, y, zm)], saddle_section(saddle), None))
    for w in G.DIAGONALS:
        m = G.member(f"diag_{w}")
        out.append((f"diag_{w}", [m.p0, m.p1], S2020, None))
    a = adapter_screw_y()
    out.append(("boom", [(P.X_BOOM, YB, zm), (P.X_BOOM, YF, zm), (P.X_BOOM, a[1], zm), (P.X_BOOM, a[0], zm)], S2040, (1.0, 0.0, 0.0)))
    return out


def adapter_screw_y() -> tuple[float, float]:
    from . import parts_dims as D

    ys = sorted({y for _, y, _ in D.adapter()["screws"]})
    return ys[0], ys[-1]


def tip_masses() -> list[dict]:
    """The camera-end masses (kg) and their centres (zone frame): camera (datasheet), printed parts (CAD volume x
    PETG density x PRINT_FILL), balls and magnets."""
    from . import parts_dims as D

    cp = G.camera_pose()
    c = cp["centre"]
    out = [{"name": "zed_mini", "mass": cp["mass"], "at": (c[0], 0.0, c[2] + cp["depth"] / 2),
            "inertia": _box_inertia(cp["mass"], (cp["width"], cp["height"], cp["depth"]))}]
    vols = printed_volumes_m3()
    for name in ("adapter", "cradle"):
        if name in vols:
            v, centre, size = vols[name]
            m = v * P.PETG_DENSITY_G_CM3 * 1000 * PRINT_FILL
            out.append({"name": name, "mass": m, "at": tuple(centre), "inertia": _box_inertia(m, size)})
    lay_z = G.stack()
    out.append({"name": "balls (9)", "mass": 9 * D.ball_mass_kg(), "at": (c[0], 0.0, lay_z["pair_z"]), "inertia": (0, 0, 0)})
    out.append({"name": "magnets (3)", "mass": 3 * MAGNET_MASS_KG, "at": (c[0], 0.0, lay_z["adapter_face"] + 0.008), "inertia": (0, 0, 0)})
    return out


# PRIOR: a printed part's mass as a fraction of its solid volume at the README settings (4 walls, 40 % infill); used
# for every printed part's mass and filament estimate (no slicer was run).
PRINT_FILL = 0.6
MAGNET_MASS_KG = 0.0030  # PRIOR (not on the vendor page): 10 x 5 mm disc at ~7.5 g/cm3


def printed_volumes_m3() -> dict:
    """Solid volume, centroid and bounding size of the adapter and cradle (from the STL if built, else boxes)."""
    import json

    path = P.PLATFORM_DIR / "results" / "parts.json"
    if path.exists():
        d = json.loads(path.read_text())
        return {k: (v["volume_m3"], v["centroid_m"], v["size_m"]) for k, v in d.items() if k in ("adapter", "cradle")}
    from . import parts_dims as D

    out = {}
    for name, keys in (("adapter", ("plate", "cheek_left_web", "cheek_left_grip", "cheek_right_web", "cheek_right_grip")),
                       ("cradle", ("plate", "wall"))):
        src = D.adapter() if name == "adapter" else D.cradle()
        vol, mom = 0.0, np.zeros(3)
        lo_all, hi_all = np.full(3, np.inf), np.full(3, -np.inf)
        for k in keys:
            lo, hi = np.asarray(src[k][0]), np.asarray(src[k][1])
            v = float(np.prod(hi - lo))
            vol += v
            mom += v * (lo + hi) / 2
            lo_all, hi_all = np.minimum(lo_all, lo), np.maximum(hi_all, hi)
        out[name] = (vol, tuple(mom / vol), tuple(hi_all - lo_all))
    return out


def _box_inertia(m: float, size) -> tuple[float, float, float]:
    a, b, c = size
    return (m * (b * b + c * c) / 12, m * (a * a + c * c) / 12, m * (a * a + b * b) / 12)


def gusset_masses() -> list[tuple[tuple, float]]:
    """(nearest joint point, mass) of each gusset plate (solid PETG x PRINT_FILL)."""
    out = []
    for g in G.gussets():
        uv = g.outline_uv
        area = 0.5 * abs(np.dot(uv[:, 0], np.roll(uv[:, 1], 1)) - np.dot(uv[:, 1], np.roll(uv[:, 0], 1)))
        m = area * P.GUSSET_T * P.PETG_DENSITY_G_CM3 * 1000 * PRINT_FILL
        c = g.to_world(uv.mean(0))[0]
        out.append((tuple(c), m))
    return out


def build(k_joint: float | None = None, support: str = "pinned", n_sub: int = 6, k_trans: float | None = None,
          saddle: str = "al2020") -> tuple[fr.Frame, dict]:
    """The frame. k_joint (Nm/rad) and k_trans (N/m) are the joint springs; both None = rigid (merged) joints; one
    None = K_ROT_RIGID or K_TRANS for it."""
    f = fr.Frame()
    hubs: dict[tuple, int] = {}
    springs = not (k_joint is None and k_trans is None)
    kr = K_ROT_RIGID if k_joint is None else k_joint
    kt = K_TRANS if k_trans is None else k_trans
    for name, pts, sec, ref in chains(saddle):
        nodes = []
        for p in pts:
            k = _key(p)
            if k not in hubs:
                hubs[k] = f.add_node(p, f"{name}@{k}")
                nodes.append(hubs[k])
            elif not springs:
                nodes.append(hubs[k])
            else:
                nn = f.add_node(p, f"{name}@{k}")
                f.springs.append(fr.Spring(hubs[k], nn, (kt,) * 3, (kr,) * 3, f"joint {name}"))
                nodes.append(nn)
        for a, b in zip(nodes[:-1], nodes[1:]):
            n = n_sub if np.linalg.norm(f.nodes[b] - f.nodes[a]) > 0.1 else 1
            f.add_beam(a, b, sec, n, ref=ref, name=name)
    for k, h in hubs.items():
        if abs(k[2] - G.Z_BASE_C) < 1e-6 and abs(abs(k[0]) - P.X_POST) < 1e-6:
            f.fix(h, (0, 1, 2) if support == "pinned" else (0, 1, 2, 3, 4, 5))
    tip = hubs[_key((P.X_BOOM, adapter_screw_y()[0], G.Z_BOOM_C))]
    for t in tip_masses():
        f.masses.append(fr.OffsetMass(tip, t["at"], t["mass"], t["inertia"], t["name"]))
    pts = np.array(f.nodes)
    for c, m in gusset_masses():
        j = int(np.argmin(np.linalg.norm(pts - np.asarray(c), axis=1)))
        f.masses.append(fr.OffsetMass(j, c, m, (0, 0, 0), "gusset"))
    return f, {"tip": tip, "hubs": hubs}


def camera_move(f: fr.Frame, u: np.ndarray, tip: int) -> tuple[np.ndarray, np.ndarray]:
    c = G.camera_pose()["centre"]
    t, th = fr.node_pose_change(u, tip)
    return t + np.cross(th, c - f.nodes[tip]), th


def analyse(k_joint: float | None = None, support: str = "pinned", cam: optics.Camera | None = None) -> dict:
    cam = cam or optics.Camera()
    f, info = build(k_joint, support)
    tip = info["tip"]
    hz, shapes = fr.modes(f, 6)
    _, M = fr.assemble(f)
    out = {"k_joint_nm_per_rad": k_joint, "support": support, "modes_hz": [round(float(h), 2) for h in hz],
           "structural_mass_kg": round(f.structural_mass_kg(), 3), "total_mass_kg": round(f.total_mass_kg(), 3)}
    modes = []
    for i in range(3):
        d, th = camera_move(f, shapes[:, i], tip)
        s = float(np.abs(d).max()) or 1.0
        modes.append({"hz": round(float(hz[i]), 2), "camera_translation_dir": [round(float(v / s), 2) for v in d],
                      "camera_rotation_per_m": [round(float(v / s), 2) for v in th]})
    out["first_modes"] = modes
    # gravity sag (static; calibration happens with the stand loaded, so this is not an error, only a check)
    u = fr.solve_static(f, fr.gravity_load(f))
    d, th = camera_move(f, u, tip)
    out["gravity"] = {"camera_translation_mm": [round(float(v) * 1e3, 4) for v in d],
                      "camera_rotation_mrad": [round(float(v) * 1e3, 4) for v in th], **_px(cam, d, th)}
    acc = {}
    for k, ax in enumerate("xyz"):
        a = np.zeros(f.ndof)
        a[k::6] = -P.DISTURBANCE_ACCEL
        u = fr.solve_static(f, M @ a)
        d, th = camera_move(f, u, tip)
        acc[ax] = {"camera_translation_um": round(float(np.linalg.norm(d)) * 1e6, 3),
                   "camera_rotation_urad": round(float(np.linalg.norm(th)) * 1e6, 3), **_px(cam, d, th)}
    out["per_1ms2_table_accel"] = acc
    frc = {}
    c = G.camera_pose()["centre"]
    for k, ax in enumerate("xyz"):
        F = fr.point_load(f, tip, np.eye(3)[k] * P.DISTURBANCE_FORCE, at=c)
        u = fr.solve_static(f, F)
        d, th = camera_move(f, u, tip)
        frc[ax] = {"camera_translation_um": round(float(np.linalg.norm(d)) * 1e6, 3),
                   "camera_rotation_urad": round(float(np.linalg.norm(th)) * 1e6, 3),
                   "stiffness_n_per_mm": round(P.DISTURBANCE_FORCE / max(abs(float(d[k])), 1e-15) / 1e3, 2), **_px(cam, d, th)}
    out["per_1N_at_camera"] = frc
    return out


def _px(cam: optics.Camera, d, th) -> dict:
    s = cam.shift_px(d, th)
    return {"image_shift_max_px": round(s["max_px"], 4), "image_shift_rms_px": round(s["rms_px"], 4)}


def settle(f1_hz: float) -> dict:
    """Free-decay times of the first mode at the damping prior's ends: to 10 % and to 1 % of the initial amplitude."""
    out = {}
    for z in P.DAMPING_PRIOR:
        w = 2 * math.pi * f1_hz
        out[f"zeta_{z}"] = {"to_10pct_s": round(math.log(10) / (z * w), 3), "to_1pct_s": round(math.log(100) / (z * w), 3),
                            "resonant_amplification": round(1 / (2 * z), 1)}
    return out


def interface_stiffness() -> dict:
    """Order-of-magnitude check that the printed camera-end parts are stiff next to the boom tip: the adapter's
    two cheek webs as cantilevers in lateral bending (PETG Z modulus, the weakest), against the boom tip."""
    from . import parts_dims as D

    a = D.adapter()
    lo, hi = np.asarray(a["cheek_left_web"][0]), np.asarray(a["cheek_left_web"][1])
    t = hi[0] - lo[0]
    depth = hi[1] - lo[1]
    L = hi[2] - lo[2]
    I = depth * t**3 / 12
    k = 2 * 3 * P.PETG_E_Z_PA * I / L**3
    return {"cheek_webs_lateral_n_per_m": round(k, 1), "web_length_m": round(L, 4), "web_thickness_m": round(float(t), 4)}


def tipping(push_n: float = 10.0) -> dict:
    """Static tipping of the free-standing (unclamped) stand about its front base edge (y = rail front), and the
    ballast needed on the back rail for a stated horizontal push at the boom tip toward -y."""
    f, info = build(None)
    y_edge = P.Y_RAIL[0]
    mom_over, mom_rest, mass = 0.0, 0.0, 0.0
    for e in f.elements:
        p, q = f.nodes[e.i], f.nodes[e.j]
        m = e.section.mass_per_m * float(np.linalg.norm(q - p))
        yc = float((p[1] + q[1]) / 2)
        mass += m
        if yc < y_edge:
            mom_over += m * (y_edge - yc)
        else:
            mom_rest += m * (yc - y_edge)
    for om in f.masses:
        yc = float(om.point[1])
        mass += om.mass
        if yc < y_edge:
            mom_over += om.mass * (y_edge - yc)
        else:
            mom_rest += om.mass * (yc - y_edge)
    g = fr.G0
    push_moment = push_n * G.Z_BOOM_C
    arm_back = P.Y_BACK - y_edge
    need = max(0.0, (mom_over * g + push_moment - mom_rest * g) / (g * arm_back))
    return {"mass_kg": round(mass, 3), "overturning_kgm": round(mom_over, 4), "restoring_kgm": round(mom_rest, 4),
            "static_safety_factor": round(mom_rest / mom_over, 2) if mom_over > 0 else None,
            "push_n": push_n, "push_height_m": round(G.Z_BOOM_C, 3),
            "ballast_on_back_rail_kg_for_push": round(need, 2)}


def sway(k_rot: float | None, k_trans: float | None, saddle: str = "al2020", cam: optics.Camera | None = None) -> dict:
    """The sideways numbers of one joint / saddle model: the first three modes, the image shift per 1 m/s^2 of table
    acceleration along x and per 1 N at the camera along x (pinned base)."""
    cam = cam or optics.Camera()
    f, info = build(k_rot, "pinned", k_trans=k_trans, saddle=saddle)
    tip = info["tip"]
    hz, _ = fr.modes(f, 3)
    K, M = fr.assemble(f)
    free = fr.free_dofs(f)
    cho = linalg.cho_factor(K[np.ix_(free, free)])

    def solve(F):
        u = np.zeros(f.ndof)
        u[free] = linalg.cho_solve(cho, F[free])
        return u

    a = np.zeros(f.ndof)
    a[0::6] = -P.DISTURBANCE_ACCEL
    d, th = camera_move(f, solve(M @ a), tip)
    acc = _px(cam, d, th)["image_shift_max_px"]
    c = G.camera_pose()["centre"]
    d, th = camera_move(f, solve(fr.point_load(f, tip, (P.DISTURBANCE_FORCE, 0, 0), at=c)), tip)
    return {"k_rot_nm_per_rad": k_rot, "k_trans_n_per_m": k_trans, "saddle": saddle,
            "modes_hz": [round(float(h), 2) for h in hz], "accel_x_px": round(acc, 4),
            "force_x_px": round(_px(cam, d, th)["image_shift_max_px"], 4)}


def joint_grid(cam: optics.Camera | None = None) -> list[dict]:
    """sway() over the PRIOR ranges: every K_TRANS_LEVELS x GRID_K_LEVELS x SADDLES (the first row, all rigid, is
    the merged-joint model)."""
    cam = cam or optics.Camera()
    rows = []
    for saddle in SADDLES:
        rows.append(sway(None, None, saddle, cam))
        for kt in K_TRANS_LEVELS:
            for kr in GRID_K_LEVELS:
                rows.append(sway(kr, kt, saddle, cam))
    return rows


def sway_range(rows: list[dict]) -> dict:
    """Min and max of the first mode and the sideways image shifts over grid rows, per saddle model and overall."""
    def rng(rs):
        f1 = [r["modes_hz"][0] for r in rs]
        return {"first_mode_hz": [min(f1), max(f1)], "accel_x_px": [min(r["accel_x_px"] for r in rs), max(r["accel_x_px"] for r in rs)],
                "force_x_px": [min(r["force_x_px"] for r in rs), max(r["force_x_px"] for r in rs)], "rows": len(rs)}

    out = {s: rng([r for r in rows if r["saddle"] == s]) for s in SADDLES}
    out["all"] = rng(rows)
    return out


def h1_bar(rows: list[dict], budget_px: float = PX_BUDGET) -> dict:
    """H1's pass bar from the model: the lowest first mode above which every modelled stand (grid row) keeps the
    1 m/s^2 table acceleration under budget_px. The bar is the lowest whole Hz strictly above the highest first mode
    of a row over the budget, floor(max) + 1, so a row at a whole number of Hz stays below it (review round 3; the
    lowest grid mode if no row is over the budget)."""
    over = [r for r in rows if r["accel_x_px"] > budget_px]
    bar = math.floor(max(r["modes_hz"][0] for r in over)) + 1 if over else math.floor(min(r["modes_hz"][0] for r in rows))
    above = [r for r in rows if r["modes_hz"][0] >= bar]
    return {"budget_px_per_1ms2": budget_px, "bar_hz": bar, "rows_over_budget": len(over), "rows": len(rows),
            "worst_px_at_or_above_bar": max(r["accel_x_px"] for r in above) if above else None,
            "rule": "lowest whole Hz above every grid row whose 1 m/s^2 image shift exceeds the budget"}


def joint_translation_estimate() -> dict:
    """Order-of-magnitude estimate (design arithmetic, not a measurement and not cited) of the translational
    stiffness of the bracing path at a diagonal's end: the gusset plate as a strip one member wide (20 mm) and
    GUSSET_T thick in tension between the centroid of the diagonal's two screws and that of the post's two screws,
    k = E t w / L, PETG E in the print plane (datasheet). Bearing at the M3 screws and the printed slot keys add
    compliance in series (softer); a load path in the plate wider than the 20 mm strip makes it stiffer. So the
    estimate bounds neither side: it is an order of magnitude, and the PRIOR grid (K_TRANS_LEVELS) spans both
    sides of it."""
    ks = []
    for g in G.gussets():
        hd = np.array([h[:2] for h in g.holes_uv if h[2] == "diagonal"])
        hp = np.array([h[:2] for h in g.holes_uv if h[2] == "post"])
        if len(hd) and len(hp):
            L = float(np.linalg.norm(hd.mean(0) - hp.mean(0)))
            ks.append((g.name, L, P.PETG_E_PA * P.GUSSET_T * P.SQ / L))
    k = [v for _, _, v in ks]
    return {"k_n_per_m": [round(min(k), -3), round(max(k), -3)], "screw_group_distance_m": [round(min(L for _, L, _ in ks), 4),
            round(max(L for _, L, _ in ks), 4)], "gussets": len(ks), "status": "estimate (design arithmetic), not cited"}


def boom_statics() -> dict:
    """The boom as a beam on the two top cross rails (statically determinate): the rails' reactions under gravity
    from the boom's own weight and the camera-end masses. A negative back reaction means the back saddles hold the
    boom down in tension through their printed flanges."""
    m = G.member("boom")
    mb = S2040.mass_per_m * m.length
    yb = (m.p0[1] + m.p1[1]) / 2
    loads = [(mb, yb)] + [(t["mass"], float(t["at"][1])) for t in tip_masses()]
    W = sum(w for w, _ in loads) * fr.G0
    mom = sum(w * fr.G0 * (y - P.Y_FRONT) for w, y in loads)
    r_back = mom / (P.Y_BACK - P.Y_FRONT)
    y_end = max(m.p0[1], m.p1[1])
    # a weight on the boom's back end (over the back rail) that brings the back reaction to zero
    counter = max(0.0, -r_back * (P.Y_BACK - P.Y_FRONT) / ((y_end - P.Y_FRONT) * fr.G0))
    return {"front_rail_n": round(W - r_back, 2), "back_rail_n": round(r_back, 2), "boom_and_camera_end_n": round(W, 2),
            "back_saddles_in_tension": r_back < 0, "back_end_weight_for_zero_tension_kg": round(counter, 2)}


def report() -> dict:
    cam = optics.Camera()
    base = analyse(None, "pinned", cam)
    sens = []
    for k in K_LEVELS:
        a = analyse(k, "pinned", cam) if k is not None else base
        sens.append({"k_joint_nm_per_rad": k, "k_trans_n_per_m": K_TRANS if k is not None else None, "modes_hz": a["modes_hz"][:3],
                     "accel_x_px": a["per_1ms2_table_accel"]["x"]["image_shift_max_px"],
                     "force_x_px": a["per_1N_at_camera"]["x"]["image_shift_max_px"]})
    clamped = analyse(None, "clamped", cam)
    k1000 = analyse(1000.0, "pinned", cam)
    grid = joint_grid(cam)
    rng = sway_range(grid)
    lo = min(grid, key=lambda r: r["modes_hz"][0])
    return {"rigid_joints": base, "k1000": k1000, "joint_sensitivity": sens,
            "joint_assumptions": {"k_trans_assumption_n_per_m": K_TRANS, "k_rot_rigid_nm_per_rad": K_ROT_RIGID,
                                  "k_rot_levels_nm_per_rad": list(K_LEVELS), "k_trans_levels_n_per_m": list(K_TRANS_LEVELS),
                                  "grid_k_rot_levels_nm_per_rad": list(GRID_K_LEVELS), "saddles": list(SADDLES),
                                  "status": "K_TRANS an ASSUMPTION; both level sets PRIOR ranges (no source)"},
            "joint_translation_estimate": joint_translation_estimate(),
            "joint_grid": grid, "sway_range": rng, "h1": h1_bar(grid),
            "settle_softest": settle(lo["modes_hz"][0]), "settle_at_h1_bar": settle(h1_bar(grid)["bar_hz"]),
            "saddle_petg_pair_rigid_joints": sway(None, None, "petg_pair", cam),
            "clamped_base_modes_hz": clamped["modes_hz"][:3], "settle_rigid": settle(base["modes_hz"][0]),
            "settle_k1000": settle(k1000["modes_hz"][0]), "interface": interface_stiffness(), "tipping": tipping(),
            "boom_statics": boom_statics(),
            "tip_masses": [{"name": t["name"], "mass_kg": round(t["mass"], 4)} for t in tip_masses()]}


def _simple(kind: str, cam: optics.Camera, foot_k_rot: float | None = None) -> dict:
    """A simpler stand with the same camera-end masses and boom section, feet fully fixed (its best case), rigid
    joints: "post" = one 2020 post at the placeholder's post (x_boom, 0.6) with the 2040 boom on top (the
    placeholder's own shape); "post4040" = the same with a 4040 post (params.S4040; decision 008 reserved a 60 mm
    post section); "portal" = two 2020 posts at (+-X_POST, Y_FRONT) joined by a top 2020 rail, boom from its
    middle. foot_k_rot (Nm/rad, posts only): the post's foot joint as a spring (translation K_TRANS) instead of
    fully fixed, for the same-joint comparison with the tower's rotational sweep."""
    f = fr.Frame()
    zt, zb = P.Z_TOP[1], G.Z_BOOM_C
    tip_y = adapter_screw_y()[0]
    if kind in ("post", "post4040"):
        foot = f.add_node((P.X_BOOM, 0.6, 0.0))
        top = f.add_node((P.X_BOOM, 0.6, zb))
        f.add_beam(foot, top, S4040 if kind == "post4040" else S2020, 12, name="post")
        if foot_k_rot is None:
            f.fix(foot)
        else:
            ground = f.add_node((P.X_BOOM, 0.6, 0.0))
            f.fix(ground)
            f.springs.append(fr.Spring(ground, foot, (K_TRANS,) * 3, (foot_k_rot,) * 3, "foot"))
        root = top
    else:
        feet = [f.add_node((s * P.X_POST, P.Y_FRONT, 0.0)) for s in (-1, 1)]
        tops = [f.add_node((s * P.X_POST, P.Y_FRONT, zt)) for s in (-1, 1)]
        mid = f.add_node((P.X_BOOM, P.Y_FRONT, zt))
        for a, b in zip(feet, tops):
            f.add_beam(a, b, S2020, 12, name="post")
            f.fix(a)
        f.add_beam(tops[0], mid, S2020, 3, ref=(0, 0, 1), name="rail")
        f.add_beam(mid, tops[1], S2020, 3, ref=(0, 0, 1), name="rail")
        root = f.add_node((P.X_BOOM, P.Y_FRONT, zb))
        f.add_beam(mid, root, S2020, 1, name="link")
    tip = f.add_node((P.X_BOOM, tip_y, zb))
    f.add_beam(root, tip, S2040, 10, ref=(1, 0, 0), name="boom")
    for t in tip_masses():
        f.masses.append(fr.OffsetMass(tip, t["at"], t["mass"], t["inertia"], t["name"]))
    hz, _ = fr.modes(f, 3)
    _, M = fr.assemble(f)
    c = G.camera_pose()["centre"]
    a = np.zeros(f.ndof)
    a[0::6] = -P.DISTURBANCE_ACCEL
    d, th = camera_move(f, fr.solve_static(f, M @ a), tip)
    acc = _px(cam, d, th)["image_shift_max_px"]
    d, th = camera_move(f, fr.solve_static(f, fr.point_load(f, tip, (P.DISTURBANCE_FORCE, 0, 0), at=c)), tip)
    return {"shape": kind if foot_k_rot is None else f"{kind}, foot joint {foot_k_rot:g} Nm/rad",
            "modes_hz": [round(float(h), 2) for h in hz], "structural_mass_kg": round(f.structural_mass_kg(), 3),
            "accel_x_px": acc, "force_x_px": _px(cam, d, th)["image_shift_max_px"],
            "stiffness_x_n_per_mm": round(P.DISTURBANCE_FORCE / max(abs(float(d[0])), 1e-15) / 1e3, 2)}


def screening() -> list[dict]:
    """Decision 032's options on the same model: the single 2020 post, the single 4040 post, the portal, and the
    braced tower (the design), all with rigid joints and the simple shapes' feet fully fixed (their best case); then
    the 4040 post and the tower with the same rotational joint springs (1000 and 100 Nm/rad, translation K_TRANS):
    the post's foot joint, every joint of the tower."""
    cam = optics.Camera()
    rows = [_simple("post", cam), _simple("post4040", cam), _simple("portal", cam)]
    for k in (None, 1000.0, 100.0):
        t = analyse(k, "pinned", cam)
        if k is not None:
            rows.append(_simple("post4040", cam, k))
        rows.append({"shape": "braced tower (design)" if k is None else f"braced tower (design), joints {k:g} Nm/rad",
                     "modes_hz": t["modes_hz"][:3], "structural_mass_kg": t["structural_mass_kg"],
                     "accel_x_px": t["per_1ms2_table_accel"]["x"]["image_shift_max_px"],
                     "force_x_px": t["per_1N_at_camera"]["x"]["image_shift_max_px"],
                     "stiffness_x_n_per_mm": t["per_1N_at_camera"]["x"]["stiffness_n_per_mm"]})
    return rows
