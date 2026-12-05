"""The camera stand of decision 032 (hardware/camera-platform): the frame FE against closed forms, the kinematic
mount, the geometry (stock lengths, envelope clearance, placeholder fit), the printed parts' printability and the
BOM. The CAD tests build every part once (about 3 s)."""

from __future__ import annotations

import csv
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
STAND_DIR = ROOT / "hardware" / "camera-platform"
sys.path.insert(0, str(STAND_DIR))

from stand import checks as K  # noqa: E402
from stand import clearance as C  # noqa: E402
from stand import frame as fr  # noqa: E402
from stand import geometry as G  # noqa: E402
from stand import mount as M  # noqa: E402
from stand import optics  # noqa: E402
from stand import params as P  # noqa: E402
from stand import parts_dims as D  # noqa: E402
from stand import structure as S  # noqa: E402

E, GM = 69e9, 26e9
SEC = fr.Section("test", A=1.8e-4, Iy=0.72e-8, Iz=0.72e-8, J=0.07e-8, mass_per_m=0.48, E=E, G=GM)


def cantilever(n_sub: int = 20, L: float = 1.0) -> tuple[fr.Frame, int]:
    f = fr.Frame()
    a = f.add_node((0, 0, 0), "root")
    b = f.add_node((L, 0, 0), "tip")
    f.add_beam(a, b, SEC, n_sub=n_sub, ref=(0, 0, 1))
    f.fix(a)
    return f, b


# ---------------------------------------------------------------------------
# Frame FE against closed forms
# ---------------------------------------------------------------------------


def test_cantilever_tip_deflection_matches_pl3_over_3ei():
    f, tip = cantilever()
    F = fr.point_load(f, tip, (0, 0, -10.0))
    u = fr.solve_static(f, F)
    want = 10.0 * 1.0**3 / (3 * E * SEC.Iy)
    assert u[6 * tip + 2] == pytest.approx(-want, rel=1e-6)


def test_cantilever_first_frequency_matches_euler_bernoulli():
    f, _ = cantilever(n_sub=30)
    hz, _ = fr.modes(f, 2)
    want = 1.875104**2 / (2 * math.pi) * math.sqrt(E * SEC.Iy / (SEC.mass_per_m * 1.0**4))
    assert hz[0] == pytest.approx(want, rel=2e-3)  # the two bending planes are equal (square section)


def test_cantilever_twist_matches_tl_over_gj():
    f, tip = cantilever(n_sub=4)
    F = np.zeros(f.ndof)
    F[6 * tip + 3] = 2.0  # 2 N m about the beam axis
    u = fr.solve_static(f, F)
    assert u[6 * tip + 3] == pytest.approx(2.0 / (GM * SEC.J), rel=1e-9)


def test_offset_load_adds_its_moment():
    """A force applied 0.1 m beyond the tip through a rigid offset = the same force on a 1.1 m cantilever's tip node
    position plus nothing else: tip deflection of PL^3/3EI + PL^2 e/2EI at the tip node."""
    f, tip = cantilever()
    F = fr.point_load(f, tip, (0, 0, -10.0), at=(1.1, 0, 0))
    u = fr.solve_static(f, F)
    P_, L, e = 10.0, 1.0, 0.1
    want = P_ * L**3 / (3 * E * SEC.Iy) + P_ * e * L**2 / (2 * E * SEC.Iy)
    assert u[6 * tip + 2] == pytest.approx(-want, rel=1e-6)


def test_offset_mass_lowers_frequency_as_rayleigh_predicts():
    f, tip = cantilever(n_sub=30)
    m = 0.5
    f.masses.append(fr.OffsetMass(tip, (1.0, 0, 0), m))
    hz, _ = fr.modes(f, 1)
    k = 3 * E * SEC.Iy
    want = math.sqrt(k / (m + 0.2427 * SEC.mass_per_m)) / (2 * math.pi)  # tip mass + 33/140 of the beam
    assert hz[0] == pytest.approx(want, rel=5e-3)


def test_joint_spring_in_series():
    """Two coincident nodes joined by a rotational spring at the root: tip deflection adds P L^2 / k."""
    f = fr.Frame()
    a = f.add_node((0, 0, 0))
    h = f.add_node((0, 0, 0))
    b = f.add_node((1, 0, 0))
    f.add_beam(h, b, SEC, n_sub=10, ref=(0, 0, 1))
    k = 500.0
    f.springs.append(fr.Spring(a, h, (1e12, 1e12, 1e12), (k, k, k)))
    f.fix(a)
    u = fr.solve_static(f, fr.point_load(f, b, (0, 0, -10.0)))
    want = 10.0 / (3 * E * SEC.Iy) + 10.0 / k
    assert u[6 * b + 2] == pytest.approx(-want, rel=1e-6)


# ---------------------------------------------------------------------------
# Optics
# ---------------------------------------------------------------------------


def test_image_shift_of_a_pure_lateral_move():
    cam = optics.Camera()
    d = 1e-3  # 1 mm sideways at 0.94 m: f d / Z on the table plane
    s = cam.shift_px(np.array([d, 0, 0]), np.zeros(3))
    assert s["max_px"] == pytest.approx(cam.f * d / 0.94, rel=1e-6)


# ---------------------------------------------------------------------------
# The stand's structure
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def report():
    return S.report()


def test_stand_first_mode_and_disturbances_in_range(report):
    r = report["rigid_joints"]
    assert r["modes_hz"][0] > 15.0
    assert r["per_1ms2_table_accel"]["x"]["image_shift_max_px"] < 1.0
    assert r["per_1N_at_camera"]["x"]["image_shift_max_px"] < 2.0
    # softer joints only ever lower the first mode
    hz = [s["modes_hz"][0] for s in report["joint_sensitivity"]]
    assert hz == sorted(hz, reverse=True)


def test_stiff_joint_springs_match_merged_joints():
    """K_TRANS with K_ROT_RIGID reproduces the merged (rigid) joints: the springs' "rigid" ends of the ranges are
    rigid."""
    merged = S.sway(None, None)
    springs = S.sway(None, S.K_TRANS)
    assert springs["modes_hz"][0] == pytest.approx(merged["modes_hz"][0], rel=5e-3)
    assert springs["accel_x_px"] == pytest.approx(merged["accel_x_px"], rel=5e-3)


def test_softer_joint_translation_only_lowers_the_first_mode(report):
    """Over the grid, at each rotational level and saddle model, the first mode falls and the 1 m/s^2 shift rises as
    the joints' translational stiffness falls."""
    grid = [r for r in report["joint_grid"] if r["k_trans_n_per_m"] is not None]
    for saddle in S.SADDLES:
        for kr in S.GRID_K_LEVELS:
            rows = sorted((r for r in grid if r["saddle"] == saddle and r["k_rot_nm_per_rad"] == kr),
                          key=lambda r: -r["k_trans_n_per_m"])
            assert [r["k_trans_n_per_m"] for r in rows] == list(S.K_TRANS_LEVELS)
            hz = [r["modes_hz"][0] for r in rows]
            px = [r["accel_x_px"] for r in rows]
            assert hz == sorted(hz, reverse=True) and px == sorted(px), (saddle, kr)


def test_translation_prior_range_reaches_below_the_gusset_estimate(report):
    """The translational PRIOR range runs from K_TRANS down past the gusset-path estimate (bearing and the printed
    keys only add compliance in series)."""
    est = report["joint_translation_estimate"]["k_n_per_m"]
    assert min(S.K_TRANS_LEVELS) < est[0] <= est[1] < S.K_TRANS
    assert report["joint_assumptions"]["k_trans_assumption_n_per_m"] == S.K_TRANS


def test_h1_bar_keeps_every_modelled_stand_within_budget(report):
    h1, grid = report["h1"], report["joint_grid"]
    above = [r for r in grid if r["modes_hz"][0] >= h1["bar_hz"]]
    assert above and all(r["accel_x_px"] <= S.PX_BUDGET for r in above)
    assert any(r["accel_x_px"] > S.PX_BUDGET and r["modes_hz"][0] > h1["bar_hz"] - 1 for r in grid)  # tight to 1 Hz
    assert h1["bar_hz"] < report["rigid_joints"]["modes_hz"][0]
    rng = report["sway_range"]["all"]
    assert rng["first_mode_hz"][0] < h1["bar_hz"] < rng["first_mode_hz"][1]


def test_h1_bar_rule_on_a_toy_grid():
    rows = [{"modes_hz": [20.0], "accel_x_px": 0.4}, {"modes_hz": [12.3], "accel_x_px": 1.2},
            {"modes_hz": [13.1], "accel_x_px": 0.9}, {"modes_hz": [8.0], "accel_x_px": 2.0}]
    h = S.h1_bar(rows, 1.0)
    assert h["bar_hz"] == 13 and h["rows_over_budget"] == 2 and h["worst_px_at_or_above_bar"] == 0.9


def test_h1_bar_rule_when_the_top_over_budget_mode_is_a_whole_number():
    """Review round 3: the bar lies strictly above every over-budget row, also when that row's first mode is a whole
    number of Hz (ceil(10.0) = 10 would count the 10.0 Hz row as at or above the bar)."""
    rows = [{"modes_hz": [10.0], "accel_x_px": 1.2}, {"modes_hz": [11.5], "accel_x_px": 0.8},
            {"modes_hz": [20.0], "accel_x_px": 0.4}]
    h = S.h1_bar(rows, 1.0)
    assert h["bar_hz"] == 11 and h["worst_px_at_or_above_bar"] == 0.8
    assert all(r["accel_x_px"] <= 1.0 for r in rows if r["modes_hz"][0] >= h["bar_hz"])


def _first_mode_with_sensor(k_rot, k_trans, saddle, mass_kg):
    """First mode of one grid model with a point mass added at the camera centre (a sensor on the cradle)."""
    f, info = S.build(k_rot, "pinned", k_trans=k_trans, saddle=saddle)
    if mass_kg:
        f.masses.append(fr.OffsetMass(info["tip"], tuple(G.camera_pose()["centre"]), mass_kg, (0.0, 0.0, 0.0), "sensor"))
    return float(fr.modes(f, 1)[0][0])


def test_h1_sensor_mass_on_the_cradle(report):
    """README H1 measures with the ZED Mini's own IMU, which is inside the modelled camera mass. A sensor added at
    the camera lowers the measured first mode: on the lowest-frequency model at or above the bar, an illustrative
    150 g (a phone; the mass is not cited) reads more than 1 Hz under the bar, and even the rigid-joint stand loses
    over 3 Hz; 5 g costs under 0.1 Hz."""
    bar = report["h1"]["bar_hz"]
    lo = min((r for r in report["joint_grid"] if r["modes_hz"][0] >= bar), key=lambda r: r["modes_hz"][0])
    model = (lo["k_rot_nm_per_rad"], lo["k_trans_n_per_m"], lo["saddle"])
    f0 = _first_mode_with_sensor(*model, 0.0)
    assert f0 == pytest.approx(lo["modes_hz"][0], abs=0.01)
    assert _first_mode_with_sensor(*model, 0.150) < bar - 1.0
    assert f0 - _first_mode_with_sensor(*model, 0.005) < 0.1
    assert _first_mode_with_sensor(None, None, "al2020", 0.150) < report["rigid_joints"]["modes_hz"][0] - 3.0


def test_petg_saddles_are_softer_than_the_aluminium_link():
    al, pe, pair = (S.sway(None, None, s) for s in ("al2020", "petg", "petg_pair"))
    assert pe["modes_hz"][0] < pair["modes_hz"][0] <= al["modes_hz"][0]
    assert pe["force_x_px"] > al["force_x_px"]


def test_boom_statics_balance():
    b = S.boom_statics()
    assert b["front_rail_n"] + b["back_rail_n"] == pytest.approx(b["boom_and_camera_end_n"], abs=0.02)
    # the camera end overhangs the front rail, so the back saddles hold the boom down
    assert b["back_saddles_in_tension"] and b["back_rail_n"] < 0 < b["back_end_weight_for_zero_tension_kg"]


def test_stand_mass_matches_members():
    f, _ = S.build(None)
    metal = sum(m.length * (S.S2040 if m.profile == "2040" else S.S2020).mass_per_m for m in G.members())
    assert f.structural_mass_kg() == pytest.approx(metal, rel=0.03)  # the short saddle links add about 1 %


# ---------------------------------------------------------------------------
# Kinematic mount
# ---------------------------------------------------------------------------


def test_coupling_is_exactly_constrained():
    c = M.check_constraint()
    assert c["rank"] == 6 and c["exact_constraint"]
    assert c["condition"] < 200


def test_vee_normals_at_45_degrees_and_axes_to_incentre():
    lay = M.layout()
    for n in lay["normals"]:
        assert abs(n[2]) == pytest.approx(math.cos(math.radians(P.VEE_HALF_ANGLE_DEG)), abs=1e-9)
    for b, ax in zip(lay["balls"], lay["axes"]):
        to_c = lay["incentre"][:2] - b[:2]
        to_c /= np.linalg.norm(to_c)
        assert abs(float(np.dot(to_c, ax[:2]))) == pytest.approx(1.0, abs=1e-9)


def test_hertz_matches_closed_form():
    h = M.hertz_ball_ball(2.0)
    R = P.BALL_D / 4
    Es = P.STEEL_E_PA / (2 * (1 - P.STEEL_POISSON**2))
    a = (3 * 2.0 * R / (4 * Es)) ** (1 / 3)
    assert h["contact_radius_m"] == pytest.approx(a, rel=1e-9)
    assert h["approach_m"] == pytest.approx(a * a / R, rel=1e-9)


def test_stack_leaves_clearance_between_cradle_and_adapter():
    st = G.stack()
    assert st["gap_ball_to_adapter"] > 0.0005
    assert st["gap_pair_to_cradle"] > 0.001
    r = K.mount_report()
    assert r["pair_ball_wall_mm"] >= 2.0
    assert r["magnet_pocket_above_pairs_mm"] >= P.MAGNET_T * 1000


def test_m2_thread_within_datasheet_limit():
    assert 1.5 <= K.m2_engagement_mm() <= 2.3


# ---------------------------------------------------------------------------
# Geometry, clearance, placeholder
# ---------------------------------------------------------------------------


def test_every_box_clear_of_both_arm_envelopes_with_margin():
    e = C.envelope_check()
    assert e["all_clear"] and e["worst_slack_beyond_margin_m"] > 0
    assert e["margin_m"] == pytest.approx(0.03)


def test_envelope_check_catches_a_box_inside_the_reach():
    env = P.camera()["platform_keepout"]["arm_envelope"]
    arm = C._arms()["left"]
    b = G.aabb("probe", (arm[0] + 0.1, arm[1], 0.1), (arm[0] + 0.12, arm[1] + 0.02, 0.12))
    assert not C.envelope_check([b])["all_clear"]
    high = G.aabb("probe_high", (arm[0], arm[1], env["height_bound_m"] + 0.05), (arm[0] + 0.02, arm[1] + 0.02, 0.9))
    assert C.envelope_check([high])["all_clear"]


def test_aabb_orders_its_corners():
    """aabb() takes two opposite corners in any order and returns a box with positive half-sizes."""
    a = G.aabb("fwd", (0.0, 0.0, 0.0), (0.2, 0.1, 0.04))
    b = G.aabb("swapped", (0.2, 0.0, 0.04), (0.0, 0.1, 0.0))
    assert b.centre == pytest.approx(a.centre) and b.half == pytest.approx(a.half)
    assert min(b.half) > 0


def test_every_stand_box_has_positive_half_sizes():
    """Every box of the stand (members, gussets, printed parts, camera, plug allowances, cable route) is a real box:
    a negative half-size breaks MuJoCo, Box.grid and motions.platform_distance."""
    bad = [(b.name, b.half) for b in G.all_boxes() if min(b.half) <= 0]
    assert not bad, bad


def test_stand_boxes_file_compiles_as_mujoco_boxes():
    """results/stand_boxes.json, the stand as a drop-in box set: every half-size > 0 and MuJoCo compiles every box."""
    import json

    import mujoco

    path = STAND_DIR / "results" / "stand_boxes.json"
    boxes = json.loads(path.read_text())["boxes"]
    assert len(boxes) == len(G.all_boxes())
    assert all(min(b["half_size_m"]) > 0 for b in boxes), [b["name"] for b in boxes if min(b["half_size_m"]) <= 0]
    geoms = []
    for b in boxes:
        R = np.asarray(b["R_world_from_box"], float)
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, R.reshape(-1))
        geoms.append(f'<geom name="{b["name"]}" type="box" size="{" ".join(map(str, b["half_size_m"]))}" '
                     f'pos="{" ".join(map(str, b["centre_m"]))}" quat="{" ".join(map(str, q))}"/>')
    model = mujoco.MjModel.from_xml_string(f"<mujoco><worldbody>{''.join(geoms)}</worldbody></mujoco>")
    assert model.ngeom == len(boxes)


CLAMP_HALF_X, CLAMP_TOP_Z = 0.060, 0.100  # a clamp body: 60 mm either side of the rail's centre, 100 mm tall


def _side_rail_clamp_zone(wall: str) -> tuple[float, float]:
    """The free length of a side wall's base rail (y, m): between its two bottom gussets, which cover the rail's outer
    face at the front and back posts (the back one also the diagonal's foot)."""
    bottoms = [g.box().corners()[:, 1] for g in G.gussets() if g.wall == wall and g.name.endswith("_bottom")]
    assert len(bottoms) == 2
    front, back = sorted(bottoms, key=lambda c: c.min())
    return float(front.max()), float(back.min())


def _clamp_box(wall: str, y0: float, y1: float) -> G.Box:
    x = P.X_POST if wall == "R" else -P.X_POST
    return G.aabb(f"clamp_{wall}", (x - CLAMP_HALF_X, y0, 0.0), (x + CLAMP_HALF_X, y1, CLAMP_TOP_Z))


@pytest.mark.parametrize("wall", ["L", "R"])
def test_base_clamps_go_between_the_side_rails_bottom_gussets(wall):
    """Review round 4 (where the two base clamps go; they are not among the stand's 50 clearance boxes). Each side
    rail is free between its two bottom gussets (y 0.65-0.765 m). A clamp body there (60 mm either side of the rail,
    100 mm tall) enters no stand box but its own rail and stays outside both arms' guaranteed envelope by the 30 mm
    margin plus more than 90 mm. At the rails' front ends (in front of the front gussets, to y = 0.51 m) it would come
    inside the margin."""
    y0, y1 = _side_rail_clamp_zone(wall)
    assert (y0, y1) == pytest.approx((0.65, 0.765), abs=1e-6)
    box = _clamp_box(wall, y0 + 0.001, y1 - 0.001)
    pts = box.grid(0.005)
    hits = [b.name for b in G.all_boxes() if b.name != f"rail_base_{wall}" and b.contains(pts).any()]
    assert not hits, hits
    e = C.envelope_check([box])
    assert e["all_clear"] and e["worst_slack_beyond_margin_m"] > 0.090, e["worst_slack_beyond_margin_m"]
    front = _clamp_box(wall, P.Y_RAIL[0] - CLAMP_HALF_X, y0)
    assert not C.envelope_check([front])["all_clear"]


def test_only_the_usb_plugs_leave_the_placeholder():
    f = C.placeholder_fit()
    assert {o["box"] for o in f["outside"]} <= {"usb_plug_left", "usb_plug_right"}


def test_stock_lengths_fit():
    for m in G.members():
        stock = P.STOCK[m.stock][0]
        assert m.length <= stock + 1e-9, m.name


def test_fastener_counts_consistent():
    c = D.fastener_counts()
    assert c["M3 nuts"] == c["M3x10"] + c["M3x12"] + c["M3x16"]
    assert c["slot_keys"] == c["M3x10"] + c["M3x12"]


# ---------------------------------------------------------------------------
# CAD: printability and the cut list (builds every part once)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def printed():
    from stand import parts as PT

    return PT.printed_parts()


def test_every_printed_part_prints_without_supports(printed):
    pr = K.printability(printed)
    bad = [r for r in pr["rows"] if not r["ok"]]
    assert not bad, bad
    assert pr["largest_min_square_bed_mm"] <= 200.0


def test_overhang_detector_flags_a_roof():
    tri = np.array([[[0, 0, 5.0], [0, 1, 5.0], [1, 0, 5.0]]])  # normal -z, above the bed
    assert K.overhangs(tri).all()
    tri_bed = tri.copy()
    tri_bed[:, :, 2] = 0.0
    assert not K.overhangs(tri_bed).any()


def test_print_transform_puts_parts_on_the_bed(printed):
    from stand import parts as PT

    for p in printed[-4:]:
        bb = PT.to_print(p).bounding_box()
        assert bb.min.Z == pytest.approx(0.0, abs=1e-6)
        up = PT.print_transform(p)[:3, :3] @ np.asarray(p.print_up, float)
        assert up == pytest.approx([0, 0, 1], abs=1e-9)


# The M3 nuts in the printed pockets (review round 3: the pockets are sized for the nut the BOM buys)


def _nut(af_mm: float, t_mm: float, turn_deg: float = 0.0):
    """A hexagonal nut (across flats af_mm, t_mm thick) from z = 0 up, in hex_prism's orientation (flats facing
    +-x) turned by turn_deg about z (mm)."""
    from build123d import Rot

    from stand import parts as PT

    return Rot(0, 0, turn_deg) * PT.hex_prism((0, 0, 0), (0, 0, 1), af_mm, t_mm)


def _overlap_mm3(a, b) -> float:
    common = a & b
    return float(sum(s.volume for s in common.solids())) if common is not None else 0.0


def test_slot_key_pocket_holds_the_bought_nut():
    """The bought nut drops into the key's pocket without touching it, cannot turn in it (a 30 deg turn puts its
    corners into the walls), and a nut 0.5 mm wider across flats (the M3 set's '6mm diameter' read as across flats)
    would not fit."""
    from stand import parts as PT

    key = PT.key_local()
    af, t = P.M3_NUT_AF_MM, P.M3_NUT_T_MM
    assert _overlap_mm3(key, _nut(af, t)) < 1e-6
    assert _overlap_mm3(key, _nut(af, t, 30.0)) > 0.1
    assert _overlap_mm3(key, _nut(af + 0.5, t)) > 0.1
    assert P.KEY_NUT_POCKET_DEPTH_MM > t


@pytest.mark.parametrize("side", ["left", "right"])
def test_cheek_nut_slots_hold_the_bought_nut(side):
    """Each cheek nut slot takes the bought nut slid in from the outer face, flats to the slot walls, with its
    centre on the plate screw's axis and resting on the slot floor, without touching the cheek; turned 30 deg it
    jams (cannot turn)."""
    from build123d import Pos

    from stand import parts as PT

    cheek = PT.cheek_part(side).solid
    af, t = P.M3_NUT_AF_MM, P.M3_NUT_T_MM
    seats = PT.cheek_nut_seats(side)
    assert len(seats) == 2
    for x, y, z_floor in seats:
        at = Pos(x * 1000, y * 1000, z_floor * 1000 + 0.01)
        assert _overlap_mm3(cheek, at * _nut(af, t, 30.0)) < 1e-6, (side, x, y)
        assert _overlap_mm3(cheek, at * _nut(af, t, 0.0)) > 0.1, (side, x, y)


def test_diagonal_cuts_fit_their_stock():
    from stand import parts as PT

    bought = PT.bought_solids()
    sys.path.insert(0, str(STAND_DIR))
    import build  # noqa: E402

    cuts = build.cut_list(bought)
    assert all(c["fits"] for c in cuts), [c for c in cuts if not c["fits"]]


# ---------------------------------------------------------------------------
# BOM
# ---------------------------------------------------------------------------


def test_bom_rows_complete():
    path = STAND_DIR / "bom.csv"
    if not path.exists():
        pytest.skip("bom.csv is written by build.py")
    rows = list(csv.DictReader(path.open()))
    for r in rows:
        if r["kind"] == "bought" and r["price"]:
            assert r["link"].startswith("https://") and r["vendor"] and r["fetched"], r["item"]
        if r["kind"].startswith("bought") and not r["price"]:
            assert "UNVERIFIED" in r["vendor"] + r["notes"], r["item"]
    assert K.bom_check(path)["priced_rows_missing_link_vendor_or_date"] == []


def _bom_rows_from_parts():
    """build.bom_rows() on the committed results/parts.json (no CAD export), as dicts keyed by the BOM header."""
    import json

    import build  # noqa: E402

    info = json.loads((STAND_DIR / "results" / "parts.json").read_text())
    return [dict(zip(build.BOM_HEADER, r)) for r in build.bom_rows(info)]


def test_bom_notes_every_back_ordered_part():
    """A bought row whose fetched vendor page said back order (the SOURCES values in params.py) says so in its
    notes, as the extrusion rows do (review round 2: the M3 set and the magnets were back-ordered too)."""
    by_url = {s["url"]: s for s in P.SOURCES.values() if "url" in s}
    back = [r for r in _bom_rows_from_parts() if r["link"] in by_url and "back order" in by_url[r["link"]]["values"]]
    assert {r["part_no"] for r in back} >= {"EXT-007", "EXT-104", "KIT-055", "MAG-001"}
    for r in back:
        assert "back order on the fetch date" in r["notes"], r["item"]


def test_bom_m3_note_states_the_spares():
    """The M3 sets come 20 screws of each length per set: the row says how many of the limiting length are left
    over (review round 2: four sets give exactly the 80 M3x10 the gussets take)."""
    row = next(r for r in _bom_rows_from_parts() if r["part_no"] == "KIT-055")
    fc = D.fastener_counts()
    spare = 20 * row["qty"] - fc["M3x10"]
    assert spare >= 0
    assert f"leaves {spare} spare M3x10" in row["notes"]


SALE_RE = re.compile(r"Original price was: \$(\d+\.\d{2})")
SALE_UNTIL_RE = re.compile(r"sale price valid through (\d{4}-\d{2}-\d{2})")


def test_bom_notes_every_sale_price():
    """Review round 4: a bought row whose fetched vendor page showed a sale price (WooCommerce's 'Original price
    was: $X', recorded in its SOURCES values in params.py) says so in its notes, with the regular price, its cost at
    that price and the date the page's offer data give for the sale's end. Five rows were on sale on the fetch date,
    not only the nut packs; the other priced rows say nothing of a sale."""
    by_url = {s["url"]: s for s in P.SOURCES.values() if "url" in s}
    rows = [r for r in _bom_rows_from_parts() if r["link"] in by_url and r["price"] not in ("", 0)]
    sale = {r["part_no"]: (r, SALE_RE.search(by_url[r["link"]]["values"])) for r in rows}
    on_sale = {k for k, (_, m) in sale.items() if m}
    assert on_sale == {"EXT-006", "EXT-005", "KIT-055", "KIT-051", "OTH-041"}
    for k, (r, m) in sale.items():
        if not m:
            assert "sale" not in r["notes"], r["item"]
            continue
        regular = float(m.group(1))
        assert regular > r["price"], r["item"]
        assert "sale price on the fetch date" in r["notes"], r["item"]
        assert f"regular CAD {regular:.2f}" in r["notes"], r["item"]
        if r["qty"] > 1:
            assert f"{r['qty'] * regular:.2f} for {r['qty']}" in r["notes"], r["item"]
        until = SALE_UNTIL_RE.search(by_url[r["link"]]["values"])
        assert until, r["item"]
        assert f"until {until.group(1)}" in r["notes"], r["item"]


def test_bom_prices_match_their_sources():
    """Every priced BC Robotics row's price is the first 'CAD x' of its fetched page's SOURCES values."""
    by_url = {s["url"]: s for s in P.SOURCES.values() if "url" in s}
    for r in _bom_rows_from_parts():
        if r["vendor"] == "BC Robotics":
            m = re.match(r"CAD (\d+\.\d{2})", by_url[r["link"]]["values"])
            assert m and float(m.group(1)) == pytest.approx(r["price"]), r["item"]


def test_bom_total_at_regular_prices():
    """Review round 4: the priced total at the fetched prices is the registered CAD 281.50 (results/checks.json);
    at the five sale rows' regular prices it is CAD 311.40 (281.50 + 13.80 + 6.60 + 3.60 + 0.20 + 5.70), the number
    the README and decision 032 state."""
    import json

    import build  # noqa: E402

    totals = build.bom_totals(_bom_rows_from_parts())
    checks = json.loads((STAND_DIR / "results" / "checks.json").read_text())
    assert totals["fetched_cad"] == pytest.approx(checks["bom"]["total_priced_cad"]) == pytest.approx(281.50)
    assert totals["regular_cad"] == pytest.approx(311.40)


def _nut_page():
    """The nut the pockets are sized for: its vendor page (SOURCES), the page's diameter and thickness, pack size."""
    src = P.SOURCES[P.M3_NUT_SOURCE]
    m = re.search(r"(\d+(?:\.\d+)?)\s*mm in diameter and (\d+(?:\.\d+)?)\s*mm thick", src["values"])
    n = re.search(r"(\d+) x M3 nut", src["values"])
    assert m and n, src["values"]
    return src, float(m.group(1)), float(m.group(2)), int(n.group(1))


def test_pocket_nut_is_a_nut_the_bom_buys():
    """Review round 3: the pockets' nut (M3_NUT_AF_MM, M3_NUT_T_MM) is the nut of a BOM row, quoted from that row's
    fetched page, and the row buys enough of them for every pocket (slot keys and cheek slots)."""
    src, af, t, per_pack = _nut_page()
    assert (P.M3_NUT_AF_MM, P.M3_NUT_T_MM) == (af, t)
    assert src["url"].startswith("https://") and src["fetched"] and len(src["sha256"]) == 64
    rows = _bom_rows_from_parts()
    nut_rows = [r for r in rows if r["link"] == src["url"]]
    assert len(nut_rows) == 1
    need = D.fastener_counts()["M3 nuts"]
    assert need == D.fastener_counts()["slot_keys"] + len(D.adapter()["plate_screws"])
    assert nut_rows[0]["qty"] * per_pack >= need
    assert f"{need} nuts" in nut_rows[0]["notes"]
    set_row = next(r for r in rows if r["part_no"] == "KIT-055")
    assert "not used in the printed pockets" in set_row["notes"]


def test_bom_csv_matches_its_generator():
    """The committed bom.csv is what build.bom_rows() writes from results/parts.json."""
    import io

    import build  # noqa: E402

    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(build.BOM_HEADER)
    w.writerows([[r[k] for k in build.BOM_HEADER] for r in _bom_rows_from_parts()])
    assert (STAND_DIR / "bom.csv").read_text() == buf.getvalue()


def test_screening_ranks_the_tower_stiffest():
    rows = {r["shape"]: r for r in S.screening()}
    tower = rows["braced tower (design)"]
    for k in ("post", "portal"):
        assert tower["modes_hz"][0] > 3 * rows[k]["modes_hz"][0]
        assert tower["force_x_px"] < rows[k]["force_x_px"] / 5


def test_screening_tower_beats_a_4040_post_at_equal_joints():
    """Decision 032's screening: a single 4040 post (decision 008 reserved a 60 mm post section) is stiffer than
    the 2020 post, but the braced tower keeps a higher first mode and a smaller sideways image shift than it, both
    with rigid joints and with the same rotational joint springs (the post's foot, every joint of the tower)."""
    rows = {r["shape"]: r for r in S.screening()}
    assert rows["post4040"]["modes_hz"][0] > rows["post"]["modes_hz"][0]
    for suffix_post, suffix_tower in (("", ""), (", foot joint 1000 Nm/rad", ", joints 1000 Nm/rad"),
                                      (", foot joint 100 Nm/rad", ", joints 100 Nm/rad")):
        post, tower = rows["post4040" + suffix_post], rows["braced tower (design)" + suffix_tower]
        assert tower["modes_hz"][0] > 2 * post["modes_hz"][0]
        assert tower["force_x_px"] < post["force_x_px"] and tower["accel_x_px"] < post["accel_x_px"]
