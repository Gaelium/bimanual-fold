"""The camera stand of decision 032 (hardware/camera-platform): the frame FE against closed forms, the kinematic
mount, the geometry (stock lengths, envelope clearance, placeholder fit), the printed parts' printability and the
BOM. The CAD tests build every part once (about 3 s)."""

from __future__ import annotations

import csv
import math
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


def test_screening_ranks_the_tower_stiffest():
    rows = {r["shape"]: r for r in S.screening()}
    tower = rows["braced tower (design)"]
    for k in ("post", "portal"):
        assert tower["modes_hz"][0] > 3 * rows[k]["modes_hz"][0]
        assert tower["force_x_px"] < rows[k]["force_x_px"] / 5
