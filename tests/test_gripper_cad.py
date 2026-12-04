"""Cloth gripper CAD (decision 031): every part is one valid solid, exports match, screws sit in material,
nothing collides over the stroke."""

from __future__ import annotations

import math

import pytest

from hardware.gripper import checks as C
from hardware.gripper.cad import params as P
from hardware.gripper.cad import parts as G
from hardware.gripper.cad import upstream
from tools import arm_model as am

build123d = pytest.importorskip("build123d")


@pytest.mark.parametrize("name", [p.name for p in G.PARTS])
def test_every_part_is_one_valid_solid_and_its_stl_matches(name: str) -> None:
    shape = G.built(name)
    assert shape.is_valid
    assert len(shape.solids()) == 1
    stl_cm3 = am.mesh_mass_properties(C.tris_mm(name) / 1000.0).volume_m3 * 1e6
    assert stl_cm3 == pytest.approx(shape.volume / 1000.0, rel=0.01)


def test_deck_screw_pilots_are_surrounded_by_material() -> None:
    """A 1.5 mm ring of body material around every pilot, over the whole pilot depth (M3 machine screws thread-forming into it)."""
    from build123d import Cylinder, Pos

    base = upstream.base()
    for x, y in upstream.DECK_SCREWS_XY:
        z = P.BASE_CUT_Z - upstream.PILOT_DEPTH / 2
        ring = Pos(x, y, z) * Cylinder(upstream.PILOT_D / 2 + 1.5, upstream.PILOT_DEPTH) - Pos(x, y, z) * Cylinder(
            upstream.PILOT_D / 2 + 0.01, upstream.PILOT_DEPTH + 1)
        assert (ring & base).volume == pytest.approx(ring.volume, rel=0.02)


def test_rack_pitch_line_is_one_pitch_radius_from_the_servo_axis() -> None:
    _, pitch_z, _ = G.rack_z()
    assert pitch_z - P.SERVO_AXIS_Z == pytest.approx(P.R_PITCH, abs=1e-9)
    assert P.R_PITCH == pytest.approx(P.GEAR_MODULE * P.PINION_TEETH / 2)


def test_no_part_overlaps_another_over_the_stroke() -> None:
    res = C.interference(gaps=(0.0, 24.0, P.APERTURE))
    assert res["pass"], res["worst"]


def test_aperture_and_closing_meet_r2_and_r7() -> None:
    assert P.APERTURE >= 45.0  # R2
    assert C.c3_pads()["pad_gap_at_gap0_mm"] <= 1.2  # R7: closes to <= 1.2 mm (here 0 at the pads)
    assert P.UPPER_PAD_PROUD <= 1.2  # the bare tips stay within R7 too


def test_print_orientation_is_a_right_angle_rotation() -> None:
    import numpy as np

    for sp in G.PARTS:
        r = C.print_rotation(sp.name)
        assert np.allclose(r @ r.T, np.eye(3), atol=1e-9)
        assert np.allclose(np.abs(r).sum(0), 1.0, atol=1e-9), sp.name  # axis-aligned


def test_wedge_closes_on_the_tip_plane() -> None:
    lo = C.tris_mm("lower_finger").reshape(-1, 3)
    up = C.tris_mm("upper_finger").reshape(-1, 3)
    assert lo[:, 2].max() == pytest.approx(P.TIP_Z, abs=1e-6)
    assert up[:, 2].max() == pytest.approx(P.TIP_Z, abs=1e-6)
    assert lo[:, 0].max() == pytest.approx(P.GRIP_X, abs=1e-6)  # nothing of the lower finger crosses the grip plane
    assert math.isclose(P.WEDGE_ANGLE_DEG, 12.0)


def test_nothing_overlaps_at_the_closing_command() -> None:
    """At the 4 mm closing command past pad contact the carriage, pinion and the upper finger's root block move on
    while the pads stay at gap 0 (review of PR #21)."""
    res = C.interference_closing()
    assert res["root_volume_mm3"] > 100.0  # the clip kept the root block
    assert res["pass"], res["worst"]


def test_step_header_time_stamp_is_fixed() -> None:
    """Rebuilds reproduce the committed STEP bytes: the export's wall-clock FILE_NAME stamp is replaced (review of
    PR #21)."""
    from hardware.gripper.cad import export as E

    head = "HEADER;\nFILE_NAME('Open CASCADE Shape Model','2031-01-02T03:04:05',('Author'),(\n"
    assert E.normalize_step_header(head) == head.replace("2031-01-02T03:04:05", E.STEP_TIMESTAMP)
    for p in sorted(E.STEP_DIR.glob("*.step")):
        assert f"FILE_NAME('Open CASCADE Shape Model','{E.STEP_TIMESTAMP}'" in p.read_bytes().decode("latin-1")[:400], p.name
