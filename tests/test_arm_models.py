"""The rig's left and right AM-ARM200 models (decisions 002 and 003)."""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

from tools import arm_model, build_arm_models, check_arm_pair, servo_shells
from tools.arm_model import JOINTS, LINKS, SIDES

# CAD-exported link masses (kg), from robot-sim public/models/am-arm200/am-arm200.urdf at
# 00447662. Decision 003 keeps them as labelled priors and adds the servo-mass shortfall.
CAD_MASSES = {
    "Base": 0.319875297446951,
    "Rotation_Pitch": 0.170357879655966,
    "Upper_Arm": 0.263860498133606,
    "Lower_Arm": 0.270063821451467,
    "Wrist_Pitch_Roll": 0.0304496388845638,
    "wrist_yaw": 0.114211005073855,
    "Fixed_Jaw": 0.0743538332299295,
    "Moving_Jaw": 0.0281637846719423,
}
CAMERA_PRIOR_KG = 0.030
PHANTOM_CAMERA_KG = 1.27133656756438
# Links that hold servo cases in the CAD, with the servo models and the joints they drive
# (decision 003, models/servo-shells.txt).
SERVO_LINKS = {
    "Base": [("STS3095", "shoulder_pan")],
    "Rotation_Pitch": [("STS3095", "shoulder_lift")],
    "Upper_Arm": [("STS3095", "elbow_flex")],
    "Lower_Arm": [("STS3215", "wrist_flex")],
    "wrist_yaw": [("STS3215", "wrist_yaw_joint"), ("STS3215", "wrist_roll"), ("STS3215", "gripper")],
}


def _links(side: str) -> dict[str, ET.Element]:
    root = ET.parse(arm_model.urdf_path(side)).getroot()
    return {el.get("name"): el for el in root.findall("link")}


def _mass(link: ET.Element) -> float:
    return float(link.find("inertial/mass").get("value"))


def test_mujoco_is_the_pinned_version() -> None:
    assert mujoco.mj_versionString() == "3.7.0"


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("collision", ["box", "hull"])
def test_urdf_compiles_natively(side: str, collision: str) -> None:
    m = arm_model.compile_arm(side, collision)
    assert (m.nq, m.nv, m.njnt) == (7, 7, 7)
    assert m.nbody == 8  # world (+ fused base) + 7 moving bodies; camera fused into Fixed_Jaw
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    assert np.all(np.isfinite(d.xpos))


@pytest.mark.parametrize("side", SIDES)
def test_names_carry_the_side_prefix(side: str) -> None:
    other = "right" if side == "left" else "left"
    root = ET.parse(arm_model.urdf_path(side)).getroot()
    assert root.get("name") == f"am-arm200-{side}"
    names = [el.get("name") for el in root if el.tag in ("link", "joint")]
    assert len(names) == len(LINKS) + len(JOINTS) + 1  # + the fixed camera joint
    assert all(n.startswith(f"{side}_") for n in names)
    refs = [el.get("link") for el in root.iter() if el.tag in ("parent", "child")]
    assert refs and all(r.startswith(f"{side}_") for r in refs)
    meshes = [el.get("filename") for el in root.iter("mesh")]
    assert meshes and all(re.search(rf"/{side}_[A-Za-z_]+\.STL$", f) for f in meshes)
    for f in meshes:
        assert (arm_model.asset_dir(side) / f.split("/")[-1]).is_file()
    body_text = re.sub(r"<!--[\s\S]*?-->", "", arm_model.urdf_path(side).read_text())
    assert other not in body_text
    assets = sorted(p.name for p in arm_model.asset_dir(side).iterdir())
    assert assets == sorted(f"{side}_{link}.STL" for link in LINKS)
    m = arm_model.compile_arm(side)
    for i in range(m.njnt):
        assert mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) == f"{side}_{JOINTS[i]}"
    for i in range(1, m.nbody):
        assert mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i).startswith(f"{side}_")


def test_right_meshes_are_byte_copies_of_left() -> None:
    for link in LINKS:
        a = (arm_model.asset_dir("left") / f"left_{link}.STL").read_bytes()
        b = (arm_model.asset_dir("right") / f"right_{link}.STL").read_bytes()
        assert a == b, link


def test_joint_axes_and_signs_match_joint_by_joint() -> None:
    ml, mr = arm_model.compile_arm("left"), arm_model.compile_arm("right")
    for i, name in enumerate(JOINTS):
        assert np.array_equal(ml.jnt_axis[i], mr.jnt_axis[i]), name
        assert np.array_equal(ml.jnt_pos[i], mr.jnt_pos[i]), name
        b = ml.jnt_bodyid[i]
        assert np.array_equal(ml.body_pos[b], mr.body_pos[b]), name
        assert np.array_equal(ml.body_quat[b], mr.body_quat[b]), name
    import json

    pl = json.loads(arm_model.profile_path("left").read_text())
    pr = json.loads(arm_model.profile_path("right").read_text())
    for jl, jr, name in zip(pl["joints"], pr["joints"], JOINTS):
        assert jl["jointName"] == f"left_{name}" and jr["jointName"] == f"right_{name}"
        assert jl["sign"] == jr["sign"], name
        assert jl["servoId"] == jr["servoId"], name


def test_joint_check_report_passes_and_is_current() -> None:
    text, ok = check_arm_pair.report()
    assert ok
    assert "DIFFERENT" not in text
    assert check_arm_pair.REPORT_PATH.read_text() == text, "re-run python -m tools.check_arm_pair --write"


@pytest.mark.parametrize("side", SIDES)
def test_masses_are_as_documented(side: str) -> None:
    links = _links(side)
    add = servo_shells.link_additions()
    assert set(add) == set(SERVO_LINKS)
    for link, mass in CAD_MASSES.items():
        expected = mass + (add[link][0] if link in add else 0.0)
        assert _mass(links[f"{side}_{link}"]) == pytest.approx(expected, rel=1e-8), link
    cam = links[f"{side}_camera"]
    assert _mass(cam) == CAMERA_PRIOR_KG == build_arm_models.CAMERA_MASS_PRIOR_KG
    # Camera prior sits at the camera mesh's centroid (uniform density).
    mp = arm_model.mesh_mass_properties(
        arm_model.stl_triangles((arm_model.asset_dir(side) / f"{side}_camera.STL").read_bytes())
    )
    com = np.array([float(x) for x in cam.find("inertial/origin").get("xyz").split()])
    assert np.allclose(com, mp.com, atol=1e-9)
    # Compiled: base fused into world; the 30 g camera fused into Fixed_Jaw (no servo there).
    m = arm_model.compile_arm(side)
    fj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_Fixed_Jaw")
    assert m.body_mass[fj] == pytest.approx(CAD_MASSES["Fixed_Jaw"] + CAMERA_PRIOR_KG, abs=1e-12)
    added_moving = sum(v[0] for k, v in add.items() if k != "Base")
    moving = sum(v for k, v in CAD_MASSES.items() if k != "Base") + CAMERA_PRIOR_KG + added_moving
    assert m.body_subtreemass[1] == pytest.approx(moving, rel=1e-8)
    # Datasheet servo masses (models/servos.json): 2 x 194.5 g + 4 x 55 g on the moving links,
    # minus the case shells' CAD volume at 1 g/cm^3 (2 x 29.2 + 4 x 8.7 cm^3).
    assert added_moving == pytest.approx(0.5158, abs=2e-4)


def test_servo_cases_in_the_cad_are_found_and_drive_their_joints() -> None:
    servos = servo_shells.find_servos()
    found: dict[str, list] = {}
    for s_ in servos:
        found.setdefault(s_.link, []).append((s_.model, s_.joint))
        assert s_.joint_distance_mm < 0.1 and s_.joint_angle_deg < 0.1, (s_.link, s_.joint)
    assert {k: sorted(v) for k, v in found.items()} == {k: sorted(v) for k, v in SERVO_LINKS.items()}
    models = json.loads((arm_model.MODELS_DIR / "servos.json").read_text())["joint_servo_models"]
    assert {s_.joint: s_.model for s_ in servos} == {j: models[j] for j in JOINTS}
    # Case shells at 1 g/cm^3: one 29.2 cm^3 shell per STS3095, three shells of 8.7 cm^3 in all per STS3215.
    for s_ in servos:
        n, vol = (1, 29.2) if s_.model == "STS3095" else (3, 8.7)
        assert len(s_.case_parts) == n and s_.case_volume_m3 * 1e6 == pytest.approx(vol, abs=0.2)
    # Every servo sits on a body of the joint it drives, except the gripper servo, which the CAD
    # export put in wrist_yaw although its shaft is the gripper axis (it rides on Fixed_Jaw).
    assert [(s_.link, s_.joint) for s_ in servos if not s_.on_joint_body] == [("wrist_yaw", "gripper")]


def test_servo_shell_report_is_current() -> None:
    assert servo_shells.REPORT_PATH.read_text() == servo_shells.report(), "re-run python -m tools.servo_shells --write"


def test_cad_link_mass_is_at_most_the_mesh_volume() -> None:
    """Decision 003 evidence: CAD mass = mesh volume x 1 g/cm^3 for the links without servos; the
    servo links weigh 3.5-40.5 g less than their mesh volume, so the CAD counts the servos at most
    at their case-shell volume (the shortfall estimate is a lower bound by that much)."""
    gap_g = {}
    for link, mass in CAD_MASSES.items():
        tris = arm_model.stl_triangles((arm_model.asset_dir("left") / f"left_{link}.STL").read_bytes())
        gap_g[link] = arm_model.mesh_mass_properties(tris).volume_m3 * 1e6 - mass * 1000
    for link in ("Wrist_Pitch_Roll", "Fixed_Jaw", "Moving_Jaw"):
        assert abs(gap_g[link]) < 0.15, link
    for link in ("Base", "Rotation_Pitch", "Upper_Arm"):
        assert gap_g[link] == pytest.approx(18.3, abs=0.25), link
    assert gap_g["Lower_Arm"] == pytest.approx(3.5, abs=0.1)
    assert gap_g["wrist_yaw"] == pytest.approx(40.5, abs=0.1)


def test_phantom_camera_mass_equals_the_rest_of_the_arm() -> None:
    """Decision 003 evidence: the exported camera mass is the whole arm's mass (not a camera)."""
    assert sum(CAD_MASSES.values()) == pytest.approx(PHANTOM_CAMERA_KG, abs=1e-5)


def test_phantom_camera_com_and_inertia_equal_the_rest_of_the_arm(robot_sim_dir) -> None:
    """Decision 003 evidence: the exported camera inertial is the whole arm's mass properties.

    Mass, CoM and inertia of the bundled camera link equal those of the other eight links
    (bundled CAD inertials) posed at q = 0, in a compile that keeps every link a body.
    """
    src = build_arm_models.read_sources()["am-arm200.urdf"].decode()
    bounds = {n: arm_model.stl_bounds(b) for n, b in arm_model.read_assets("left").items()}
    xml = arm_model.simulo_box_urdf(src, bounds).replace(
        '<compiler balanceinertia="true"/>', '<compiler balanceinertia="true" fusestatic="false"/>'
    )
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    root = ET.fromstring(src.split("?>", 1)[1])
    parts, cam = [], None
    for el in root.findall("link"):
        name = el.get("name")
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
        r, t = (np.eye(3), np.zeros(3)) if bid < 0 else (d.xmat[bid].reshape(3, 3), d.xpos[bid])
        mass, com, inertia = build_arm_models._inertial_values(ET.tostring(el.find("inertial"), encoding="unicode"))
        part = (mass, r @ com + t, r @ inertia @ r.T)
        if name == "left_camera":
            assert bid > 0  # not fused
            cam = part
        else:
            parts.append(part)
    assert cam is not None
    mass, com, inertia = arm_model.combine_inertials(parts)
    assert cam[0] == pytest.approx(mass, abs=1e-5)
    assert np.linalg.norm(cam[1] - com) * 1000 <= 0.01  # mm
    ratio = np.diag(cam[2]) / np.diag(inertia)
    assert np.all(np.abs(ratio - 1) <= 0.03), ratio


def test_build_matches_robot_sim_source(robot_sim_dir) -> None:
    sources = build_arm_models.read_sources()
    assert build_arm_models.check(sources) == []
    # Everything but the documented edits equals the bundled URDF.
    src = sources["am-arm200.urdf"].decode()
    rig = arm_model.urdf_path("left").read_text()

    def canon(el: ET.Element) -> tuple:
        return (el.tag, tuple(sorted(el.attrib.items())), tuple(canon(c) for c in el))

    src_root = ET.fromstring(src.split("?>", 1)[1])
    src_links = {el.get("name"): el for el in src_root.findall("link")}
    rig_root = ET.parse(arm_model.urdf_path("left")).getroot()
    for name, el in _links("left").items():
        if name == "left_camera" or name[len("left_"):] in SERVO_LINKS:
            # Decision 003 replaces these inertials; geometry is unchanged.
            assert canon(el.find("visual")) == canon(src_links[name].find("visual"))
            assert canon(el.find("collision")) == canon(src_links[name].find("collision"))
            continue
        assert canon(el) == canon(src_links[name]), name
    # Each servo link's inertial is the bundled CAD inertial plus the shortfall computed from the
    # bundled files (not from the committed ones).
    add = build_arm_models.source_servo_additions(sources)
    for link in SERVO_LINKS:
        cad = build_arm_models._inertial_values(ET.tostring(src_links[f"left_{link}"].find("inertial"), encoding="unicode"))
        got = build_arm_models._inertial_values(ET.tostring(_links("left")[f"left_{link}"].find("inertial"), encoding="unicode"))
        want = arm_model.combine_inertials([cad, add[link]])
        assert got[0] == pytest.approx(want[0], rel=1e-8)
        assert np.allclose(got[1], want[1], atol=1e-9)
        assert np.allclose(got[2], want[2], rtol=1e-7, atol=1e-12)
    assert [canon(j) for j in rig_root.findall("joint")] == [canon(j) for j in src_root.findall("joint")]
    assert rig.count("<joint") == src.count("<joint")


def test_mass_properties_of_a_cube() -> None:
    # 2 m cube centred at (1, 2, 3): volume 8, centroid (1, 2, 3), I/m = (a^2 + a^2)/12 = 8/12.
    c = np.array([1.0, 2.0, 3.0])
    v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
             (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    tris = np.array([[v[i] + c for i in f] for f in faces])
    # orient outward
    for t in tris:
        n = np.cross(t[1] - t[0], t[2] - t[0])
        if np.dot(n, t.mean(0) - c) < 0:
            t[[1, 2]] = t[[2, 1]]
    mp = arm_model.mesh_mass_properties(tris)
    assert mp.volume_m3 == pytest.approx(8.0)
    assert np.allclose(mp.com, c)
    assert np.allclose(mp.inertia_per_kg, np.eye(3) * 8.0 / 12.0)


def test_mass_properties_match_cad_for_single_shell_links() -> None:
    """The CAD masses are volume x 1 g/cm^3; the integrator reproduces the CAD inertia where the mesh is one shell."""
    links = _links("left")
    for name in ("Wrist_Pitch_Roll", "Moving_Jaw"):
        el = links[f"left_{name}"]
        mp = arm_model.mesh_mass_properties(
            arm_model.stl_triangles((arm_model.asset_dir("left") / f"left_{name}.STL").read_bytes())
        )
        assert mp.volume_m3 * 1000 == pytest.approx(_mass(el), rel=0.005)
        a = el.find("inertial/inertia").attrib
        cad = np.array([[a["ixx"], a["ixy"], a["ixz"]], [a["ixy"], a["iyy"], a["iyz"]], [a["ixz"], a["iyz"], a["izz"]]], float)
        assert np.abs(mp.inertia_per_kg * _mass(el) - cad).max() < 0.005 * np.abs(cad).max()


def test_simulo_box_substitution() -> None:
    xml = """<robot name="t"><link name="a"><inertial><mass value="1"/>
      <inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/></inertial>
      <collision><origin xyz="0.1 0 0" rpy="0 0 0"/><geometry><mesh filename="package://x/m.STL" scale="2 2 2"/></geometry></collision>
      <collision><origin xyz="0 0 0" rpy="0 0 0"/><geometry><box size="1 1 1"/></geometry></collision>
      </link></robot>"""
    out = arm_model.simulo_box_urdf(xml, {"m.STL": (np.array([0.1, 0.2, 0.3]), np.array([0.01, 0.0, 0.0]))})
    assert '<compiler balanceinertia="true"/>' in out
    assert '<box size="0.200000 0.400000 0.600000"/>' in out
    assert '<origin xyz="0.120000 0.000000 0.000000" rpy="0 0 0"/>' in out
    assert '<box size="1 1 1"/>' in out  # primitives pass through
