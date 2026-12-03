"""The rig model package (decision 021): rig.json and rig.xml agree with their sources and with each other."""

from __future__ import annotations

import copy
import json
import math
import os

os.environ.setdefault("MUJOCO_GL", "cgl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from tools import build_arm_models, build_rig  # noqa: E402
from tools import rig_model as rm  # noqa: E402
from tools.arm_model import REPO_ROOT  # noqa: E402

SIDES = ("left", "right")


def _json(rel: str) -> dict:
    return json.loads((REPO_ROOT / rel).read_text())


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    return rm.load_rig()


@pytest.fixture(scope="module")
def manifest() -> dict:
    return rm.load_manifest()


@pytest.fixture()
def parked(model):
    d = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, d, rm.keyframe(model, "park"))
    mujoco.mj_forward(model, d)
    return d


def _body(m, name):
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
    assert b >= 0, name
    return b


def _geom(m, name):
    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
    assert g >= 0, name
    return g


def _owner(m, g) -> str:
    return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or "world"


def _arm_geoms(m, side, collide_only=True):
    return [g for g in range(m.ngeom) if _owner(m, g).startswith(side + "_") and (m.geom_contype[g] or not collide_only)]


def test_rig_xml_compiles_in_mujoco_370(model):
    assert mujoco.__version__ == "3.7.0"
    assert (model.nq, model.nv, model.nu, model.nkey) == (14, 14, 14, 1)
    assert model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
    assert model.opt.timestep == pytest.approx(0.002)
    assert model.ncam == 2


def test_committed_files_match_a_fresh_build():
    assert build_rig.main(["--check"]) == 0


def test_base_poses_match_placement(model):
    pl = _json("models/rig/placement.json")
    for side in SIDES:
        a = pl["arms"][side]
        b = _body(model, f"{side}_Base")
        assert model.body_pos[b] == pytest.approx([a["base_xy"][0], a["base_xy"][1], 0.0], abs=1e-12)
        assert math.degrees(rm.quat_yaw(model.body_quat[b])) == pytest.approx(a["base_yaw_deg"], abs=1e-8)
        assert model.body_quat[b][1:3] == pytest.approx([0.0, 0.0], abs=1e-12)  # yaw only


def test_park_keyframe_matches_park_poses(model):
    pp = _json("models/rig/park_poses.json")
    k = rm.keyframe(model, "park")
    for side in SIDES:
        adr = rm.joint_qpos_adr(model, f"{side}_")
        want = [*pp["arms"][side]["q_rad"], pp["arms"][side]["gripper_rad"]]
        assert model.key_qpos[k][adr] == pytest.approx(want, abs=1e-12)
        assert model.key_ctrl[k][rm.actuator_ids(model, f"{side}_")] == pytest.approx(want, abs=1e-12)


def test_no_contact_at_park_and_the_park_holds(model, parked):
    assert parked.ncon == 0
    q0 = parked.qpos.copy()
    for _ in range(500):  # 1 s under the position servos
        mujoco.mj_step(model, parked)
        assert parked.ncon == 0
    assert np.abs(parked.qpos - q0).max() < 0.01
    assert np.abs(parked.qvel).max() < 1e-3


def test_park_clearances_to_the_other_arm_the_table_and_the_platform(model, parked):
    """Exact box distances at park (decision 006's BVLS distance; mj_geomDistance is not used: in MuJoCo 3.7.0 it
    returns 0 for some separated box pairs when distmax is large): arm-arm and arm-platform above decision 008's
    30 mm, every arm box but the base (which stands on the table) above the table top."""
    from training.kinematics.collision import box_box_distance

    m, d = model, parked

    def box(g):
        return d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g]

    def dist(g1, g2):
        return box_box_distance(*box(g1), *box(g2))

    def low(g):
        c, R, s = box(g)
        return c[2] - float(np.abs(R[2]) @ s)

    left, right = _arm_geoms(m, "left"), _arm_geoms(m, "right")
    assert all(m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX for g in left + right)
    assert min(dist(a, b) for a in left for b in right) > 0.03
    platform = [_geom(m, n) for n in ("platform_placeholder_post", "platform_placeholder_boom", "platform_placeholder_clamp", "zed_mini_body")]
    assert min(dist(a, p) for a in left + right for p in platform) > 0.03
    moving = [g for g in left + right if not _owner(m, g).endswith("_Base")]
    assert min(low(g) for g in moving) > 0.005
    for side in SIDES:  # the base box stands on the table top
        base = [g for g in _arm_geoms(m, side) if _owner(m, g) == f"{side}_Base"]
        assert low(base[0]) == pytest.approx(0.0, abs=1e-6)


def test_contact_excludes_cover_each_arms_own_pairs_and_nothing_across(model, manifest):
    pairs = {tuple(p) for p in manifest["contacts"]["exclude"]}
    for side in SIDES:
        names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(model.nbody)]
        own = [n for n in names if n and n.startswith(side + "_")]
        assert len(own) == 9
        for i, a in enumerate(own):
            for b in own[i + 1:]:
                assert (a, b) in pairs
        assert ("world", f"{side}_Base") in pairs
    for a, b in pairs:
        if a != "world":
            assert a.split("_")[0] == b.split("_")[0]  # never left-right, never arm-static
    assert model.nexclude == len(pairs)


def test_static_objects_follow_camera_json_and_the_template(model, manifest):
    cam = _json("models/rig/camera.json")
    boxes = {b["name"]: b for b in cam["platform_keepout"]["boxes"]}
    for name in ("post", "boom"):
        g = _geom(model, f"platform_placeholder_{name}")
        assert model.geom_pos[g] == pytest.approx(boxes[name]["centre_m"], abs=1e-6)
        assert model.geom_size[g] == pytest.approx(boxes[name]["half_size_m"], abs=1e-6)
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, model.geom_quat[g])
        assert R.reshape(3, 3) == pytest.approx(np.array(boxes[name]["R_world_from_box"]), abs=1e-6)
    zed = _body(model, "zed_mini")
    assert model.body_mass[zed] == pytest.approx(cam["body"]["mass_kg"])
    ws = _geom(model, "work_surface")
    top = model.geom_pos[ws][2] + model.geom_size[ws][2]
    assert top == pytest.approx(0.0, abs=1e-12)
    lo = model.geom_pos[ws][:2] - model.geom_size[ws][:2]
    hi = model.geom_pos[ws][:2] + model.geom_size[ws][:2]
    hull = np.array(_json("models/rig/placement.json")["zone"]["footprint_hull"])
    assert (hull >= lo).all() and (hull <= hi).all()  # the whole Tier-1 sweep lies on the table
    for side in SIDES:  # and so do the arm bases
        b = _body(model, f"{side}_Base")
        assert (model.body_pos[b][:2] >= lo + 0.07).all() and (model.body_pos[b][:2] <= hi - 0.07).all()
    fp = _geom(model, "platform_placeholder_footprint")
    assert model.geom_contype[fp] == 0 and model.geom_conaffinity[fp] == 0


def test_rig_cameras_are_the_zed_minis_lenses(model):
    cam = _json("models/rig/camera.json")
    R_cv = np.array(cam["pose"]["R_world_from_camera"], float)
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    for name, key in (("zed_left", "left_optical_centre_m"), ("zed_right", "right_optical_centre_m")):
        c = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
        assert d.cam_xpos[c] == pytest.approx(cam["pose"][key], abs=1e-9)
        R = d.cam_xmat[c].reshape(3, 3)
        assert R @ np.diag([1.0, -1.0, -1.0]) == pytest.approx(R_cv, abs=1e-9)  # MuJoCo (x, y up, -z fwd) vs OpenCV
        ip = cam["intrinsics_prior"]
        assert tuple(model.cam_resolution[c]) == (cam["capture"]["width"], cam["capture"]["height"])
        px = model.cam_sensorsize[c][0] / model.cam_resolution[c][0]
        assert model.cam_intrinsic[c][:2] / px == pytest.approx([ip["fx"], ip["fy"]], rel=1e-6)  # stored as float32


def _project(cam: dict, p: np.ndarray) -> np.ndarray:
    intr = cam["intrinsics"]
    R = np.array(cam["R_world_from_camera_opencv"], float)
    x = R.T @ (np.asarray(p, float) - np.array(cam["position"], float))
    return np.array([intr["fx"] * x[0] / x[2] + intr["cx"], intr["fy"] * x[1] / x[2] + intr["cy"]])


def _render(m, cam_name, w, h):
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, rm.keyframe(m, "park"))
    mujoco.mj_forward(m, d)
    try:
        r = mujoco.Renderer(m, h, w)
    except Exception as e:  # no GL context on this machine
        pytest.skip(f"offscreen rendering unavailable: {e}")
    try:
        r.update_scene(d, camera=cam_name)
        return r.render()
    finally:
        r.close()


@pytest.mark.skipif(os.environ.get("BF_SKIP_RENDER") == "1", reason="rendering disabled")
@pytest.mark.parametrize("shift", [(0.0, 0.0), (60.0, -40.0)])
def test_rig_camera_renders_with_opencv_intrinsics(manifest, shift):
    """A red marker on the table lands where the manifest's OpenCV intrinsics project it, also off-centre."""
    man = copy.deepcopy(manifest)
    cam = next(c for c in man["cameras"] if c["name"] == "zed_left")
    cam["intrinsics"]["cx"] += shift[0]
    cam["intrinsics"]["cy"] += shift[1]
    spec = rm.compose(man)
    for i, p in enumerate(([-0.10, -0.26, 0.0], [0.20, 0.15, 0.0])):
        spec.worldbody.add_geom(name=f"marker{i}", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.008, 0.0005, 0],
                                pos=[p[0], p[1], 0.0005], rgba=[1, 0, 0, 1], contype=0, conaffinity=0)
    m = spec.compile()
    intr = cam["intrinsics"]
    img = _render(m, "zed_left", intr["width"], intr["height"]).astype(int)
    assert img.shape == (intr["height"], intr["width"], 3)
    red = (img[:, :, 0] > 120) & (img[:, :, 1] < 60) & (img[:, :, 2] < 60)
    for p in ([-0.10, -0.26, 0.001], [0.20, 0.15, 0.001]):
        u, v = _project(cam, np.array(p))
        win = np.zeros_like(red)
        win[int(v) - 40:int(v) + 41, int(u) - 40:int(u) + 41] = True
        ys, xs = np.nonzero(red & win)
        assert len(xs) > 300, f"marker at {p} not found near pixel ({u:.0f}, {v:.0f})"
        # Measured 0.02-0.11 px, centred and shifted. 0.3 px catches a half-pixel slip of the image centre
        # (w / 2 for (w - 1) / 2 puts these markers 0.41-0.64 px off in each axis).
        assert xs.mean() == pytest.approx(u, abs=0.3)
        assert ys.mean() == pytest.approx(v, abs=0.3)


def test_manifest_round_trips_to_the_same_model(model, manifest):
    """rig.json alone (tools.rig_model.compose) rebuilds rig.xml's model: same base poses, bodies, actuators, cameras."""
    m2 = rm.compose(manifest).compile()
    for side, robot in zip(SIDES, manifest["robots"]):
        b = _body(m2, f"{side}_Base")
        assert m2.body_pos[b] == pytest.approx(robot["basePosition"], abs=1e-12)
        assert m2.body_quat[b] == pytest.approx(robot["baseQuaternion"], abs=1e-9)
        assert math.degrees(rm.quat_yaw(robot["baseQuaternion"])) == pytest.approx(robot["baseYawDeg"], abs=1e-6)
    for f in ("body_pos", "body_quat", "body_mass", "body_inertia", "geom_size", "geom_pos", "geom_quat", "geom_contype",
              "jnt_range", "actuator_gainprm", "actuator_biasprm", "actuator_forcerange", "dof_armature", "dof_frictionloss",
              "key_qpos", "key_ctrl", "cam_pos", "cam_quat", "cam_intrinsic", "cam_sensorsize", "cam_resolution", "exclude_signature"):
        a, b = getattr(model, f), getattr(m2, f)
        assert a.shape == b.shape, f
        assert np.allclose(a, b, atol=1e-5), f  # rig.xml prints 6 significant digits


def test_manifest_robots_point_at_existing_files(manifest):
    for r in manifest["robots"]:
        for k in ("urdf", "meshDir", "servoProfile"):
            assert (REPO_ROOT / r[k]).exists(), r[k]
        prof = _json(r["servoProfile"])
        assert prof  # parses
    for name, src in manifest["sources"].items():
        if "sha256" in src:
            assert rm.file_sha256(REPO_ROOT / src["path"]) == src["sha256"], name
    # The arm models are built from robot-sim at build_arm_models.SOURCE_COMMIT (decisions 002, 003), which the
    # pin equalled until the pin moved to the integration branch (Gate A records, 3 Dec 2026);
    # test_robot_sim_pin.py checks that the pinned commit still ships those source files byte for byte.
    assert manifest["sources"]["arm_models"]["robot_sim_commit"] == build_arm_models.SOURCE_COMMIT


def test_cad_visuals_leave_the_physics_unchanged(model):
    mc = rm.load_rig_with_cad()
    assert (mc.nbody, mc.nq, mc.nu) == (model.nbody, model.nq, model.nu)
    assert np.array_equal(mc.body_mass, model.body_mass)
    assert np.array_equal(mc.body_inertia, model.body_inertia)
    visual = [g for g in range(mc.ngeom) if mc.geom_group[g] == rm.CAD_VISUAL_GROUP]
    assert visual and all(mc.geom_contype[g] == 0 and mc.geom_conaffinity[g] == 0 for g in visual)
    runs = []
    for m in (model, mc):
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, rm.keyframe(m, "park"))
        d.ctrl[rm.actuator_ids(m, "left_")[0]] += 0.3
        for _ in range(200):
            mujoco.mj_step(m, d)
        runs.append(d.qpos.copy())
    assert np.array_equal(runs[0], runs[1])


def _left_alone(manifest: dict, pos, quat, static_objects=()) -> mujoco.MjModel:
    left = copy.deepcopy(manifest["robots"][0])
    left["basePosition"], left["baseQuaternion"] = list(pos), list(quat)
    key = manifest["keyframes"][0]
    one = {**copy.deepcopy(manifest), "robots": [left], "staticObjects": list(static_objects), "cameras": [],
           "contacts": {**manifest["contacts"], "exclude": [p for p in manifest["contacts"]["exclude"] if p[1].startswith("left_")]},
           "keyframes": [{**key, "qpos": key["qpos"][:7], "ctrl": key["ctrl"][:7]}]}
    return rm.compose(one).compile()


def _left_trajectory(m: mujoco.MjModel) -> np.ndarray:
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, rm.keyframe(m, "park"))
    adr, act = rm.joint_qpos_adr(m, "left_"), rm.actuator_ids(m, "left_")
    q0 = d.ctrl[act].copy()
    out = []
    for k in range(750):  # 1.5 s: pan, lift, elbow, wrist and gripper moves under the servos
        d.ctrl[act] = q0 + np.array([0.6, -0.2, 0.3, 0.2, 0.0, 0.5, 0.4]) * min(1.0, k / 400)
        mujoco.mj_step(m, d)
        assert d.ncon == 0
        out.append(d.qpos[adr].copy())
    return np.array(out)


def test_a_yawed_rig_arm_moves_like_the_same_arm_alone_at_the_origin(model, manifest):
    """Decision 011's open question, answered by the rig's contact settings (elliptic cones, no self-contacts, no
    base-table contact): the left arm alone at its 160.8 deg yaw follows the same joint trajectory as at the origin
    to round-off (decision 011 measured 1.5e-3 rad under MuJoCo's defaults). In the full rig it differs by a few
    1e-9 rad: the Newton solver (tolerance 1e-8) solves both arms' frictionloss rows together."""
    origin = _left_trajectory(_left_alone(manifest, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]))
    r = manifest["robots"][0]
    yawed = _left_trajectory(_left_alone(manifest, r["basePosition"], r["baseQuaternion"]))
    assert np.abs(yawed - origin).max() < 1e-12
    assert np.abs(_left_trajectory(model) - yawed).max() < 1e-7


# The left arm presses its fixed jaw onto the table: pan, lift, elbow and wrist from park, ramped over 0.8 s and held.
# Measured: 322 steps with the jaw (and only the jaw) on the work surface, at most 2.6 mm deep and 30 N.
_JAW_ON_TABLE_OFFSET_RAD = (0.6, -0.95, -1.25, -0.8, 0.0, 0.5, 0.4)


def _carried_with_left_base(obj: dict, manifest: dict, pos, quat) -> dict:
    """`obj` re-placed so that its pose in the left arm's base frame is the rig's, with the base moved to (pos, quat)."""
    left = manifest["robots"][0]
    bp, bq = np.array(left["basePosition"], float), np.array(left["baseQuaternion"], float)
    inv, q_arm, q_new = np.zeros(4), np.zeros(4), np.zeros(4)
    p_arm, p_new = np.zeros(3), np.zeros(3)
    mujoco.mju_negQuat(inv, bq)
    mujoco.mju_rotVecQuat(p_arm, np.array(obj["position"], float) - bp, inv)
    mujoco.mju_mulQuat(q_arm, inv, np.array(obj["quaternion"], float))
    mujoco.mju_rotVecQuat(p_new, p_arm, np.array(quat, float))
    mujoco.mju_mulQuat(q_new, np.array(quat, float), q_arm)
    return {**copy.deepcopy(obj), "position": list(np.array(pos, float) + p_new), "quaternion": list(q_new)}


def _left_on_table(manifest: dict, pos, quat, cone: str) -> mujoco.MjModel:
    """The left arm alone at (pos, quat) with the rig's work surface where the rig puts it relative to that arm."""
    table = next(o for o in manifest["staticObjects"] if o["role"] == "work_surface")
    man = {**manifest, "physics": {**manifest["physics"], "cone": cone}}
    return _left_alone(man, pos, quat, [_carried_with_left_base(table, manifest, pos, quat)])


def _left_jaw_on_table_trajectory(m: mujoco.MjModel) -> tuple[np.ndarray, int, set]:
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, rm.keyframe(m, "park"))
    adr, act = rm.joint_qpos_adr(m, "left_"), rm.actuator_ids(m, "left_")
    q0 = d.ctrl[act].copy()
    out, steps, pairs = [], 0, set()
    for k in range(750):
        d.ctrl[act] = q0 + np.array(_JAW_ON_TABLE_OFFSET_RAD) * min(1.0, k / 400)
        mujoco.mj_step(m, d)
        steps += d.ncon > 0
        pairs |= {tuple(sorted(_owner(m, g) for g in (c.geom1, c.geom2))) for c in d.contact[:d.ncon]}
        out.append(d.qpos[adr].copy())
    return np.array(out), steps, pairs


def test_a_yawed_rig_arm_with_its_jaw_on_the_table_moves_like_the_same_arm_at_the_origin(model, manifest):
    """Decision 021's friction cone, tested where it acts: with the fixed jaw pressed on the table, the left arm at its
    160.8 deg yaw follows the unyawed arm to round-off under the rig's cone (elliptic), and not under MuJoCo's default
    pyramidal cone, whose facets follow a tangent frame MuJoCo builds from the contact normal in world coordinates
    (decision 011), so they stay put while the arm turns. This test therefore fails if the manifest's cone is changed
    back to pyramidal (the contact-free test above passes under either cone)."""
    r = manifest["robots"][0]

    def yawed_vs_origin(cone: str) -> tuple[float, np.ndarray]:
        origin, n0, pairs0 = _left_jaw_on_table_trajectory(_left_on_table(manifest, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], cone))
        yawed, n1, pairs1 = _left_jaw_on_table_trajectory(_left_on_table(manifest, r["basePosition"], r["baseQuaternion"], cone))
        assert pairs0 == pairs1 == {("left_Fixed_Jaw", "world")}  # the jaw on the work surface, nothing else
        assert min(n0, n1) >= 250
        return float(np.abs(yawed - origin).max()), yawed

    rig_diff, rig_yawed = yawed_vs_origin(manifest["physics"]["cone"])
    assert rig_diff < 1e-12  # measured 8.9e-16 rad with the elliptic cone
    pyramidal_diff, _ = yawed_vs_origin("pyramidal")
    assert pyramidal_diff > 1e-6  # measured 1.6e-4 rad: the contact makes the cone matter
    # In the full rig (rig.xml: the right arm parked, the real work surface) the same motion stays within 1e-6 rad of
    # the arm alone (measured 1.6e-7): the Newton solver (tolerance 1e-8) solves both arms' constraint rows together.
    full, n, pairs = _left_jaw_on_table_trajectory(model)
    assert pairs == {("left_Fixed_Jaw", "world")} and n >= 250
    assert np.abs(full - rig_yawed).max() < 1e-6


def test_the_clamp_needs_the_camera_and_clamp_box_in_camera_axes():
    """build_rig makes the clamp from camera.json's camera_and_clamp half-sizes in camera axes, which is right only
    while that box's axes are the camera's (both diag(1, -1, -1) today). A tilted box must be refused, not mis-built."""
    cam = _json("models/rig/camera.json")
    build_rig.static_objects(cam)  # today's camera.json
    bad = copy.deepcopy(cam)
    box = next(b for b in bad["platform_keepout"]["boxes"] if b["name"] == "camera_and_clamp")
    c, s = math.cos(0.1), math.sin(0.1)
    box["R_world_from_box"] = (np.array(box["R_world_from_box"], float) @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])).tolist()
    with pytest.raises(ValueError, match="camera_and_clamp"):
        build_rig.static_objects(bad)
