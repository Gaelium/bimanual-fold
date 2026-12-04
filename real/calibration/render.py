"""Mono MuJoCo renders of the ChArUco board on the rig's table, seen by the ZED Mini's left camera (decision 035).

The rig scene (models/rig/rig.xml: work surface, both arms at their park
keyframe drawn with their CAD meshes, the platform placeholder, the camera at
decision 008's pose with the prior HD2K intrinsics) plus one board sheet: a
flat textured quad, the board image from OpenCV (CharucoBoard.generateImage,
the pattern the printed PDF draws in vectors) with a white margin, lying
SHEET_Z_M above the table at a chosen pose. Rendered at `supersample` x the
resolution and area-averaged, like decision 034's stereo renderer. Decision
034's renderer is not on main yet, so this is a separate, mono one; when it
lands, the calibration test can move onto its left image.

Buffers are sized by the image resolution and the texture constants, never by
simulated state.
"""

from __future__ import annotations

import json
import os

os.environ.setdefault("MUJOCO_GL", "cgl")

import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from real.calibration import charuco  # noqa: E402
from real.calibration import frames as fr  # noqa: E402
from tools import rig_model  # noqa: E402

TEX_PX_PER_M = 8000.0  # 8 px/mm: a 27 mm square is 216 texels, about 5 per image pixel at the table
MARGIN_M = 0.015  # white paper around the squares
SHEET_Z_M = 1.0e-4  # PRIOR: paper thickness (grid.SHEET_Z_M)
CAMERA = "zed_left"
HIDDEN_Z = -5.0


def board_texture() -> np.ndarray:
    """(H, W, 3) uint8 board image with a white margin; row 0 is the page's top edge."""
    w, h = charuco.board_size_m()
    sq = int(round(charuco.SQUARE_M * TEX_PX_PER_M))
    mg = int(round(MARGIN_M * TEX_PX_PER_M))
    img = charuco.board().generateImage((charuco.SQUARES[0] * sq, charuco.SQUARES[1] * sq), marginSize=0, borderBits=1)
    img = cv2.copyMakeBorder(img, mg, mg, mg, mg, cv2.BORDER_CONSTANT, value=255)
    return np.repeat(img[:, :, None], 3, axis=2)


def camera_truth(manifest: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(K, T_W_C) of the rig's left camera from rig.json (OpenCV axes)."""
    m = manifest or rig_model.load_manifest()
    cam = next(c for c in m["cameras"] if c["name"] == CAMERA)
    i = cam["intrinsics"]
    k = np.array([[i["fx"], 0.0, i["cx"]], [0.0, i["fy"], i["cy"]], [0.0, 0.0, 1.0]])
    return k, fr.hom(np.array(cam["R_world_from_camera_opencv"], float), cam["position"])


class BoardRenderer:
    """One compiled scene; the board's pose changes per render."""

    def __init__(self, supersample: int = 2, cad: bool = True) -> None:
        self.ss = int(supersample)
        manifest = rig_model.load_manifest()
        self.K, self.T_W_C = camera_truth(manifest)
        cam = next(c for c in manifest["cameras"] if c["name"] == CAMERA)
        self.width, self.height = int(cam["intrinsics"]["width"]), int(cam["intrinsics"]["height"])
        spec = rig_model.rig_spec()
        if cad:
            spec = rig_model.with_cad_visuals(spec, manifest)
        spec.visual.global_.offwidth = self.width * self.ss
        spec.visual.global_.offheight = self.height * self.ss
        tex = board_texture()
        th, tw = tex.shape[:2]
        t = spec.add_texture(name="calib_board", type=mujoco.mjtTexture.mjTEXTURE_2D, width=tw, height=th, nchannel=3)
        t.data = tex.tobytes()
        mat = spec.add_material(name="calib_board")
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "calib_board"
        mat.specular = 0.0
        mat.shininess = 0.0
        mat.reflectance = 0.0
        w, h = charuco.board_size_m()
        hx, hy = w / 2 + MARGIN_M, h / 2 + MARGIN_M
        # Quad in the sheet frame S (x right, y up the page). Texture row 0 (v = 0) is the page's top edge.
        verts = np.array([[-hx, hy, 0.0], [hx, hy, 0.0], [hx, -hy, 0.0], [-hx, -hy, 0.0]])
        uv = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        faces = np.array([[0, 2, 1], [0, 3, 2]])  # counter-clockwise seen from +z: the face looks up at the camera
        mesh = spec.add_mesh(name="calib_board")
        mesh.uservert = verts.ravel().tolist()
        mesh.userface = faces.ravel().tolist()
        mesh.usertexcoord = uv.ravel().tolist()
        mesh.userfacetexcoord = faces.ravel().tolist()
        mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        body = spec.worldbody.add_body(name="calib_board", mocap=True, pos=[0.0, 0.0, HIDDEN_Z])
        body.add_geom(name="calib_board", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="calib_board", material="calib_board",
                      rgba=[1.0, 1.0, 1.0, 1.0], contype=0, conaffinity=0, mass=0.0)
        spec.light("key").castshadow = False
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, self.data, mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "park"))
        self.mocap = self.model.body_mocapid[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "calib_board")]
        self.renderer = mujoco.Renderer(self.model, self.height * self.ss, self.width * self.ss)

    def sheet_pose(self, x: float, y: float, yaw_deg: float) -> np.ndarray:
        """T_W_S of a sheet lying on the table at (x, y) turned by yaw."""
        return fr.planar(x, y, np.radians(yaw_deg), SHEET_Z_M)

    def render(self, t_w_s: np.ndarray) -> np.ndarray:
        """(H, W, 3) uint8 left image with the board at T_W_S."""
        # The body frame is the sheet frame: MuJoCo already places the re-centred mesh geom so its vertices stay
        # where they were given in the body frame (the test checks the corners land on their projections).
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, t_w_s[:3, :3].ravel())
        self.data.mocap_pos[self.mocap] = t_w_s[:3, 3]
        self.data.mocap_quat[self.mocap] = q
        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, camera=CAMERA)
        big = self.renderer.render()
        if self.ss > 1:
            return cv2.resize(big, (self.width, self.height), interpolation=cv2.INTER_AREA)
        return big.copy()

    def close(self) -> None:
        self.renderer.close()

    def __enter__(self) -> "BoardRenderer":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def truth_corners_px(k: np.ndarray, t_w_c: np.ndarray, t_w_s: np.ndarray) -> np.ndarray:
    """Pixel positions of the 24 interior corners for a sheet at T_W_S (ground truth for the detector)."""
    p_c = fr.apply(fr.inv(t_w_c) @ t_w_s, charuco.corners_S())
    return charuco.project(p_c, k)


def manifest_hash() -> str:
    """Short hash of the rig's camera entries (what the renders depend on), for the registry."""
    import hashlib

    return hashlib.sha256(json.dumps(rig_model.load_manifest()["cameras"], sort_keys=True).encode()).hexdigest()[:12]
