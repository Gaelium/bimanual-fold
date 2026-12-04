"""MuJoCo-native stereo renderer of the rig with a cloth mesh (spec 8 and 9 E1; decision 034).

Renders what the ZED Mini on its fixed platform sees (models/rig: decision 008's pose, HD2K, the prior intrinsics, 63 mm
baseline): the rig scene (work surface, both arms at their park keyframe, the platform placeholder) plus

- a cloth mesh made from any vertex state (N, 3) and its triangles, so the renderer does not depend on the cloth backend:
  the mid-surface is drawn as a closed thin shell, each side THICKNESS_M / 2 off it along the vertex normals (decision
  026's thickness prior), each side with its own outward normals, so a flipped layer shades correctly from above;
- an optional 200 x 200 x 10 mm step block (E1's 10 mm step, sim version);
- randomized table, shirt and step textures, key light and headlight (real/stereo_render/appearance.py).

The arms are drawn with their CAD meshes (`tools.rig_model.with_cad_visuals`, as decision 008's coverage study saw
them); their box colliders, which are larger, stay hidden.

Outputs per capture: left and right RGB (rendered at `supersample` x the resolution and area-averaged, so each pixel
integrates its footprint, then the sensor model: blur, gain, noise), and in the left camera at 1x the ground-truth depth
(MuJoCo's depth buffer, metres along the optical axis) and the cloth mask (segmentation). The two cameras are an ideal,
rectified pair: same intrinsics, parallel axes, right camera +baseline along the left camera's x axis.

Every buffer is sized by the image resolution or the mesh, never by the simulated state.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "cgl")

import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from real.depth.geometry import CAMERA_JSON, CameraPose  # noqa: E402
from real.stereo_render import appearance as ap  # noqa: E402
from tools import rig_model  # noqa: E402

THICKNESS_M = 0.000919  # decision 026's cotton-jersey thickness prior (the flex scene's `thickness`)
STEP_HALF_M = 0.10
STEP_HEIGHT_M = 0.010
CLOTH_GROUP = 4  # MuJoCo draws groups 0-2 by default; 3 holds the rig's hidden arm boxes (tools.rig_model)
STEP_GROUP = 5
HIDDEN_Z = -5.0


def rot_xyz_deg(d: tuple[float, float, float]) -> np.ndarray:
    rx, ry, rz = (np.radians(a) for a in d)
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


@dataclass(frozen=True)
class StereoRig:
    """The rendered pair: rectified intrinsics, baseline and the left camera's pose in the table frame."""

    width: int
    height: int
    fx: float
    cx: float
    cy: float
    baseline_m: float
    pose: CameraPose

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fx, self.cy], [0.0, 0.0, 1.0]])

    @property
    def right_centre(self) -> np.ndarray:
        return np.asarray(self.pose.t) + self.baseline_m * np.asarray(self.pose.R)[:, 0]

    def perturbed(self, dpos_m, drot_deg) -> "StereoRig":
        """Moved by dpos (world, m) and turned by small rotations (deg, world x, y, z) about the baseline's midpoint."""
        R = np.asarray(self.pose.R)
        mid = np.asarray(self.pose.t) + 0.5 * self.baseline_m * R[:, 0]
        R2 = rot_xyz_deg(drot_deg) @ R
        mid2 = mid + np.asarray(dpos_m, float)
        return StereoRig(self.width, self.height, self.fx, self.cx, self.cy, self.baseline_m,
                         CameraPose(R2, mid2 - 0.5 * self.baseline_m * R2[:, 0]))


def nominal_rig(camera_json: Path = CAMERA_JSON) -> StereoRig:
    cam = json.loads(Path(camera_json).read_text())
    w, h = int(cam["capture"]["width"]), int(cam["capture"]["height"])
    ip = cam["intrinsics_prior"]
    p = cam["pose"]
    pose = CameraPose(np.array(p["R_world_from_camera"], float), np.array(p["left_optical_centre_m"], float))
    return StereoRig(w, h, float(ip["fx"]), float(ip["cx"]), float(ip["cy"]), float(p["baseline_m"]), pose)


def vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Area-weighted unit vertex normals (N, 3); a vertex with no area gets +z."""
    V = np.asarray(V, np.float64)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n = np.zeros_like(V)
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    ln = np.linalg.norm(n, axis=1)
    bad = ln < 1e-12
    n[bad] = (0.0, 0.0, 1.0)
    ln[bad] = 1.0
    return n / ln[:, None]


def _cv_to_mj_quat(R_cv: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, (np.asarray(R_cv, float) @ np.diag([1.0, -1.0, -1.0])).ravel())
    return q


def _quat_mat(q: np.ndarray) -> np.ndarray:
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


class RigStereoRenderer:
    """One compiled scene per cloth topology; appearance, camera pose and cloth state change per capture."""

    def __init__(self, triangles: np.ndarray, uv: np.ndarray, init_vertices: np.ndarray, rig: StereoRig | None = None,
                 supersample: int = 2, thickness_m: float = THICKNESS_M, cad: bool = True):
        self.rig0 = rig or nominal_rig()
        self.ss = int(supersample)
        self.thickness = float(thickness_m)
        F = np.asarray(triangles, np.int64)
        V = np.asarray(init_vertices, np.float64)
        n = len(V)
        if F.min() < 0 or F.max() >= n:
            raise ValueError("triangle index out of range")
        self.F = F
        self.n = n
        W, H = self.rig0.width, self.rig0.height
        spec = rig_model.rig_spec()
        if cad:  # the arms' CAD meshes instead of their box colliders, as the camera study rendered them (decision 008)
            spec = rig_model.with_cad_visuals(spec, rig_model.load_manifest())
        spec.visual.global_.offwidth = W * self.ss
        spec.visual.global_.offheight = H * self.ss
        for name, npx in (("e1_table", ap.TEX_TABLE_PX), ("e1_shirt", ap.TEX_SHIRT_PX), ("e1_step", 256)):
            t = spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, width=npx, height=npx, nchannel=3)
            t.data = bytes(npx * npx * 3)
            m = spec.add_material(name=name)
            m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = name
            m.specular = 0.0
            m.shininess = 0.0
            m.reflectance = 0.0
        spec.material("e1_table").texuniform = True
        spec.material("e1_table").texrepeat = [1.0 / ap.TEX_TABLE_M, 1.0 / ap.TEX_TABLE_M]
        spec.material("e1_step").texuniform = False
        ws = spec.geom("work_surface")
        ws.material = "e1_table"
        ws.rgba = [1.0, 1.0, 1.0, 1.0]
        wb = spec.worldbody
        wb.add_geom(name="e1_step", type=mujoco.mjtGeom.mjGEOM_BOX, size=[STEP_HALF_M, STEP_HALF_M, STEP_HEIGHT_M / 2],
                    pos=[0.0, 0.0, HIDDEN_Z], material="e1_step", rgba=[1.0, 1.0, 1.0, 1.0], contype=0, conaffinity=0,
                    group=STEP_GROUP)
        top, bot, N = self._shell(V)
        Fs = np.vstack([F, F[:, ::-1] + n])
        uv2 = np.vstack([uv, uv]).astype(np.float64)
        mesh = spec.add_mesh(name="e1_cloth")
        mesh.uservert = np.vstack([top, bot]).ravel().tolist()
        mesh.usernormal = np.vstack([N, -N]).ravel().tolist()
        mesh.userface = Fs.ravel().tolist()
        mesh.userfacenormal = Fs.ravel().tolist()
        mesh.usertexcoord = uv2.ravel().tolist()
        mesh.userfacetexcoord = Fs.ravel().tolist()
        mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        mesh.smoothnormal = False
        wb.add_geom(name="e1_cloth", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="e1_cloth", material="e1_shirt",
                    rgba=[1.0, 1.0, 1.0, 1.0], contype=0, conaffinity=0, group=CLOTH_GROUP, mass=0.0)
        for name in ("e1_left", "e1_right"):
            cam = wb.add_camera(name=name, pos=[0.0, 0.0, 1.0])
            px = 2.0e-6
            cam.resolution = [W, H]
            cam.sensor_size = [W * px, H * px]
            cam.focal_pixel = [self.rig0.fx, self.rig0.fx]
            cam.principal_pixel = [(W - 1) / 2.0 - self.rig0.cx, (H - 1) / 2.0 - self.rig0.cy]
        spec.light("key").castshadow = True
        self.model = spec.compile()
        m = self.model
        self.mesh_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MESH, "e1_cloth")
        if m.mesh_vertnum[self.mesh_id] != 2 * n or m.mesh_facenum[self.mesh_id] != 2 * len(F):
            raise RuntimeError("MuJoCo changed the cloth mesh's vertex or face count")
        fa = m.mesh_faceadr[self.mesh_id]
        if not np.array_equal(m.mesh_face[fa:fa + 2 * len(F)], Fs):
            raise RuntimeError("MuJoCo reordered the cloth mesh's faces")
        self.cloth_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "e1_cloth")
        self.step_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "e1_step")
        self.light_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_LIGHT, "key")
        self.cam_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, c) for c in ("e1_left", "e1_right")]
        self.tex_ids = {k: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_TEXTURE, k) for k in ("e1_table", "e1_shirt", "e1_step")}
        self.mat_shirt = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, "e1_shirt")
        self._mesh_R = _quat_mat(m.mesh_quat[self.mesh_id])
        self._mesh_p = np.array(m.mesh_pos[self.mesh_id])
        self.data = mujoco.MjData(m)
        key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "park")
        mujoco.mj_resetDataKeyframe(m, self.data, key)
        self.r_rgb = mujoco.Renderer(m, H * self.ss, W * self.ss)
        self.r_1x = mujoco.Renderer(m, H, W)
        self.opt = mujoco.MjvOption()
        self.show_cloth = False
        self.show_step = False
        self.rig = self.rig0
        self.appearance: ap.Appearance | None = None
        self.set_camera(self.rig0)
        self.set_cloth(V)

    # -- scene state ------------------------------------------------------------------------------------------------
    def _shell(self, V: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        N = vertex_normals(V, self.F)
        h = 0.5 * self.thickness
        return V + h * N, V - h * N, N

    def _upload(self, kind: str, idx: int) -> None:
        for r in (self.r_rgb, self.r_1x):
            r._gl_context.make_current()
            (mujoco.mjr_uploadMesh if kind == "mesh" else mujoco.mjr_uploadTexture)(self.model, r._mjr_context, idx)

    def set_cloth(self, V: np.ndarray | None) -> None:
        """Show the cloth at vertex state V (N, 3), or hide it (None)."""
        if V is None:
            self.show_cloth = False
            return
        V = np.asarray(V, np.float64)
        if V.shape != (self.n, 3) or not np.isfinite(V).all():
            raise ValueError(f"cloth state must be finite ({self.n}, 3)")
        top, bot, N = self._shell(V)
        m, i = self.model, self.mesh_id
        va, na = m.mesh_vertadr[i], m.mesh_normaladr[i]
        m.mesh_vert[va:va + 2 * self.n] = ((np.vstack([top, bot]) - self._mesh_p) @ self._mesh_R).astype(np.float32)
        m.mesh_normal[na:na + 2 * self.n] = (np.vstack([N, -N]) @ self._mesh_R).astype(np.float32)
        self._upload("mesh", i)
        self.show_cloth = True

    def set_step(self, xy_yaw: tuple[float, float, float] | None) -> None:
        """Place the 10 mm step block at (x, y, yaw) on the table, or hide it (None)."""
        if xy_yaw is None:
            self.model.geom_pos[self.step_gid] = (0.0, 0.0, HIDDEN_Z)
            self.show_step = False
        else:
            x, y, yaw = xy_yaw
            self.model.geom_pos[self.step_gid] = (x, y, STEP_HEIGHT_M / 2)
            self.model.geom_quat[self.step_gid] = (np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2))
            self.show_step = True

    def set_camera(self, rig: StereoRig) -> None:
        q = _cv_to_mj_quat(rig.pose.R)
        for cid, c in zip(self.cam_ids, (np.asarray(rig.pose.t), rig.right_centre)):
            self.model.cam_pos[cid] = c
            self.model.cam_quat[cid] = q
        self.rig = rig

    def set_appearance(self, app: ap.Appearance) -> None:
        m = self.model
        for name, img in (("e1_table", ap.table_texture(app)), ("e1_shirt", ap.shirt_texture(app)), ("e1_step", ap.step_texture(app))):
            tid = self.tex_ids[name]
            adr, size = m.tex_adr[tid], m.tex_width[tid] * m.tex_height[tid] * 3
            m.tex_data[adr:adr + size] = img.reshape(-1)
            self._upload("texture", tid)
        rgba = (*app.shirt_rgb, 1.0)
        m.geom_rgba[self.cloth_gid] = rgba
        m.mat_rgba[self.mat_shirt] = rgba
        m.light_dir[self.light_id] = ap.light_direction(app)
        m.light_diffuse[self.light_id] = [app.light_diffuse] * 3
        m.light_specular[self.light_id] = [0.0] * 3
        m.vis.headlight.ambient = [app.ambient] * 3
        m.vis.headlight.diffuse = [0.1] * 3
        m.vis.headlight.specular = [0.0] * 3
        self.appearance = app

    # -- capture ----------------------------------------------------------------------------------------------------
    def render(self, noise_seed: int | None = None) -> dict:
        """Left/right RGB (uint8, sensor model applied), left ground-truth depth (float32, m) and cloth mask (bool)."""
        if self.appearance is None:
            raise RuntimeError("set_appearance first")
        t0 = time.perf_counter()
        self.opt.geomgroup[CLOTH_GROUP] = int(self.show_cloth)
        self.opt.geomgroup[STEP_GROUP] = int(self.show_step)
        mujoco.mj_forward(self.model, self.data)
        W, H = self.rig.width, self.rig.height
        rng = np.random.default_rng(noise_seed if noise_seed is not None else self.appearance.seed)
        out = {}
        for name, gain in (("left", 1.0), ("right", self.appearance.right_gain)):
            self.r_rgb.update_scene(self.data, camera=f"e1_{name}", scene_option=self.opt)
            big = self.r_rgb.render()
            small = cv2.resize(big, (W, H), interpolation=cv2.INTER_AREA) if self.ss > 1 else big
            out[name] = ap.apply_sensor(small, self.appearance, gain, rng)
        self.r_1x.enable_depth_rendering()
        self.r_1x.update_scene(self.data, camera="e1_left", scene_option=self.opt)
        out["depth"] = self.r_1x.render().astype(np.float32)
        self.r_1x.disable_depth_rendering()
        self.r_1x.enable_segmentation_rendering()
        self.r_1x.update_scene(self.data, camera="e1_left", scene_option=self.opt)
        seg = self.r_1x.render()
        self.r_1x.disable_segmentation_rendering()
        out["mask"] = (seg[..., 0] == self.cloth_gid) & (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
        out["render_s"] = time.perf_counter() - t0
        return out

    def close(self) -> None:
        for r in (self.r_rgb, self.r_1x):
            r.close()

    def __enter__(self) -> "RigStereoRenderer":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
