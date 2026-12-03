"""OpenCV SGBM on rendered ZED Mini pairs: E1's two checks in simulation, per resolution (decision 008).

A native MuJoCo scene renders the left and right images of a textured table
(a seeded random texture, 1 mm texels) from the chosen camera pose, at each
resolution's prior intrinsics, with a 10 mm step: a 200 x 200 mm block, 10 mm
tall, with the same texture, at the zone origin. OpenCV StereoSGBM (the
spec's baseline matcher, E1) matches the pair; depths z = f B / d.

- plane residual: RMS distance of the table's 3-D points (valid disparity,
  more than STEP_BAND_M from the block's edges) from their least-squares
  plane, inside the zone's bounding box. E1's bar: <= 2 mm RMS.
- step: median height of the block's top (inner 150 x 150 mm) above the
  fitted table plane, minus 10 mm. E1's bar: within +-2 mm.
- the matcher's disparity error: the RMS of (measured - true) disparity on
  the table, true disparity from the rendered geometry (a plane, known).
- timing: StereoSGBM.compute wall time on this Mac (median of 3).

The renders have no sensor noise, blur, rolling shutter or calibration
error, and the texture is ideal for matching, so these numbers are a LOWER
BOUND on real error, not a prediction. They show what the matcher itself
does at each resolution (its sub-pixel interpolation and edge effects).
"""

from __future__ import annotations

import os
import time

os.environ.setdefault("MUJOCO_GL", "cgl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from training.studies.camera import zed  # noqa: E402
from training.studies.camera.pose import StereoPose  # noqa: E402

TEXEL_M = 0.001
TABLE_HALF_M = 1.0
STEP_HALF_M = 0.10
STEP_HEIGHT_M = 0.010
STEP_BAND_M = 0.02
TEXTURE_SEED = 7  # training-range integer (experiments/heldout_seeds.json); fixes the texture only
STEP_TEXTURE_SEED = TEXTURE_SEED + 1  # the step block's texture (8, also training range)
TEXTURE_SCALES = ((2, 0.5), (6, 0.3), (20, 0.2))  # (feature size in texels, weight): 2, 6 and 20 mm blobs
SUPERSAMPLE = 2  # render at 2x and area-average down: each pixel integrates its footprint, as a sensor pixel does
SGBM_BLOCK = 5


def texture(n: int, seed: int = TEXTURE_SEED) -> np.ndarray:
    """n x n x 3 uint8 multi-scale random texture (sum of block-upsampled noise, TEXTURE_SCALES)."""
    rng = np.random.default_rng(seed)
    img = np.zeros((n, n))
    for scale, w in TEXTURE_SCALES:
        m = -(-n // scale)
        img += w * np.kron(rng.random((m, m)), np.ones((scale, scale)))[:n, :n]
    g = (40 + 175 * (img - img.min()) / (img.max() - img.min())).astype(np.uint8)
    return np.repeat(g[:, :, None], 3, axis=2)


def _cam_quat(R_cv: np.ndarray) -> np.ndarray:
    """MuJoCo camera quaternion from an OpenCV world_from_camera rotation (MuJoCo cameras look along -z, y up)."""
    R_mj = R_cv @ np.diag([1.0, -1.0, -1.0])
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R_mj.ravel())
    return q


def build_scene(pose: StereoPose, mode: zed.Mode, focal_px: float, step: bool = True) -> mujoco.MjModel:
    spec = mujoco.MjSpec()
    spec.modelname = "sgbm_sim"
    spec.visual.global_.offwidth = mode.width * SUPERSAMPLE
    spec.visual.global_.offheight = mode.height * SUPERSAMPLE
    spec.visual.headlight.ambient = [0.5, 0.5, 0.5]
    spec.visual.headlight.diffuse = [0.3, 0.3, 0.3]
    spec.visual.headlight.specular = [0.0, 0.0, 0.0]
    n = int(round(2 * TABLE_HALF_M / TEXEL_M))
    tex = texture(n)
    spec.add_texture(name="table", type=mujoco.mjtTexture.mjTEXTURE_2D, width=n, height=n, nchannel=3).data = tex.tobytes()
    mat = spec.add_material(name="table")
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "table"
    mat.texuniform = False
    mat.texrepeat = [1.0, 1.0]
    mat.specular = 0.0
    mat.shininess = 0.0
    wb = spec.worldbody
    wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[TABLE_HALF_M, TABLE_HALF_M, 0.01], pos=[0, 0, -0.01], material="table")
    if step:
        spec.add_texture(name="step", type=mujoco.mjtTexture.mjTEXTURE_2D, width=200, height=200,
                         nchannel=3).data = texture(200, STEP_TEXTURE_SEED).tobytes()
        ms = spec.add_material(name="step")
        ms.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "step"
        ms.specular = 0.0
        wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[STEP_HALF_M, STEP_HALF_M, STEP_HEIGHT_M / 2],
                    pos=[0, 0, STEP_HEIGHT_M / 2], material="step")
    px = mode.pixel_um * 1e-6
    for name, c in (("left", pose.left), ("right", pose.right)):
        cam = wb.add_camera(name=name, pos=list(c), quat=list(_cam_quat(pose.R)))
        cam.resolution = [mode.width * SUPERSAMPLE, mode.height * SUPERSAMPLE]
        cam.sensor_size = [mode.width * px, mode.height * px]
        cam.focal_pixel = [focal_px * SUPERSAMPLE, focal_px * SUPERSAMPLE]
        cam.principal_pixel = [0.0, 0.0]
    return spec.compile()


def render_pair(model: mujoco.MjModel, mode: zed.Mode) -> tuple[np.ndarray, np.ndarray]:
    """Left and right RGB at the mode's size: rendered SUPERSAMPLE times larger, then area-averaged."""
    import cv2

    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    out = []
    with mujoco.Renderer(model, mode.height * SUPERSAMPLE, mode.width * SUPERSAMPLE) as r:
        for name in ("left", "right"):
            r.update_scene(data, camera=name)
            out.append(cv2.resize(r.render(), (mode.width, mode.height), interpolation=cv2.INTER_AREA))
    return out[0], out[1]


def match(left: np.ndarray, right: np.ndarray, min_d: int, num_d: int, block: int = SGBM_BLOCK) -> tuple[np.ndarray, float]:
    import cv2

    gl = cv2.cvtColor(left, cv2.COLOR_RGB2GRAY)
    gr = cv2.cvtColor(right, cv2.COLOR_RGB2GRAY)
    sg = cv2.StereoSGBM.create(minDisparity=min_d, numDisparities=num_d, blockSize=block, P1=8 * block * block,
                               P2=32 * block * block, disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=100,
                               speckleRange=2)
    times = []
    disp = None
    for _ in range(3):
        t0 = time.perf_counter()
        disp = sg.compute(gl, gr)
        times.append(time.perf_counter() - t0)
    return disp.astype(np.float64) / 16.0, float(np.median(times))


def evaluate(pose: StereoPose, mode: zed.Mode, focal_px: float, zone_bbox: tuple[float, float, float, float]) -> dict:
    """Render, match and score one resolution (module docstring)."""
    K = zed.intrinsics(mode, focal_px)
    # Disparity range: the table and the block top, as seen in this image.
    zs = []
    for zz in (0.0, STEP_HEIGHT_M):
        corners = np.array([[x, y, zz] for x in zone_bbox[:2] for y in zone_bbox[2:]] + [[0.0, 0.0, zz]])
        zs.append(pose.project(corners, K, "left")[2])
    zs = np.concatenate(zs)
    min_d, num_d = zed.sgbm_disparity_range(float(zs.min()) - 0.02, float(zs.max()) + 0.02, focal_px, pose.baseline)
    model = build_scene(pose, mode, focal_px)
    t0 = time.perf_counter()
    left, right = render_pair(model, mode)
    t_render = time.perf_counter() - t0
    disp, t_match = match(left, right, min_d, num_d)
    h, w = disp.shape
    v, u = np.mgrid[0:h, 0:w]
    valid = disp > min_d - 0.5
    # Back-project each pixel to the table plane z = 0 (true geometry) to label table / block pixels.
    rays_c = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], axis=-1)
    rays_w = rays_c @ pose.R.T
    o = pose.left
    t_tab = -o[2] / rays_w[..., 2]
    hit = o + rays_w * t_tab[..., None]
    x, y = hit[..., 0], hit[..., 1]
    in_zone = (x >= zone_bbox[0]) & (x <= zone_bbox[1]) & (y >= zone_bbox[2]) & (y <= zone_bbox[3])
    near_block = (np.abs(x) <= STEP_HALF_M + STEP_BAND_M) & (np.abs(y) <= STEP_HALF_M + STEP_BAND_M)
    t_top = (STEP_HEIGHT_M - o[2]) / rays_w[..., 2]
    hit_top = o + rays_w * t_top[..., None]
    on_top = (np.abs(hit_top[..., 0]) <= STEP_HALF_M - 0.025) & (np.abs(hit_top[..., 1]) <= STEP_HALF_M - 0.025)
    table = valid & in_zone & ~near_block
    top = valid & on_top
    with np.errstate(divide="ignore", invalid="ignore"):
        zc = focal_px * pose.baseline / disp
    pts_c = rays_c * zc[..., None]
    pts_w = pts_c @ pose.R.T + o
    P = pts_w[table]
    A = np.column_stack([P[:, 0], P[:, 1], np.ones(len(P))])
    coef, *_ = np.linalg.lstsq(A, P[:, 2], rcond=None)
    nrm = np.array([-coef[0], -coef[1], 1.0])
    nrm /= np.linalg.norm(nrm)
    res = (P - np.array([0.0, 0.0, coef[2]])) @ nrm
    T = pts_w[top]
    step_h = float(np.median((T - np.array([0.0, 0.0, coef[2]])) @ nrm))
    d_true = focal_px * pose.baseline / (t_tab * rays_c[..., 2])  # z along the axis of the table hit, per pixel
    d_err = (disp - d_true)[table]
    return {
        "mode": mode.name,
        "focal_px": focal_px,
        "min_disparity": min_d,
        "num_disparities": num_d,
        "block": SGBM_BLOCK,
        "table_pixels": int(table.sum()),
        "zone_valid_fraction": round(float(valid[in_zone].mean()), 4),
        "plane_residual_rms_mm": round(float(np.sqrt(np.mean(res**2))) * 1000, 3),
        "plane_residual_p99_mm": round(float(np.percentile(np.abs(res), 99)) * 1000, 3),
        "step_measured_mm": round(step_h * 1000, 3),
        "step_error_mm": round((step_h - STEP_HEIGHT_M) * 1000, 3),
        "disparity_error_rms_px": round(float(np.sqrt(np.mean(d_err**2))), 4),
        "disparity_error_mean_px": round(float(np.mean(d_err)), 4),
        "sgbm_time_s": round(t_match, 3),
        "render_time_s": round(t_render, 3),
        "_left": left,
        "_right": right,
        "_disp": disp,
    }
