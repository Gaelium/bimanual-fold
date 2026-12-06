"""Gate B layering, its second half: "a depth render of the folded shirt shows the expected layer count" (spec 6).

    MUJOCO_GL=cgl python -m training.cloth.gate_b_depth --source-run RUN_ID [--episodes 50]

Protocol (decision 029; written before this measurement ran):
- **Episodes.** The first `--episodes` (50) fold episodes of the Gate B fold run (training/cloth/gate_b.py), in seed
  order, whose trajectory log holds a final state. Their folded shirts are the logged final states: nothing is
  re-simulated.
- **Depth render.** The rig's ZED Mini left camera (models/rig/camera.json: 0.94 m above the table, straight down,
  HD2K, the prior intrinsics), MuJoCo's depth buffer (depth along the optical axis), set up as the camera study set it
  up (decision 008, whose check found the table pixels' rendered depth exact to the camera height). The scene is the
  episode's own garment and table at the logged state; the collision patches draw nothing and are left out; the
  grippers are moved out of view. The camera looks straight down, so the height above the table of what pixel p sees
  is h(p) = camera height - depth(p).
- **Expected layer count E(p).** The number of cloth triangles whose image projection contains pixel p's centre: the
  layers of cloth the camera ray through p crosses, from the mesh itself (simulator ground truth, used for the metric
  only).
- **Layer count from depth D(p) = 1 + round((h(p) - offset - z1) / pitch)**, calibrated on the episode's own flat start
  state (logged after the start settle, before the first fold), where the shirt is two layers everywhere on its body:
  z1 = the back panel's median vertex height (the first layer's mid-surface), pitch = the front panel's median vertex
  height minus z1 (the spacing of two resting layers in this scene), offset = the median, over the start render's
  pixels with E = 2, of the rendered height minus the front panel's median height (how far above a layer's mid-surface
  the renderer draws its top). Nothing is calibrated on a folded state.
- **Where it is scored.** Pixels inside the folded footprint (E >= 1) whose E is the same over a square of
  2 x `INTERIOR_HALF_PX` + 1 pixels around them (about 1 cm on the table): away from the edges where the count changes,
  where a crease or a flap's rounded edge has a height that no layer count gives. All cloth pixels are reported too.
- **Pass rule (made in Connor's place).** Pooled over the episodes, D == E on at least 90% of the scored pixels.
  Reported next to it: within one layer, per episode, per E, and E in the core of spec 1's target rectangle.

**The reading that decides (decision 029, 3 Dec 2026; made in Connor's place on his answer 3, "Your decision").** Real
folded shirts loft, so the layer count is read from the ORDER of the heights, not from the height divided by a resting
layer's pitch. On each scored folded shirt, the scored pixels are grouped by the mesh's count E (as above); each
group's median rendered height is taken; a pixel matches if its rendered height is closer to its own group's median
than to any other group's (a tie does not match). The check passes if at least 90% of the scored pixels match, pooled
over the shirts, and in every shirt the group medians increase with the count (`order_score`). The heights per count
are reported too (pooled, from 0.5 mm histograms), for the hardware phase's folded-shirt captures to check against a
real shirt. The D == E rule above was the protocol's; it is still computed and reported, and no longer decides.

Reported next to the rule (descriptive; added after a two-episode smoke run, before this run, when the folded stacks
stood taller than resting layers would): the rendered height minus the height E resting layers would show
(z1 + offset + (E - 1) pitch), per E and pooled, from 1 mm histograms.

**What a run decides.** B-layering-depth only when it scored exactly the protocol's shirts, the first `GATE_EPISODES`
fold seeds 20000-20049 each scored, on a clean tree (`depth_gate`); a smoke run of fewer shirts decides nothing, as
the runner records its own smoke runs (PR #17's fourth review). And only when its `--source-run` has a registry line
from a clean tree at the run's robot-sim commit, recording the candidate as it reads now
(`gate_b.source_provenance`; PR #17's fifth review): a dirty or unrecorded fold run decides nothing through it.
`--no-record` prints the gate the run would decide.

**The training cloth (decision 037).** `--cloth emp256_m0.5_2k_mu_mem256` renders that cloth's logged fold episodes
(its first fold chunk holds seeds 20000-20049) the same way. Connor's amendment 3 (4 Dec 2026, decision 036) took the
depth render out of Gate B, so such a run decides nothing (`depth_gate`): it reports the heights per layer count, as
decision 029 did, for Phase D's height randomization and the hardware phase's folded-shirt captures. Its still goes to
media/clips/gate-b-friction-depth-layers.png. The default cloth's runs are as they were.

Writes runs/<run_id>/depth.jsonl (one line per episode), summary.json and, for the figure, figure_<seed>.npz (depth,
E and D of the first scored episode that folds under spec 1's metric, else the first scored one); copies them to
../bimanual-fold-raw/runs/<run_id>/; a colour-mapped still to media/clips/ with a manifest row; one registry line.
Every array is sized by the camera's resolution or the mesh, never by the simulated state.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
import shutil
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "cgl")

import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402

from training.cloth import gate_b, sweep  # noqa: E402
from training.cloth.scene import FLEX_NAME, config_hash, scene_xml, with_overrides  # noqa: E402
from training.cloth.scripted_fold import seeded_garment, start_pose  # noqa: E402
from training.garment import export  # noqa: E402
from training.garment import flat_shirt as fs  # noqa: E402
from training.garment.mesh import BACK, FRONT  # noqa: E402
from training.studies.camera import zed  # noqa: E402
from training.studies.camera.pose import StereoPose  # noqa: E402
from training.studies.camera.sgbm_sim import _cam_quat  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
CAMERA_PATH = REPO_ROOT / "models" / "rig" / "camera.json"
INTERIOR_HALF_PX = 8  # 17 x 17 px window, about 1.1 cm on the table at 0.94 m and f = 1492 px
PASS_SHARE = 0.90  # decision 029: D == E on >= 90% of the scored pixels, pooled
TARGET_CORE_INSET_M = 0.02  # E in spec 1's target rectangle, 2 cm in from its edges
MAX_LAYERS = 32  # histogram bound (a count above it is clipped into the last bin)
EXCESS_EDGES_MM = np.arange(-10.0, 81.0, 1.0)  # bins of h - nominal height of E resting layers (descriptive, not the rule)
ORDER_PASS_SHARE = 0.90  # decision 029 (made in Connor's place): >= 90% of scored pixels closest to their own group's median
HEIGHT_EDGES_MM = np.arange(0.0, 150.5, 0.5)  # bins of the rendered height above the table per E (reported)
GATE_EPISODES = 50  # the protocol's shirts: the first 50 fold episodes, seeds 20000-20049 (`depth_gate`)


def load_camera(path: Path = CAMERA_PATH) -> tuple[StereoPose, zed.Mode, np.ndarray]:
    cam = json.loads(path.read_text())
    p = cam["pose"]
    pose = StereoPose(np.array(p["centre_m"], float), np.array(p["R_world_from_camera"], float), float(p["baseline_m"]))
    mode = zed.MODES[cam["capture"]["resolution"]]
    return pose, mode, zed.intrinsics(mode)


def render_model(mesh, cfg, pose: StereoPose, mode: zed.Mode) -> mujoco.MjModel:
    """The episode's table and garment (no patches, grippers kept) with the ZED left camera, offscreen buffer at HD2K."""
    spec = mujoco.MjSpec.from_string(scene_xml(mesh, with_overrides(cfg, patch_grid=(0, 0))))
    spec.visual.global_.offwidth = mode.width
    spec.visual.global_.offheight = mode.height
    cam = spec.worldbody.add_camera(name="zed_left", pos=list(pose.left), quat=list(_cam_quat(pose.R)))
    px = mode.pixel_um * 1e-6
    cam.resolution = [mode.width, mode.height]
    cam.sensor_size = [mode.width * px, mode.height * px]
    cam.focal_pixel = [mode.focal_px, mode.focal_px]
    cam.principal_pixel = [0.0, 0.0]
    return spec.compile()


def render_depth(model: mujoco.MjModel, positions: np.ndarray, mode: zed.Mode) -> np.ndarray:
    """MuJoCo's depth buffer (m along the optical axis) of the cloth at `positions`, grippers out of view."""
    data = mujoco.MjData(model)
    fid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, FLEX_NAME)
    adr, num = int(model.flex_vertadr[fid]), int(model.flex_vertnum[fid])
    bodies = model.flex_vertbodyid[adr:adr + num]
    data.qpos[export.flex_qpos_addresses(model, FLEX_NAME)] = np.asarray(positions, float) - model.body_pos[bodies]
    data.mocap_pos[:] = np.array([0.0, 0.0, 3.0])  # above the camera, which looks down: behind it
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, mode.height, mode.width) as r:
        r.enable_depth_rendering()
        r.update_scene(data, camera="zed_left")
        return r.render().astype(np.float32)


def layer_count_image(positions: np.ndarray, triangles: np.ndarray, pose: StereoPose, K: np.ndarray,
                      shape: tuple[int, int]) -> np.ndarray:
    """E(p): how many triangles' image projections contain each pixel centre (uint8, saturating at 255)."""
    h, w = shape
    u, v, z = pose.project(np.asarray(positions, float), K, "left")
    out = np.zeros((h, w), dtype=np.int32)
    tri = np.asarray(triangles)
    for a, b, c in tri:
        if z[a] <= 0 or z[b] <= 0 or z[c] <= 0:
            continue
        us, vs = np.array([u[a], u[b], u[c]]), np.array([v[a], v[b], v[c]])
        i0, i1 = max(int(math.ceil(us.min())), 0), min(int(math.floor(us.max())), w - 1)
        j0, j1 = max(int(math.ceil(vs.min())), 0), min(int(math.floor(vs.max())), h - 1)
        if i0 > i1 or j0 > j1:
            continue
        den = (vs[1] - vs[2]) * (us[0] - us[2]) + (us[2] - us[1]) * (vs[0] - vs[2])
        if abs(den) < 1e-12:
            continue
        jj, ii = np.mgrid[j0:j1 + 1, i0:i1 + 1]
        l0 = ((vs[1] - vs[2]) * (ii - us[2]) + (us[2] - us[1]) * (jj - vs[2])) / den
        l1 = ((vs[2] - vs[0]) * (ii - us[2]) + (us[0] - us[2]) * (jj - vs[2])) / den
        inside = (l0 >= 0) & (l1 >= 0) & (1.0 - l0 - l1 >= 0)
        out[j0:j1 + 1, i0:i1 + 1] += inside
    return np.minimum(out, 255).astype(np.uint8)


def calibrate(start_positions: np.ndarray, start_depth: np.ndarray, start_E: np.ndarray, vertex_panel: np.ndarray,
              cam_height: float) -> dict:
    """z1, pitch and render offset from the flat two-layer start state (module docstring)."""
    z = np.asarray(start_positions, float)[:, 2]
    zb = float(np.median(z[vertex_panel == BACK]))
    zf = float(np.median(z[vertex_panel == FRONT]))
    two = start_E == 2
    h = cam_height - start_depth[two].astype(float)
    off = float(np.median(h - zf)) if h.size else float("nan")
    return {"z1_m": zb, "pitch_m": zf - zb, "offset_m": off, "start_pixels_E2": int(two.sum())}


def depth_count(depth: np.ndarray, cal: dict, cam_height: float) -> np.ndarray:
    """D(p) = 1 + round((h - offset - z1) / pitch), clipped to 0..255 (0 on the table)."""
    h = cam_height - depth.astype(np.float64)
    d = 1.0 + np.rint((h - cal["offset_m"] - cal["z1_m"]) / cal["pitch_m"])
    return np.clip(d, 0, 255).astype(np.uint8)


def interior_mask(E: np.ndarray, half: int = INTERIOR_HALF_PX) -> np.ndarray:
    """Cloth pixels (E >= 1) whose E is constant over the (2 half + 1)^2 square around them."""
    size = 2 * half + 1
    lo = ndimage.minimum_filter(E, size=size, mode="nearest")
    hi = ndimage.maximum_filter(E, size=size, mode="nearest")
    return (E >= 1) & (lo == hi)


def target_core_mask(mesh, pose: StereoPose, K: np.ndarray, shape: tuple[int, int], inset: float = TARGET_CORE_INSET_M) -> np.ndarray:
    """Pixels whose table point lies in spec 1's target rectangle (episode's starting frame) inset by `inset`."""
    h, w = shape
    rect = fs.target_rect(mesh.params)
    sp = start_pose(mesh)
    jj, ii = np.mgrid[0:h, 0:w]
    rays = np.stack([(ii - K[0, 2]) / K[0, 0], (jj - K[1, 2]) / K[1, 1], np.ones_like(ii, dtype=float)], axis=-1)
    dirs = rays @ pose.R.T
    o = pose.left
    t = -o[2] / dirs[..., 2]
    xw, yw = o[0] + t * dirs[..., 0], o[1] + t * dirs[..., 1]
    c, s = math.cos(sp.yaw), math.sin(sp.yaw)
    dx, dy = xw - sp.x, yw - sp.y
    xs, ys = c * dx + s * dy, -s * dx + c * dy
    x0, y0, x1, y1 = rect.xmin + inset, rect.ymin + inset, rect.xmax - inset, rect.ymax - inset
    return (xs >= x0) & (xs <= x1) & (ys >= y0) & (ys <= y1)


def excess_histogram(h: np.ndarray, E: np.ndarray, interior: np.ndarray, cal: dict) -> np.ndarray:
    """Counts [E, bin] of the rendered height minus the height E resting layers would show (z1 + offset + (E - 1) pitch),
    in mm, on the scored pixels; bin 0 and the last bin hold everything below and above EXCESS_EDGES_MM."""
    e = np.minimum(E[interior].astype(int), MAX_LAYERS)
    nominal = cal["z1_m"] + cal["offset_m"] + (e - 1) * cal["pitch_m"]
    x = (h[interior].astype(float) - nominal) * 1000.0
    b = np.searchsorted(EXCESS_EDGES_MM, x, side="right")  # 0: below the first edge; len(edges): at or above the last
    out = np.zeros((MAX_LAYERS + 1, len(EXCESS_EDGES_MM) + 1), dtype=np.int64)
    np.add.at(out, (e, b), 1)
    return out


def _hist_quantile(counts: np.ndarray, q: float) -> float | None:
    """Quantile of an excess histogram row (bin centres; the open end bins read as their edge)."""
    n = int(counts.sum())
    if not n:
        return None
    k = int(np.searchsorted(np.cumsum(counts), q * n, side="left"))
    if k == 0:
        return float(EXCESS_EDGES_MM[0])
    if k >= len(EXCESS_EDGES_MM):
        return float(EXCESS_EDGES_MM[-1])
    return float(EXCESS_EDGES_MM[k - 1] + 0.5)


def score(E: np.ndarray, D: np.ndarray, interior: np.ndarray) -> dict:
    cloth = E >= 1
    out = {}
    for name, m in (("interior", interior), ("cloth", cloth)):
        n = int(m.sum())
        out[name] = {"pixels": n, "equal": int((D[m] == E[m]).sum()),
                     "within_1": int((np.abs(D[m].astype(int) - E[m].astype(int)) <= 1).sum())}
    hist = np.zeros((MAX_LAYERS + 1, MAX_LAYERS + 1), dtype=np.int64)  # [E, D] on the interior pixels
    e, d = np.minimum(E[interior], MAX_LAYERS), np.minimum(D[interior], MAX_LAYERS)
    np.add.at(hist, (e.astype(int), d.astype(int)), 1)
    out["confusion_E_D"] = hist
    return out


def order_score(h: np.ndarray, E: np.ndarray, interior: np.ndarray) -> dict:
    """Decision 029's depth reading on one folded shirt: the scored pixels grouped by the mesh's count E, each group's
    median rendered height h (m), and how many pixels lie closer to their own group's median than to any other group's
    (strictly; with one group, every pixel matches). `medians_increase`: the medians rise strictly with E. Memory: a few
    arrays the size of the scored pixels; the groups are looped over (at most 256)."""
    e = E[interior].astype(np.int64)
    x = h[interior].astype(np.float64)
    groups = np.unique(e)
    med = np.array([float(np.median(x[e == g])) for g in groups])
    own = np.empty_like(x)
    other = np.full_like(x, np.inf)
    for g, m in zip(groups, med):
        d = np.abs(x - m)
        mine = e == g
        own[mine] = d[mine]
        np.minimum(other, np.where(mine, np.inf, d), out=other)
    match = own < other
    per = [{"E": int(g), "pixels": int((e == g).sum()), "match": int(match[e == g].sum()), "median_mm": float(m * 1000.0)}
           for g, m in zip(groups, med)]
    return {"pixels": int(x.size), "match": int(match.sum()), "groups": per,
            "medians_increase": bool(np.all(np.diff(med) > 0)) if med.size else False}


def height_histogram(h: np.ndarray, E: np.ndarray, interior: np.ndarray) -> dict[int, list[int]]:
    """{E: counts} of the rendered height above the table (mm) on the scored pixels, HEIGHT_EDGES_MM bins; the first and
    last bins hold everything below and above the edges (sized by the constants)."""
    e = np.minimum(E[interior].astype(int), MAX_LAYERS)
    b = np.searchsorted(HEIGHT_EDGES_MM, h[interior].astype(float) * 1000.0, side="right")
    out = np.zeros((MAX_LAYERS + 1, len(HEIGHT_EDGES_MM) + 1), dtype=np.int64)
    np.add.at(out, (e, b), 1)
    return {int(k): out[k].tolist() for k in range(out.shape[0]) if out[k].any()}


def _height_quantile(counts: np.ndarray, q: float) -> float | None:
    n = int(counts.sum())
    if not n:
        return None
    k = int(np.searchsorted(np.cumsum(counts), q * n, side="left"))
    if k == 0:
        return float(HEIGHT_EDGES_MM[0])
    if k >= len(HEIGHT_EDGES_MM):
        return float(HEIGHT_EDGES_MM[-1])
    return float(HEIGHT_EDGES_MM[k - 1] + 0.25)


def summarize_order(recs: list[dict]) -> dict:
    """Decision 029's depth reading pooled over the scored shirts (`order_score` per shirt), with the heights per count."""
    ok = [r for r in recs if not r.get("error") and r.get("order")]
    pix = sum(r["order"]["pixels"] for r in ok)
    match = sum(r["order"]["match"] for r in ok)
    inc = sum(1 for r in ok if r["order"]["medians_increase"])
    share = match / pix if pix else float("nan")
    per_ep = [r["order"]["match"] / r["order"]["pixels"] for r in ok if r["order"]["pixels"]]
    hist: dict[int, np.ndarray] = {}
    for r in ok:
        for k, v in (r.get("height_hist_mm") or {}).items():
            hist[int(k)] = hist.get(int(k), 0) + np.asarray(v, dtype=np.int64)
    per_e = {}
    for r in ok:
        for g in r["order"]["groups"]:
            d = per_e.setdefault(g["E"], {"pixels": 0, "match": 0, "shirts": 0})
            d["pixels"] += g["pixels"]
            d["match"] += g["match"]
            d["shirts"] += 1
    for k, d in per_e.items():
        d["share_match"] = d["match"] / d["pixels"] if d["pixels"] else None
        c = hist.get(k)
        d["height_mm"] = ({"p10": _height_quantile(c, 0.1), "median": _height_quantile(c, 0.5), "p90": _height_quantile(c, 0.9)}
                          if c is not None else None)
    return {"rule": "order of heights (decision 029, made in Connor's place on his answer 3)", "shirts": len(ok),
            "pixels": pix, "match": match, "share_match": share, "shirts_medians_increase": inc,
            "per_episode_share_match": {"min": min(per_ep) if per_ep else None,
                                        "median": float(np.median(per_ep)) if per_ep else None,
                                        "below_0.9": int(sum(v < ORDER_PASS_SHARE for v in per_ep))},
            "per_E": dict(sorted(per_e.items())), "pass_share": ORDER_PASS_SHARE,
            "passes": bool(ok) and share >= ORDER_PASS_SHARE and inc == len(ok)}


def episode_depth(seed: int, traj: Path, pose: StereoPose, mode: zed.Mode, K: np.ndarray, keep: bool = False,
                  cloth: str = gate_b.GATE_CONFIG) -> dict:
    """Calibrate on the start state, render the final state, count layers both ways and score them."""
    cfg, _, _ = gate_b.gate_scene(seed, cloth)
    mesh = seeded_garment(seed, mesh_config=sweep.candidate_mesh(cloth))
    z = np.load(traj)
    phases = [str(p) for p in z["phases"]]
    if "start_settle" not in phases or "final_settle" not in phases:
        return {"seed": seed, "error": f"trajectory log lacks start or final state: {phases}"}
    x0 = z["positions"][phases.index("start_settle")].astype(float)
    x1 = z["positions"][phases.index("final_settle")].astype(float)
    model = render_model(mesh, cfg, pose, mode)
    shape = (mode.height, mode.width)
    cam_h = float(pose.left[2])
    d0 = render_depth(model, x0, mode)
    E0 = layer_count_image(x0, mesh.triangles, pose, K, shape)
    cal = calibrate(x0, d0, E0, mesh.vertex_panel, cam_h)
    d1 = render_depth(model, x1, mode)
    E1 = layer_count_image(x1, mesh.triangles, pose, K, shape)
    D1 = depth_count(d1, cal, cam_h)
    inner = interior_mask(E1)
    sc = score(E1, D1, inner)
    core = target_core_mask(mesh, pose, K, shape) & (E1 >= 1)
    ecore = E1[core]
    h1 = cam_h - d1.astype(np.float64)
    exc = excess_histogram(h1, E1, inner, cal)
    order = order_score(h1, E1, inner)
    rec = {"seed": seed, "error": None, "calibration": cal, "start_D_equals_E_on_E2": float(np.mean(depth_count(d0, cal, cam_h)[E0 == 2] == 2)),
           "interior": sc["interior"], "cloth": sc["cloth"], "confusion_E_D": sc["confusion_E_D"].tolist(),
           "excess_hist_mm": {"edges": [float(EXCESS_EDGES_MM[0]), float(EXCESS_EDGES_MM[-1])], "counts": exc.tolist()},
           "excess_median_mm": _hist_quantile(exc.sum(axis=0), 0.5),
           "target_core": {"pixels": int(core.sum()), "E_median": float(np.median(ecore)) if ecore.size else None,
                           "E_mode": int(np.bincount(ecore).argmax()) if ecore.size else None,
                           "E_share_8": float(np.mean(ecore == 8)) if ecore.size else None,
                           "D_equals_E": float(np.mean(D1[core] == ecore)) if ecore.size else None},
           "stack_height_max_mm": float((cam_h - d1[E1 >= 1].astype(float)).max() * 1000) if (E1 >= 1).any() else None,
           "order": order, "height_hist_mm": height_histogram(h1, E1, inner)}
    if keep:
        rec["_arrays"] = {"depth": d1, "E": E1, "D": D1, "interior": inner, "core": core, "start_depth": d0, "start_E": E0}
    return rec


def summarize(recs: list[dict]) -> dict:
    ok = [r for r in recs if not r.get("error")]
    tot = {k: sum(r["interior"][k] for r in ok) for k in ("pixels", "equal", "within_1")}
    cl = {k: sum(r["cloth"][k] for r in ok) for k in ("pixels", "equal", "within_1")}
    conf = np.sum([np.array(r["confusion_E_D"]) for r in ok], axis=0) if ok else np.zeros((MAX_LAYERS + 1,) * 2, int)
    exc = np.sum([np.array(r["excess_hist_mm"]["counts"]) for r in ok], axis=0) if ok else np.zeros((MAX_LAYERS + 1, len(EXCESS_EDGES_MM) + 1), int)
    per_e = {int(e): {"pixels": int(conf[e].sum()), "equal": int(conf[e, e]), "D_mean": float((conf[e] * np.arange(conf.shape[1])).sum() / conf[e].sum()),
                      "excess_median_mm": _hist_quantile(exc[e], 0.5)}
             for e in range(1, conf.shape[0]) if conf[e].sum()}
    share = tot["equal"] / tot["pixels"] if tot["pixels"] else float("nan")
    per_ep = [r["interior"]["equal"] / r["interior"]["pixels"] for r in ok if r["interior"]["pixels"]]
    return {
        "episodes": len(recs), "scored": len(ok), "errors": [r["seed"] for r in recs if r.get("error")],
        "interior": {**tot, "share_equal": share, "share_within_1": tot["within_1"] / tot["pixels"] if tot["pixels"] else None},
        "cloth": {**cl, "share_equal": cl["equal"] / cl["pixels"] if cl["pixels"] else None,
                  "share_within_1": cl["within_1"] / cl["pixels"] if cl["pixels"] else None},
        "per_episode_share_equal": {"min": min(per_ep) if per_ep else None, "median": float(np.median(per_ep)) if per_ep else None,
                                    "below_0.9": int(sum(v < PASS_SHARE for v in per_ep))},
        "per_E": per_e,
        "excess_mm": {"median": _hist_quantile(exc.sum(axis=0), 0.5), "p10": _hist_quantile(exc.sum(axis=0), 0.1),
                      "p90": _hist_quantile(exc.sum(axis=0), 0.9),
                      "note": "rendered height minus the height of E resting layers on the scored pixels (descriptive)"},
        "calibration": {k: [float(np.min([r["calibration"][k] for r in ok])), float(np.max([r["calibration"][k] for r in ok]))]
                        for k in ("z1_m", "pitch_m", "offset_m")} if ok else {},
        "start_check_min": float(min(r["start_D_equals_E_on_E2"] for r in ok)) if ok else None,
        "target_core_E_mode": [r["target_core"]["E_mode"] for r in ok],
        "pass_share": PASS_SHARE,
        "passes": bool(ok) and share >= PASS_SHARE,
    }


def _still(depth: np.ndarray, E: np.ndarray, D: np.ndarray, cam_h: float, path: Path) -> None:
    """A colour-mapped height image beside the two layer counts, side by side (for media/clips)."""
    h = np.clip((cam_h - depth.astype(float)) / 0.03, 0, 1)
    def cm(a):
        return cv2.applyColorMap((np.clip(a, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    tiles = [cm(h), cm(E / 12.0), cm(D / 12.0)]
    tiles = [cv2.resize(t, (736, 414), interpolation=cv2.INTER_AREA) for t in tiles]
    for t, label in zip(tiles, ("height above table (0-30 mm)", "layers from the mesh (E)", "layers from depth (D)")):
        cv2.putText(t, label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(path), np.hstack(tiles))


def depth_gate(recs: list[dict], dirty: bool, source_ok: bool, cloth: str = gate_b.GATE_CONFIG) -> str | None:
    """The gate a depth run decides: B-layering-depth when its records are exactly the first `GATE_EPISODES` fold seeds
    (20000-20049), each scored (no render error), on a clean tree, from a source run that can stand behind a gate
    (`source_ok`: `gate_b.source_provenance`, registered clean at the same robot-sim commit and candidate; PR #17's fifth
    review); else None. A run that skipped an errored shirt scored the next seed in its place, so it is not the
    protocol's set. On the training cloth never: amendment 3 (decision 036) took the depth render out of Gate B."""
    if cloth != gate_b.GATE_CONFIG:
        return None
    lo = gate_b.STAGES["fold"][0]
    full = ([int(r["seed"]) for r in recs] == list(range(lo, lo + GATE_EPISODES))
            and not any(r.get("error") for r in recs))
    return "B-layering-depth" if full and not dirty and source_ok else None


def main(argv: list[str] | None = None) -> int:
    from tools.robot_sim import run_record_fields

    ap = argparse.ArgumentParser(description="Gate B depth render and layer count (decision 029).")
    ap.add_argument("--source-run", required=True, help="the Gate B fold run whose trajectory logs to read")
    ap.add_argument("--cloth", choices=gate_b.CLOTHS, default=gate_b.GATE_CONFIG,
                    help="the cloth the source run ran (the training cloth: reported, no gate; decision 036, amendment 3)")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--no-record", action="store_true")
    ap.add_argument("--supersedes", default=None)
    args = ap.parse_args(argv)
    cloth = args.cloth
    friction = cloth != gate_b.GATE_CONFIG
    by_cloth = {"cloth": cloth} if friction else {}  # the default cloth's calls are as they were
    src = REPO_ROOT / "runs" / args.source_run
    if not src.exists():
        raw = sweep._raw_root()
        src = raw / "runs" / args.source_run if raw else src
    lines = [json.loads(x) for x in (src / "episodes.jsonl").read_text().splitlines()]
    seeds = sorted(int(r["seed"]) for r in lines if r.get("kind") == "fold" and (src / "traj" / f"{r['seed']}.npz").exists())
    folds = {int(r["seed"]): bool(r.get("metric", {}).get("success")) for r in lines}
    pose, mode, K = load_camera()
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + "-B-gate-depth"
    rec_fields = run_record_fields(REPO_ROOT)
    out = REPO_ROOT / "runs" / run_id
    out.mkdir(parents=True, exist_ok=True)
    power = {"start": sweep.power_state()}  # a timed run: on battery the same work ran 15-17% slower (flex study 3.9)
    t0 = time.perf_counter()
    recs, fig_seed = [], None
    with (out / "depth.jsonl").open("w") as f:
        for s in seeds:
            if len([r for r in recs if not r.get("error")]) >= args.episodes:
                break
            want_fig = fig_seed is None and folds.get(s, False)
            r = episode_depth(s, src / "traj" / f"{s}.npz", pose, mode, K, keep=want_fig, **by_cloth)
            arr = r.pop("_arrays", None)
            if arr is not None and not r.get("error"):
                fig_seed = s
                np.savez_compressed(out / f"figure_{s}.npz", **arr, cam_height=float(pose.left[2]), calibration=json.dumps(r["calibration"]))
            r["folds"] = folds.get(s)
            recs.append(r)
            f.write(json.dumps(r, default=float, separators=(",", ":")) + "\n")
            f.flush()
            o = r.get("order") or {}
            print(f"seed {s}: interior {r.get('interior')} order {o.get('match')}/{o.get('pixels')} "
                  f"increase={o.get('medians_increase')} core {r.get('target_core')}", flush=True)
    if fig_seed is None:  # no fold among them: the first scored episode
        s = next(r["seed"] for r in recs if not r.get("error"))
        arr = episode_depth(s, src / "traj" / f"{s}.npz", pose, mode, K, keep=True, **by_cloth).pop("_arrays")
        fig_seed = s
        np.savez_compressed(out / f"figure_{s}.npz", **arr, cam_height=float(pose.left[2]))
    wall = time.perf_counter() - t0
    power["end"] = sweep.power_state()
    prov = gate_b.source_provenance([args.source_run], rec_fields["robot_sim_commit"], REPO_ROOT / "experiments" / "registry.jsonl",
                                    **by_cloth)
    summary = {**summarize(recs), "order": summarize_order(recs), "figure_seed": fig_seed, "source_run": args.source_run,
               "source_run_provenance": prov,
               "reading": "decision 029: `order` decides (made in Connor's place on his answer 3); `passes` is the protocol's "
                          "D == E rule, reported"}
    if friction:
        summary["reading"] = ("reported only: Connor's amendment 3 (4 Dec 2026, decision 036) took the depth render out of "
                              "Gate B; the heights per layer count (`order.per_E`) are the report, and decision 029's "
                              "order rule and the protocol's D == E rule are computed as before, deciding nothing")
        summary["cloth"] = cloth
    (out / "summary.json").write_text(json.dumps({"run_id": run_id, "summary": summary, "wall_s": wall, "power": power},
                                                 indent=1, default=float) + "\n")
    print(json.dumps(summary, indent=1, default=float)[:4000])
    gate = depth_gate(recs, rec_fields["dirty"], prov["ok"], cloth)
    print(json.dumps({"gate": gate, "dirty": rec_fields["dirty"], "source_run": prov["problems"] or "ok"}))
    if args.no_record:
        return 0
    clip_rel = "media/clips/gate-b-friction-depth-layers.png" if friction else "media/clips/gate-b-depth-layers.png"
    clip = REPO_ROOT / clip_rel
    z = np.load(out / f"figure_{fig_seed}.npz")
    _still(z["depth"], z["E"], z["D"], float(z["cam_height"]), clip)
    cfg = {"source_run": args.source_run, "episodes": args.episodes, "camera": "models/rig/camera.json (ZED Mini left, HD2K, prior intrinsics)",
           "interior_half_px": INTERIOR_HALF_PX, "pass_share": PASS_SHARE, "order_pass_share": ORDER_PASS_SHARE,
           "reading": "order of heights (decision 029)", "target_core_inset_m": TARGET_CORE_INSET_M,
           "candidate": cloth, "calibration": "per episode, on its own flat start state (module docstring)"}
    if friction:
        cfg["reading"] = "heights per layer count, reported (decision 036, amendment 3: no depth gate)"
    line = {
        "run_id": run_id, "date": now.isoformat(timespec="seconds"), "kind": "eval", "phase": "B",
        "gate": gate, **rec_fields, "config_hash": config_hash(cfg), "config": cfg,
        "seeds": [r["seed"] for r in recs], "wall_time_s": round(wall, 1), "power": power, "metrics": summary,
        "logs": [f"runs/{run_id}/depth.jsonl", f"runs/{run_id}/summary.json", f"runs/{run_id}/figure_{fig_seed}.npz",
                 f"../bimanual-fold-raw/runs/{run_id}/"],
        "media": [clip_rel],
        **({"supersedes": args.supersedes} if args.supersedes else {}),
        "notes": (f"Gate B depth render of the folded shirt (decision 029): the first {len(recs)} fold episodes of {args.source_run}, "
                  "ZED Mini left at HD2K; the layer count read from the order of heights (decision 029's reading, made in "
                  "Connor's place) and, reported, from height over a resting layer's pitch (the protocol's D == E rule)"
                  + ("." if gate else "; decides nothing (" + ("dirty tree" if rec_fields["dirty"] else
                                                               "; ".join(prov["problems"]) if not prov["ok"] else
                                                               "not the protocol's 50 fold shirts, each scored") + ")."))
                 if not friction else
                 (f"Heights per layer count of the training cloth {cloth} (decision 037): depth renders of the first "
                  f"{len(recs)} folded shirts of {args.source_run}, ZED Mini left at HD2K, as decision 029 rendered them; "
                  "reported, no gate (Connor's amendment 3, 4 Dec 2026, decision 036)."
                  + ("" if prov["ok"] else " Source run: " + "; ".join(prov["problems"]) + ".")),
    }
    with (REPO_ROOT / "experiments" / "registry.jsonl").open("a") as f:
        f.write(json.dumps(line, separators=(",", ":"), default=float) + "\n")
    with (REPO_ROOT / "media" / "manifest.csv").open("a", newline="") as f:
        csv.writer(f).writerow([clip_rel, now.date().isoformat(), run_id, rec_fields["bimanual_fold_commit"],
                                rec_fields["robot_sim_commit"], f"Gate B fold episode, flex {cloth}, seed {fig_seed}",
                                "ZED Mini left (HD2K, prior intrinsics)",
                                f"Depth render of a folded shirt (seed {fig_seed}): height above the table, the mesh's layer count and the count read from depth (2208x414 still)"])
    raw = sweep._raw_root()
    if raw is not None:
        shutil.copytree(out, raw / "runs" / run_id)
    print(f"wrote runs/{run_id}/, registry line {run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
