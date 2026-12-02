"""Planning joint-limit priors for the AM-ARM200 from a self-collision and ground sweep.

The URDF limits are the SolidWorks exporter's placeholder +-3.14 rad. This study
derives planning limits from the CAD geometry with native MuJoCo kinematics:

Geometry. Each link mesh (models/am-arm200-left/assets, metres) is voxelised at
VOXEL_M with per-shell ray parity, and eroded by one voxel. Shells with negative
signed volume face inwards (voids) and stay empty. A link pair "overlaps" when
shell points of one link's eroded interior fall inside the other's eroded
interior, i.e. the solids interpenetrate by more than about one to two voxels.
Convex hulls (what MuJoCo collides for meshes) are not used: the brackets are
concave and their hulls overlap at q = 0 already (MuJoCo hull contacts of up to
40 mm penetration between neighbouring links at q = 0). The CAD export puts the
gripper servo in the wrist_yaw link, although its shaft is the gripper axis and
it rides on Fixed_Jaw (tools/servo_shells.py); Arm moves it, with every wrist_yaw
shell within REASSIGN_RADIUS_MM of its shaft (case, shaft, horns), onto Fixed_Jaw.

Stage 1, mechanical stops. The relative pose of a joint's parent and child
bodies depends on that joint alone, so each joint is swept from 0 in
STEP_DEG steps in both directions and stops at the last angle before more
than N_MIN overlap points appear between the two bodies. Points within
HUB_RADIUS_M of the joint axis are ignored: printed parts mate on the servo
horns with no clearance in the CAD. An onset counts as a stop only if the
overlap at least doubles over the next CONFIRM_DEG and does not shrink over the
two CONFIRM_DEG steps after that, as a solid entering another does
(stop_onset_points in the output: the onset count and the counts 5, 10 and 15
deg further). Every rejected onset is recorded per joint and side
(rejected_onsets: count, largest overlap, angle range per link pair, the first
three). With this geometry the sweep rejects no onset. The first run
(20261201-184009-A-joint-limit-sweep) filled voids and left the gripper servo in
wrist_yaw; it rejected 256 (lower) and 275 (upper) wrist_roll onsets and none
elsewhere. They came from those two artifacts: the gripper servo staying still
while the Fixed_Jaw that holds it rolled (wrist_yaw/Fixed_Jaw, -180 to -79.5 deg
and 43 to 180 deg, up to 312 points), and a 4 x 10 x 10 mm void shell in
wrist_yaw filled as a solid that the camera crossed (wrist_yaw/camera, -29.5 to
-3 deg, up to 56 points); tests/test_joint_limits.py reproduces both.

Stage 2, projection of the free space. N_SAMPLES joint vectors are drawn
uniformly inside the stage-1 stops (seed SEED). A sample is free if no
non-adjacent link pair overlaps (N_MIN points) and no point of any moving link
is below the base's support plane z = 0. For each joint, the range of its
values over free samples bounds where the joint can usefully go.

Planning limit = (stage-1 stop range intersected with the stage-2 projection,
clipped to the servo's +-3.14 rad encoder range) shrunk by MARGIN_RAD at each
end. These are PRIORS; the hardware phase refines them.

Usage:
    python -m tools.joint_limit_sweep [--samples N] [--workers K] [--no-record]
writes models/joint-limits.json, a log under runs/<run_id>/ and appends a
line to experiments/registry.jsonl.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import multiprocessing as mp
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

from tools import robot_sim, servo_shells
from tools.arm_model import (
    JOINTS,
    LINKS,
    asset_dir,
    compile_arm,
    mesh_mass_properties,
    shell_ids,
    stl_triangles,
    urdf_path,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "models" / "joint-limits.json"

VOXEL_M = 0.001
HUB_RADIUS_M = 0.025
N_MIN = 20
STEP_DEG = 0.5
CONFIRM_DEG = 5.0
MARGIN_RAD = 0.1
REASSIGN_RADIUS_MM = 28.0  # gripper-servo parts lie within 25 mm of its shaft; the next shell (wrist-roll horn) is 33 mm away
SERVO_RANGE_RAD = 3.14  # profile simJointRange and URDF limit; 12-bit encoder about the zero tick
N_SAMPLES = 20000
SEED = 0  # training-range integer seed (experiments/heldout_seeds.json); not an evaluation seed
GROUND_Z = 0.0
SIDE = "left"  # the right arm is a renamed copy (decision 002, joint-check.txt), so its limits are identical

CONFIG = {
    "voxel_m": VOXEL_M,
    "hub_radius_m": HUB_RADIUS_M,
    "n_min_points": N_MIN,
    "step_deg": STEP_DEG,
    "confirm_deg": CONFIRM_DEG,
    "margin_rad": MARGIN_RAD,
    "servo_range_rad": SERVO_RANGE_RAD,
    "samples": N_SAMPLES,
    "seed": SEED,
    "ground_z_m": GROUND_Z,
    "reassign_radius_mm": REASSIGN_RADIUS_MM,
    "voids_filled": False,
    "model": "models/am-arm200-left/am-arm200-left.urdf",
}


# ---------------------------------------------------------------------------
# Voxel geometry
# ---------------------------------------------------------------------------


def voxelize(tris: np.ndarray, h: float, fill_voids: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Occupancy grid (bool) and its origin; each closed shell is filled by z-ray parity.

    Shells with negative signed volume (inward-facing: voids) are not filled unless
    fill_voids (the behaviour of run 20261201-184009-A-joint-limit-sweep). A void inside a
    solid stays filled by the solid's own parity, which errs towards contact.
    """
    pts = tris.reshape(-1, 3)
    lo = pts.min(0) - h
    shape = np.ceil((pts.max(0) + h - lo) / h).astype(int)
    shell = shell_ids(tris)
    a_, b_, c_ = tris[:, 0], tris[:, 1], tris[:, 2]
    det = np.einsum("ij,ij->i", a_, np.cross(b_, c_))
    shell_vol = np.bincount(shell, weights=det)
    keep = (shell_vol[shell] > 0) | fill_voids
    tris, shell = tris[keep], shell[keep]
    x0 = lo[0] + 0.5 * h + 1.234567e-7  # jitter keeps rays off shared edges
    y0 = lo[1] + 0.5 * h + 2.345678e-7
    p = tris[:, :, :2]
    mn, mx = p.min(1), p.max(1)
    i0 = np.ceil((mn[:, 0] - x0) / h).astype(int)
    i1 = np.floor((mx[:, 0] - x0) / h).astype(int)
    j0 = np.ceil((mn[:, 1] - y0) / h).astype(int)
    j1 = np.floor((mx[:, 1] - y0) / h).astype(int)
    ni, nj = np.maximum(i1 - i0 + 1, 0), np.maximum(j1 - j0 + 1, 0)
    cnt = ni * nj
    t = np.repeat(np.arange(len(tris)), cnt)
    off = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    ii = i0[t] + off // nj[t]
    jj = j0[t] + off % nj[t]
    px, py = x0 + ii * h, y0 + jj * h
    a, b, c = tris[t, 0], tris[t, 1], tris[t, 2]
    d = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    ok = np.abs(d) > 1e-18
    dd = np.where(ok, d, 1.0)
    l1 = ((b[:, 1] - c[:, 1]) * (px - c[:, 0]) + (c[:, 0] - b[:, 0]) * (py - c[:, 1])) / dd
    l2 = ((c[:, 1] - a[:, 1]) * (px - c[:, 0]) + (a[:, 0] - c[:, 0]) * (py - c[:, 1])) / dd
    l3 = 1 - l1 - l2
    hit = ok & (l1 >= 0) & (l2 >= 0) & (l3 >= 0)
    z = (l1 * a[:, 2] + l2 * b[:, 2] + l3 * c[:, 2])[hit]
    sh, ii, jj = shell[t[hit]], ii[hit], jj[hit]
    order = np.lexsort((z, jj, ii, sh))
    sh, ii, jj, z = sh[order], ii[order], jj[order], z[order]
    grid = np.zeros(shape, bool)
    key = (sh.astype(np.int64) * shape[0] + ii) * shape[1] + jj
    starts = np.r_[0, np.nonzero(np.diff(key))[0] + 1]
    ends = np.r_[starts[1:], len(key)]
    for s, e in zip(starts, ends):
        n = (e - s) // 2 * 2  # an odd count (ray grazing an edge) drops its last crossing
        for m in range(s, s + n, 2):
            k0 = int(np.ceil((z[m] - lo[2]) / h - 0.5))
            k1 = int(np.floor((z[m + 1] - lo[2]) / h - 0.5))
            if k1 >= k0:
                grid[ii[s], jj[s], k0 : k1 + 1] = True
    return grid, lo


class LinkGeom:
    """Eroded occupancy grid of one link and the shell points of that eroded solid."""

    def __init__(self, tris: np.ndarray, h: float, fill_voids: bool = False):
        grid, lo = voxelize(tris, h, fill_voids)
        self.h = h
        self.lo = lo
        self.grid = ndimage.binary_erosion(grid)
        shell = self.grid & ~ndimage.binary_erosion(self.grid)
        self.pts = lo + (np.argwhere(shell) + 0.5) * h
        self.center = self.pts.mean(0)
        self.radius = float(np.linalg.norm(self.pts - self.center, axis=1).max()) + h

    def inside(self, p: np.ndarray) -> np.ndarray:
        idx = np.floor((p - self.lo) / self.h).astype(int)
        ok = np.all((idx >= 0) & (idx < self.grid.shape), axis=1)
        out = np.zeros(len(p), bool)
        i = idx[ok]
        out[ok] = self.grid[i[:, 0], i[:, 1], i[:, 2]]
        return out


# ---------------------------------------------------------------------------
# Arm: MuJoCo kinematics + link geometry
# ---------------------------------------------------------------------------


class Arm:
    """Voxel geometry of the arm's links, posed by native MuJoCo kinematics.

    reassign=True moves each servo that the CAD export put in the wrong link (one that is
    neither body of the joint it drives, tools/servo_shells.py: the gripper servo in
    wrist_yaw) onto the parent body of its joint, with every wrist_yaw shell whose
    bounding-box centre lies within REASSIGN_RADIUS_MM of its shaft (case, shaft, horns).
    """

    def __init__(self, side: str = SIDE, h: float = VOXEL_M, reassign: bool = True):
        self.side = side
        self.model = compile_arm(side, "box")
        self.data = mujoco.MjData(self.model)
        p = f"{side}_"
        self.joint_names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(self.model.njnt)]
        assert [n[len(p):] for n in self.joint_names] == list(JOINTS), self.joint_names
        root = ET.parse(urdf_path(side)).getroot()
        # URDF link -> (MuJoCo body, fixed offset). MuJoCo fuses the base into the world
        # body and the camera into Fixed_Jaw.
        cam = [j for j in root.findall("joint") if j.get("type") == "fixed"][0]
        o = cam.find("origin")
        t_cam = np.eye(4)
        t_cam[:3, :3] = Rotation.from_euler("xyz", [float(x) for x in o.get("rpy").split()]).as_matrix()
        t_cam[:3, 3] = [float(x) for x in o.get("xyz").split()]
        self.link_body: dict[str, tuple[int, np.ndarray]] = {}
        for link in LINKS:
            name = p + link
            if link == "Base":
                self.link_body[link] = (0, np.eye(4))
            elif link == "camera":
                bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, p + "Fixed_Jaw")
                self.link_body[link] = (bid, t_cam)
            else:
                self.link_body[link] = (mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name), np.eye(4))
        tris = {link: stl_triangles((asset_dir(side) / f"{p}{link}.STL").read_bytes()) for link in LINKS}
        self.links: list[str] = list(LINKS)
        self.moved: dict[str, dict] = {}
        if reassign:
            self._reassign_servos(tris)
        self.geom = {link: LinkGeom(tris[link], h) for link in self.links}
        # Rigid groups = MuJoCo bodies. Adjacent groups share a revolute joint.
        self.group = {link: self.link_body[link][0] for link in self.links}
        self.joint_bodies = []  # (parent body, child body, joint id)
        for jid in range(self.model.njnt):
            child = int(self.model.jnt_bodyid[jid])
            self.joint_bodies.append((int(self.model.body_parentid[child]), child, jid))
        adjacent = {frozenset((a, b)) for a, b, _ in self.joint_bodies}
        self.nonadjacent_pairs = [
            (la, lb)
            for i, la in enumerate(self.links)
            for lb in self.links[i + 1 :]
            if self.group[la] != self.group[lb] and frozenset((self.group[la], self.group[lb])) not in adjacent
        ]

    def _reassign_servos(self, tris: dict[str, np.ndarray]) -> None:
        assert self.side == servo_shells.CAD_LINK_SIDE
        self.data.qpos[:] = 0
        mujoco.mj_kinematics(self.model, self.data)

        def frame(bid: int, off: np.ndarray) -> np.ndarray:
            t = np.eye(4)
            t[:3, :3] = self.data.xmat[bid].reshape(3, 3)
            t[:3, 3] = self.data.xpos[bid]
            return t @ off

        for s in servo_shells.find_servos():
            if s.on_joint_body or not s.joint:
                continue
            jid = JOINTS.index(s.joint)
            host = int(self.model.body_parentid[self.model.jnt_bodyid[jid]])
            t = tris[s.link]
            lab = shell_ids(t)
            sel = np.zeros(len(t), bool)
            n = 0
            for i in np.unique(lab):
                pts = t[lab == i].reshape(-1, 3)
                centre_mm = (pts.max(0) + pts.min(0)) / 2 * 1000
                if np.linalg.norm(centre_mm - s.shaft.center_mm) <= REASSIGN_RADIUS_MM:
                    sel |= lab == i
                    n += 1
            name = f"{s.joint}_servo"
            bid, off = self.link_body[s.link]
            self.link_body[name] = (host, np.linalg.inv(frame(host, np.eye(4))) @ frame(bid, off))
            tris[name], tris[s.link] = t[sel], t[~sel]
            self.links.append(name)
            host_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, host) or "world"
            self.moved[name] = {
                "from_link": s.link,
                "to_body": host_name[len(self.side) + 1 :],
                "shells": n,
                "volume_cm3": round(float(sum(mesh_mass_properties(t[lab == i]).volume_m3 for i in np.unique(lab[sel]))) * 1e6, 3),
            }

    def poses(self, q: np.ndarray) -> dict[str, np.ndarray]:
        self.data.qpos[:] = q
        mujoco.mj_kinematics(self.model, self.data)
        out = {}
        for link, (bid, off) in self.link_body.items():
            t = np.eye(4)
            t[:3, :3] = self.data.xmat[bid].reshape(3, 3)
            t[:3, 3] = self.data.xpos[bid]
            out[link] = t @ off
        return out

    def overlap(self, a: str, b: str, poses: dict[str, np.ndarray], exclude_axis=None) -> int:
        """Overlap points between links a and b (both directions)."""
        n = 0
        for x, y in ((a, b), (b, a)):
            gx, gy = self.geom[x], self.geom[y]
            tx, ty = poses[x], poses[y]
            cx = tx[:3, :3] @ gx.center + tx[:3, 3]
            cy = ty[:3, :3] @ gy.center + ty[:3, 3]
            if np.linalg.norm(cx - cy) > gx.radius + gy.radius:
                return 0
            m = np.linalg.inv(tx) @ ty  # y frame -> x frame
            p_x = gy.pts @ m[:3, :3].T + m[:3, 3]
            hit = gx.inside(p_x)
            if exclude_axis is not None and hit.any():
                anchor, axis = exclude_axis
                rel = gy.pts[hit] @ ty[:3, :3].T + ty[:3, 3] - anchor
                radial = np.linalg.norm(rel - np.outer(rel @ axis, axis), axis=1)
                n += int((radial > HUB_RADIUS_M).sum())
            else:
                n += int(hit.sum())
        return n

    def links_of(self, body: int) -> list[str]:
        return [link for link in self.links if self.group[link] == body]

    def joint_axis_world(self, jid: int) -> tuple[np.ndarray, np.ndarray]:
        b = self.model.jnt_bodyid[jid]
        r = self.data.xmat[b].reshape(3, 3)
        return self.data.xpos[b] + r @ self.model.jnt_pos[jid], r @ self.model.jnt_axis[jid]

    def adjacent_overlap(self, jid: int, q: np.ndarray) -> tuple[int, str]:
        parent, child, _ = self.joint_bodies[jid]
        poses = self.poses(q)
        ax = self.joint_axis_world(jid)
        best, pair = 0, ""
        for la in self.links_of(parent):
            for lb in self.links_of(child):
                n = self.overlap(la, lb, poses, exclude_axis=ax)
                if n > best:
                    best, pair = n, f"{la}/{lb}"
        return best, pair

    def free(self, q: np.ndarray) -> tuple[bool, str]:
        poses = self.poses(q)
        for link in self.links:
            if self.group[link] == 0:
                continue
            g, t = self.geom[link], poses[link]
            c = t[:3, :3] @ g.center + t[:3, 3]
            if c[2] - g.radius < GROUND_Z:
                z = g.pts @ t[2, :3] + t[2, 3]
                if (z < GROUND_Z).any():
                    return False, f"ground/{link}"
        for la, lb in self.nonadjacent_pairs:
            if self.overlap(la, lb, poses) > N_MIN:
                return False, f"{la}/{lb}"
        return True, ""


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------


def summarize_rejected(rejected: list[tuple[float, int, list[int], str]]) -> dict:
    """Rejected onsets of one joint side: every scanned angle with overlap > N_MIN that failed the growth test."""
    pairs: dict[str, dict] = {}
    for deg, n, _, pair in rejected:
        e = pairs.setdefault(pair, {"count": 0, "deg_range": [deg, deg], "max_points": 0})
        e["count"] += 1
        e["deg_range"] = [min(e["deg_range"][0], deg), max(e["deg_range"][1], deg)]
        e["max_points"] = max(e["max_points"], n)
    worst = max(rejected, key=lambda r: r[1]) if rejected else None
    return {
        "count": len(rejected),
        "max_overlap_points": worst[1] if worst else 0,
        "max_overlap_at_deg": worst[0] if worst else None,
        "by_pair": pairs,
        "first": [f"{d:g} deg: {n} -> {f} points at +5/+10/+15 deg ({pair})" for d, n, f, pair in rejected[:3]],
    }


def stage1(arm: Arm) -> dict[str, dict]:
    out = {}
    steps = np.arange(STEP_DEG, 180.0 + 1e-9, STEP_DEG)
    for jid, name in enumerate(JOINTS):
        res = {}
        for sgn, key in ((-1, "lower"), (1, "upper")):
            stop_deg, by = None, ""
            onset: list[int] | None = None
            rejected: list[tuple[float, int, list[int], str]] = []

            def count(a: float) -> tuple[int, str]:
                q = np.zeros(arm.model.nq)
                q[jid] = sgn * np.deg2rad(a)
                return arm.adjacent_overlap(jid, q)

            for a in steps:
                n, pair = count(a)
                if n <= N_MIN:
                    continue
                # Confirm: a solid entering another grows its overlap; a fixed-size feature at a
                # mating interface does not. Require the overlap to at least double over the
                # next CONFIRM_DEG and not to shrink over the two CONFIRM_DEG steps after that.
                follow = [count(min(a + k * CONFIRM_DEG, 180.0))[0] for k in (1, 2, 3)]
                if follow[0] >= 2 * n and follow[0] <= follow[1] <= follow[2]:
                    stop_deg, by = a - STEP_DEG, pair
                    onset = [int(n), *[int(x) for x in follow]]
                    break
                rejected.append((float(sgn * a), int(n), [int(x) for x in follow], pair))
            res[key] = {
                "deg": None if stop_deg is None else sgn * stop_deg,
                "rad": None if stop_deg is None else round(float(sgn * np.deg2rad(stop_deg)), 4),
                "by": by or "none within 180 deg",
                "onset_points": onset,
                "rejected_onsets": summarize_rejected(rejected),
            }
        out[name] = res
    return out


_ARM: Arm | None = None


def _init_worker() -> None:
    global _ARM
    _ARM = Arm()


def _eval_chunk(qs: np.ndarray) -> list[tuple[bool, str]]:
    assert _ARM is not None
    return [_ARM.free(q) for q in qs]


def stage2(stops: dict[str, dict], samples: int, workers: int) -> tuple[np.ndarray, list[tuple[bool, str]]]:
    lo = np.array([stops[n]["lower"]["rad"] if stops[n]["lower"]["rad"] is not None else -np.pi for n in JOINTS])
    hi = np.array([stops[n]["upper"]["rad"] if stops[n]["upper"]["rad"] is not None else np.pi for n in JOINTS])
    lo, hi = np.maximum(lo, -SERVO_RANGE_RAD), np.minimum(hi, SERVO_RANGE_RAD)
    rng = np.random.default_rng(SEED)
    qs = rng.uniform(lo, hi, size=(samples, len(JOINTS)))
    chunks = np.array_split(qs, max(1, workers * 8))
    if workers > 1:
        with mp.get_context("spawn").Pool(workers, initializer=_init_worker) as pool:
            parts = pool.map(_eval_chunk, chunks)
    else:
        _init_worker()
        parts = [_eval_chunk(c) for c in chunks]
    return qs, [r for p in parts for r in p]


def run(samples: int, workers: int) -> tuple[dict, dict]:
    t0 = time.time()
    arm = Arm()
    home_free, home_by = arm.free(np.zeros(arm.model.nq))
    stops = stage1(arm)
    t1 = time.time()
    qs, res = stage2(stops, samples, workers)
    t2 = time.time()
    ok = np.array([r[0] for r in res])
    causes: dict[str, int] = {}
    for f, why in res:
        if not f:
            causes[why] = causes.get(why, 0) + 1
    joints = {}
    for jid, name in enumerate(JOINTS):
        s = stops[name]
        stop_lo = s["lower"]["rad"] if s["lower"]["rad"] is not None else -np.pi
        stop_hi = s["upper"]["rad"] if s["upper"]["rad"] is not None else np.pi
        free_q = qs[ok, jid]
        proj = [round(float(free_q.min()), 4), round(float(free_q.max()), 4)] if len(free_q) else None
        lo = max(stop_lo, proj[0] if proj else stop_lo, -SERVO_RANGE_RAD) + MARGIN_RAD
        hi = min(stop_hi, proj[1] if proj else stop_hi, SERVO_RANGE_RAD) - MARGIN_RAD
        joints[name] = {
            "lower": round(lo, 3),
            "upper": round(hi, 3),
            "mechanical_stop_rad": [s["lower"]["rad"], s["upper"]["rad"]],
            "mechanical_stop_by": [s["lower"]["by"], s["upper"]["by"]],
            "stop_onset_points": [s["lower"]["onset_points"], s["upper"]["onset_points"]],
            "free_space_projection_rad": proj,
            "rejected_onsets": {"lower": s["lower"]["rejected_onsets"], "upper": s["upper"]["rejected_onsets"]},
        }
    metrics = {
        "home_pose_free": bool(home_free),
        "home_pose_blocker": home_by,
        "samples": int(samples),
        "free_samples": int(ok.sum()),
        "free_fraction": round(float(ok.mean()), 4),
        "blocked_by_top": dict(sorted(causes.items(), key=lambda kv: -kv[1])[:10]),
        "rejected_onsets": {n: [stops[n]["lower"]["rejected_onsets"]["count"], stops[n]["upper"]["rejected_onsets"]["count"]] for n in JOINTS},
        "reassigned": arm.moved,
        "stage1_s": round(t1 - t0, 1),
        "stage2_s": round(t2 - t1, 1),
    }
    return joints, metrics


def _config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Joint-limit prior sweep for the AM-ARM200.")
    ap.add_argument("--samples", type=int, default=N_SAMPLES)
    ap.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2) - 2))
    ap.add_argument("--no-record", action="store_true", help="do not write outputs or the registry line")
    ap.add_argument("--supersedes", help="run_id this run corrects (experiments/README.md)")
    args = ap.parse_args(argv)
    cfg = {**CONFIG, "samples": args.samples}
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + "-A-joint-limit-sweep"
    rec = robot_sim.run_record_fields(REPO_ROOT)
    t0 = time.time()
    joints, metrics = run(args.samples, args.workers)
    wall = time.time() - t0
    print(json.dumps({"joints": joints, "metrics": metrics}, indent=2))
    if args.no_record:
        return 0
    doc = {
        "schema_version": 1,
        "status": "prior: from CAD geometry, refined in the hardware phase (spec section 11)",
        "units": "rad",
        "applies_to": ["am-arm200-left", "am-arm200-right"],
        "joint_names": "unprefixed; prepend left_ or right_ (decision 002: the arms are identical)",
        "run_id": run_id,
        "generated_by": "python -m tools.joint_limit_sweep",
        **({"supersedes": args.supersedes} if args.supersedes else {}),
        "method": (__doc__ or "").split("Usage:")[0].strip(),
        "config": cfg,
        "joints": joints,
        "notes": [
            "lower/upper are the planning limits. mechanical_stop_rad is the last collision-free "
            "angle of the joint's parent and child links in the CAD (null: none within +-180 deg); "
            "free_space_projection_rad is the range of the joint over sampled configurations with "
            "no non-adjacent self-collision and nothing below the base's support plane.",
            "Ground contact and non-adjacent self-collision depend on the whole configuration; the "
            "planner must still check them per configuration. The limits only bound the search. "
            "Example: the Lower_Arm/wrist_yaw collision limits wrist_flex more as |wrist_yaw| grows "
            "(tests/test_joint_limits.py::test_wrist_flex_range_depends_on_wrist_yaw).",
            "The CAD export puts the gripper servo in the wrist_yaw link; this sweep moves its geometry "
            "onto Fixed_Jaw, where it rides on the arm (tools/servo_shells.py). The rig URDFs keep the "
            "CAD assignment (decision 003), so their wrist_yaw mesh, and Simulo's box for it, still "
            "contain the servo.",
            "The mechanical stop is detected after about 1-2 mm of interpenetration (one eroded voxel "
            "per solid); MARGIN_RAD covers that. Cross-check: the gripper's closing stop against the "
            "mesh-level pad/fin contact at about 1.11 rad in robot-sim src/cloth/foldPreset.ts:188-192.",
            "Servo encoder range: +-3.14 rad about the zero tick (profile simJointRange). Usable range "
            "after calibration depends on each unit's zero offset (UNVERIFIED until the hardware phase).",
            "Cable routing limits are not modelled (UNVERIFIED).",
        ],
    }
    OUT_PATH.write_text(json.dumps(doc, indent=2) + "\n")
    log_dir = REPO_ROOT / "runs" / run_id
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "result.json").write_text(json.dumps({"joints": joints, "metrics": metrics}, indent=2) + "\n")
    line = {
        "run_id": run_id,
        "date": now.isoformat(timespec="seconds"),
        "kind": "study",
        "phase": "A",
        "gate": None,
        **rec,
        "config_hash": _config_hash(cfg),
        "config": cfg,
        "seeds": [SEED],
        "wall_time_s": round(wall, 1),
        "metrics": metrics,
        "logs": [f"runs/{run_id}/result.json", "models/joint-limits.json"],
        "media": [],
        "notes": "Planning joint-limit priors (models/joint-limits.json) from a CAD voxel self-collision and ground sweep; decision 003.",
    }
    if args.supersedes:
        line["supersedes"] = args.supersedes
    with (REPO_ROOT / "experiments" / "registry.jsonl").open("a") as f:
        f.write(json.dumps(line, separators=(",", ":")) + "\n")
    print(f"wrote {OUT_PATH.relative_to(REPO_ROOT)} and registry line {run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
