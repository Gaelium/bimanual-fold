"""Planning joint-limit priors for the AM-ARM200 from a self-collision and ground sweep.

The URDF limits are the SolidWorks exporter's placeholder +-3.14 rad. This study
derives planning limits from the CAD geometry with native MuJoCo kinematics:

Geometry. Each link mesh (models/am-arm200-left/assets, metres) is voxelised at
VOXEL_M with per-shell ray parity, and eroded by one voxel. A link pair
"overlaps" when shell points of one link's eroded interior fall inside the
other's eroded interior, i.e. the solids interpenetrate by more than about one
to two voxels. Convex hulls (what MuJoCo collides for meshes) are not used:
the brackets are concave and their hulls overlap at q = 0 already (MuJoCo hull
contacts of up to 40 mm penetration between neighbouring links at q = 0).

Stage 1, mechanical stops. The relative pose of a joint's parent and child
bodies depends on that joint alone, so each joint is swept from 0 in
STEP_DEG steps in both directions and stops at the last angle before more
than N_MIN overlap points appear between the two bodies. Points within
HUB_RADIUS_M of the joint axis are ignored, and an onset counts as a stop only
if the overlap at least doubles over the next CONFIRM_DEG and does not shrink
over the two CONFIRM_DEG steps after that: printed parts mate
on the servo horns with no clearance in the CAD, so small fixed-size features
there register as overlap at many angles (seen on wrist roll and wrist yaw at
8-34 mm radius, rising and falling between about 20 and 370 points as the
joint turns) although the real joint turns. A solid entering another grows its
overlap steadily (lift: 66 -> 759 points over 4 deg). Rejected onsets are
listed in the output.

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
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.transform import Rotation

from tools import robot_sim
from tools.arm_model import JOINTS, LINKS, asset_dir, compile_arm, stl_triangles, urdf_path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "models" / "joint-limits.json"

VOXEL_M = 0.001
HUB_RADIUS_M = 0.025
N_MIN = 20
STEP_DEG = 0.5
CONFIRM_DEG = 5.0
MARGIN_RAD = 0.1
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
    "model": "models/am-arm200-left/am-arm200-left.urdf",
}


# ---------------------------------------------------------------------------
# Voxel geometry
# ---------------------------------------------------------------------------


def _shell_ids(tris: np.ndarray) -> np.ndarray:
    """Connected-component (shell) id per triangle, after welding coincident vertices."""
    v = tris.reshape(-1, 3)
    _, inv = np.unique(np.round(v / 1e-7).astype(np.int64), axis=0, return_inverse=True)
    inv = inv.reshape(-1, 3)
    nv = int(inv.max()) + 1
    rows = np.r_[inv[:, 0], inv[:, 1]]
    cols = np.r_[inv[:, 1], inv[:, 2]]
    g = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(nv, nv))
    _, lab = connected_components(g, directed=False)
    return lab[inv[:, 0]]


def voxelize(tris: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray]:
    """Occupancy grid (bool) and its origin; each closed shell is filled by z-ray parity."""
    pts = tris.reshape(-1, 3)
    lo = pts.min(0) - h
    shape = np.ceil((pts.max(0) + h - lo) / h).astype(int)
    shell = _shell_ids(tris)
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

    def __init__(self, tris: np.ndarray, h: float):
        grid, lo = voxelize(tris, h)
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
    def __init__(self, side: str = SIDE, h: float = VOXEL_M):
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
        self.geom = {link: LinkGeom(stl_triangles((asset_dir(side) / f"{p}{link}.STL").read_bytes()), h) for link in LINKS}
        # Rigid groups = MuJoCo bodies. Adjacent groups share a revolute joint.
        self.group = {link: self.link_body[link][0] for link in LINKS}
        self.joint_bodies = []  # (parent body, child body, joint id)
        for jid in range(self.model.njnt):
            child = int(self.model.jnt_bodyid[jid])
            self.joint_bodies.append((int(self.model.body_parentid[child]), child, jid))
        adjacent = {frozenset((a, b)) for a, b, _ in self.joint_bodies}
        self.nonadjacent_pairs = [
            (la, lb)
            for i, la in enumerate(LINKS)
            for lb in LINKS[i + 1 :]
            if self.group[la] != self.group[lb] and frozenset((self.group[la], self.group[lb])) not in adjacent
        ]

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
        return [link for link in LINKS if self.group[link] == body]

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
        for link in LINKS:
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


def stage1(arm: Arm) -> dict[str, dict]:
    out = {}
    steps = np.arange(STEP_DEG, 180.0 + 1e-9, STEP_DEG)
    for jid, name in enumerate(JOINTS):
        res = {}
        for sgn, key in ((-1, "lower"), (1, "upper")):
            stop_deg, by = None, ""
            rejected: list[str] = []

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
                    break
                rejected.append(f"{sgn * a:g} deg: {n} -> {follow} points ({pair})")
            res[key] = {
                "deg": None if stop_deg is None else sgn * stop_deg,
                "rad": None if stop_deg is None else round(float(sgn * np.deg2rad(stop_deg)), 4),
                "by": by or "none within 180 deg",
                "rejected_onsets": len(rejected),
                "first_rejected": rejected[:3],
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
            "free_space_projection_rad": proj,
        }
    metrics = {
        "home_pose_free": bool(home_free),
        "home_pose_blocker": home_by,
        "samples": int(samples),
        "free_samples": int(ok.sum()),
        "free_fraction": round(float(ok.mean()), 4),
        "blocked_by_top": dict(sorted(causes.items(), key=lambda kv: -kv[1])[:10]),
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
        "method": (__doc__ or "").split("Usage:")[0].strip(),
        "config": cfg,
        "joints": joints,
        "notes": [
            "lower/upper are the planning limits. mechanical_stop_rad is the last collision-free "
            "angle of the joint's parent and child links in the CAD (null: none within +-180 deg); "
            "free_space_projection_rad is the range of the joint over sampled configurations with "
            "no non-adjacent self-collision and nothing below the base's support plane.",
            "Ground contact and non-adjacent self-collision depend on the whole configuration; the "
            "planner must still check them per configuration. The limits only bound the search.",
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
        "logs": [f"runs/{run_id}/result.json"],
        "media": [],
        "notes": "Planning joint-limit priors (models/joint-limits.json) from a CAD voxel self-collision and ground sweep; decision 003.",
    }
    with (REPO_ROOT / "experiments" / "registry.jsonl").open("a") as f:
        f.write(json.dumps(line, separators=(",", ":")) + "\n")
    print(f"wrote {OUT_PATH.relative_to(REPO_ROOT)} and registry line {run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
