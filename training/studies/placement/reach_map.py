"""Single-arm reach maps in the arm's base frame (placement study, decision 007).

One arm (left_, a renamed copy of the right, decision 002) stands at the
origin of a native rig on the table (training.kinematics.rig). For each grasp
FAMILY, each target on a polar grid (radius r from the shoulder-pan axis,
azimuth phi = atan2(y, x) in the base frame; the arm points along -y at
q = 0, phi = -90 deg) and each commanded yaw psi, the frozen DLS IK
(decision 006) solves the grasp pose with an `accept` predicate:

- arm-table check (box colliders, decision 006): every non-base geom
  >= 5 mm above the table; only in a scoop the lower fingertip (fin) may
  touch, down to -3 mm;
- one-arm self-collision on the CAD meshes: no non-adjacent link pair
  overlaps by more than tools.joint_limit_sweep.N_MIN voxel points (the
  joint-limit sweep's rule, decision 003; box colliders of the wrist
  cluster interpenetrate by design, so boxes cannot be used here).

Families (TCP heights from training.kinematics.grasp):
- td_pick: top-down at TCP z = 16.5 mm (fin tip 5.5 mm up: the lowest robust
  top-down height, decision 006).
- td_place: top-down at TCP z = 30 mm (place height prior: the held cloth is
  released 19 mm above the table; decision 007).
- tilt75 / tilt60 / tilt45: a pinch from above tilted 75/60/45 deg below the
  horizontal (90 = top-down), heading psi, with the fin's lowest point 5.5 mm
  above the table (same table rule as top-down).
- scoop30: the 30 deg scoop of decision 006 with the fin 1 mm into the table.

Radial scan per (phi, psi) ray: every third radius first, then the radii in
between wherever a neighbouring coarse radius succeeded. Radii between two
failed coarse radii are marked failed without a solve (`solved` = False).
The verification step (verify.py) re-solves the actual targets with IK and
reports how often the map was wrong.
"""

from __future__ import annotations

import math
import multiprocessing as mp
import time
from dataclasses import dataclass

import mujoco
import numpy as np

from training.kinematics import grasp
from training.kinematics.collision import CollisionChecker
from training.kinematics.ik import ArmIK, IKConfig
from training.kinematics.rig import ArmPlacement, compose_rig

R_GRID_M = tuple(round(0.04 + 0.01 * i, 2) for i in range(53))  # 0.04 ... 0.56
PHI_GRID_DEG = tuple(float(a) for a in range(-180, 180, 5))
PSI_GRID_DEG = tuple(float(a) for a in range(-180, 180, 15))
COARSE_STRIDE = 3
TOP_DOWN_PICK_Z_M = 0.0165
TOP_DOWN_PLACE_Z_M = 0.030
TILT_FIN_Z_M = 0.0055  # fin's lowest point: ARM_TABLE_MARGIN (5 mm) + IK POS_TOL (0.5 mm)
SCOOP_FIN_Z_M = -0.001  # decision 006's scoop: fin 1 mm into the table
PREFIX = "left_"

FAMILIES: dict[str, dict] = {
    "td_pick": {"tilt_deg": 90.0, "tcp_z": TOP_DOWN_PICK_Z_M, "allow_fin": False},
    "td_place": {"tilt_deg": 90.0, "tcp_z": TOP_DOWN_PLACE_Z_M, "allow_fin": False},
    "tilt75": {"tilt_deg": 75.0, "fin_z": TILT_FIN_Z_M, "allow_fin": False},
    "tilt60": {"tilt_deg": 60.0, "fin_z": TILT_FIN_Z_M, "allow_fin": False},
    "tilt45": {"tilt_deg": 45.0, "fin_z": TILT_FIN_Z_M, "allow_fin": False},
    "scoop30": {"tilt_deg": 30.0, "fin_z": SCOOP_FIN_Z_M, "allow_fin": True},
}


def family_rotation(fam: dict, psi: float) -> np.ndarray:
    return grasp.grasp_rotation(psi, math.radians(fam["tilt_deg"]))


def family_tcp_z(fam: dict, model: mujoco.MjModel, psi: float = 0.0, prefix: str = PREFIX) -> float:
    """TCP height of a family (independent of psi: the fin offset depends only on the tilt)."""
    if "tcp_z" in fam:
        return float(fam["tcp_z"])
    return grasp.tcp_height_for_fin(model, prefix, family_rotation(fam, psi), fin_z=fam["fin_z"])


class SelfCollision:
    """One-arm self-collision on voxelized CAD meshes (tools.joint_limit_sweep.Arm, without its ground check)."""

    def __init__(self, side: str = "left"):
        from tools.joint_limit_sweep import N_MIN, Arm

        self.arm = Arm(side)
        self.n_min = N_MIN

    def free(self, q6: np.ndarray, gripper: float = 0.0) -> bool:
        poses = self.arm.poses(np.r_[np.asarray(q6, float), gripper])
        for la, lb in self.arm.nonadjacent_pairs:
            if self.arm.overlap(la, lb, poses) > self.n_min:
                return False
        return True


def weighted_sigma_min(ik: ArmIK, q: np.ndarray) -> float:
    """Smallest singular value of the IK's weighted 6x6 Jacobian [Jp; W Jr] at q (m/rad): distance to singularity."""
    p, _ = ik.fk(q)
    jp = np.zeros((3, ik.model.nv))
    jr = np.zeros((3, ik.model.nv))
    mujoco.mj_jac(ik.model, ik.data, jp, jr, p, ik.body)
    a = np.vstack([jp[:, ik.dadr], ik.config.rot_weight * jr[:, ik.dadr]])
    return float(np.linalg.svd(a, compute_uv=False).min())


def joint_margin(ik: ArmIK, q: np.ndarray) -> float:
    """Smallest distance (rad) of any joint to its planning limit."""
    return float(np.min(np.minimum(q - ik.lo, ik.hi - q)))


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

_W: dict = {}


def _init_worker() -> None:
    rig = compose_rig([ArmPlacement("left")], "box")
    _W["rig"] = rig
    _W["ik"] = ArmIK(rig.model, PREFIX)
    _W["cc"] = CollisionChecker(rig)
    _W["fin"] = grasp.lower_fingertip_geom(rig.model, PREFIX)
    _W["self"] = SelfCollision("left")


def solve_cell(fam: dict, r: float, phi: float, psi: float) -> dict | None:
    """IK for one map cell in the worker's rig; None if no accepted solution."""
    ik: ArmIK = _W["ik"]
    cc: CollisionChecker = _W["cc"]
    fin = _W["fin"]
    allowed = {PREFIX: [fin]} if fam["allow_fin"] else None
    rot = family_rotation(fam, psi)
    z = family_tcp_z(fam, _W["rig"].model, psi)
    target = [r * math.cos(phi), r * math.sin(phi), z]

    def accept(q: np.ndarray) -> bool:
        return cc.arm_table({PREFIX: q}, allowed).ok and _W["self"].free(q)

    res = ik.solve(target, rot, accept=accept)
    if not res.success:
        return None
    tb = cc.arm_table({PREFIX: res.q}, allowed)
    return {
        "q": res.q.copy(),
        "pos_err": res.pos_err,
        "rot_err": res.rot_err,
        "sigma_min": weighted_sigma_min(ik, res.q),
        "joint_margin": joint_margin(ik, res.q),
        "table_min": tb.min_distance,
    }


def _ray(args: tuple[str, int]) -> tuple[str, int, list]:
    """All (psi, r) cells of one azimuth for one family."""
    name, j = args
    fam = FAMILIES[name]
    phi = math.radians(PHI_GRID_DEG[j])
    out = []
    nr = len(R_GRID_M)
    coarse = sorted(set(list(range(0, nr, COARSE_STRIDE)) + [nr - 1]))
    for k, psi_deg in enumerate(PSI_GRID_DEG):
        psi = math.radians(psi_deg)
        res: dict[int, dict | None] = {}
        for i in coarse:
            res[i] = solve_cell(fam, R_GRID_M[i], phi, psi)
        for a, b in zip(coarse[:-1], coarse[1:]):
            if res[a] is not None or res[b] is not None:
                for i in range(a + 1, b):
                    res[i] = solve_cell(fam, R_GRID_M[i], phi, psi)
        out.append((k, res))
    return name, j, out


@dataclass
class ReachMap:
    """Arrays indexed [r, phi, psi] for one family."""

    name: str
    ok: np.ndarray  # bool
    solved: np.ndarray  # bool: IK was run for this cell
    q: np.ndarray  # (nr, nphi, npsi, 6), NaN where not ok
    pos_err: np.ndarray
    rot_err: np.ndarray
    sigma_min: np.ndarray
    joint_margin: np.ndarray
    table_min: np.ndarray

    @property
    def any_yaw(self) -> np.ndarray:
        return self.ok.any(axis=2)

    def to_arrays(self) -> dict[str, np.ndarray]:
        return {f"{self.name}/{k}": v for k, v in self.__dict__.items() if k != "name"}

    @classmethod
    def from_arrays(cls, name: str, d) -> ReachMap:
        keys = ("ok", "solved", "q", "pos_err", "rot_err", "sigma_min", "joint_margin", "table_min")
        return cls(name, *(np.asarray(d[f"{name}/{k}"]) for k in keys))


def compute_maps(names: list[str], workers: int) -> tuple[dict[str, ReachMap], dict[str, float]]:
    nr, nphi, npsi = len(R_GRID_M), len(PHI_GRID_DEG), len(PSI_GRID_DEG)
    maps: dict[str, ReachMap] = {}
    for n in names:
        nan = np.full((nr, nphi, npsi), np.nan)
        maps[n] = ReachMap(
            n, np.zeros((nr, nphi, npsi), bool), np.zeros((nr, nphi, npsi), bool),
            np.full((nr, nphi, npsi, 6), np.nan), nan.copy(), nan.copy(), nan.copy(), nan.copy(), nan.copy(),
        )
    tasks = [(n, j) for n in names for j in range(nphi)]
    times: dict[str, float] = {n: 0.0 for n in names}
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers, initializer=_init_worker) as pool:
        for name, j, rows in pool.imap_unordered(_ray, tasks, chunksize=1):
            m = maps[name]
            for k, res in rows:
                for i, cell in res.items():
                    m.solved[i, j, k] = True
                    if cell is None:
                        continue
                    m.ok[i, j, k] = True
                    m.q[i, j, k] = cell["q"]
                    m.pos_err[i, j, k] = cell["pos_err"]
                    m.rot_err[i, j, k] = cell["rot_err"]
                    m.sigma_min[i, j, k] = cell["sigma_min"]
                    m.joint_margin[i, j, k] = cell["joint_margin"]
                    m.table_min[i, j, k] = cell["table_min"]
    times["total_s"] = time.time() - t0
    return maps, times


# ---------------------------------------------------------------------------
# Lookups
# ---------------------------------------------------------------------------


def polar_index(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nearest (r index, phi index) of base-frame points, and a mask of points inside the radial grid."""
    r = np.hypot(xy[..., 0], xy[..., 1])
    phi = np.degrees(np.arctan2(xy[..., 1], xy[..., 0]))
    dr = R_GRID_M[1] - R_GRID_M[0]
    i = np.rint((r - R_GRID_M[0]) / dr).astype(int)
    inside = (i >= 0) & (i < len(R_GRID_M))
    dphi = PHI_GRID_DEG[1] - PHI_GRID_DEG[0]
    j = np.rint((phi - PHI_GRID_DEG[0]) / dphi).astype(int) % len(PHI_GRID_DEG)
    return np.clip(i, 0, len(R_GRID_M) - 1), j, inside


def erode(any_ok: np.ndarray) -> np.ndarray:
    """A cell stays reachable only if its 8 neighbours (r +-1, phi +-1, phi periodic) are too.

    Conservative map for the placement search: a target that lands in an
    eroded cell has about one cell (1 cm radially, 5 deg in azimuth) of
    reachable space around it.
    """
    out = any_ok.copy()
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            sh = np.roll(any_ok, dj, axis=1)
            if di:
                sh = np.roll(sh, di, axis=0)
                if di > 0:
                    sh[:di] = False
                else:
                    sh[di:] = False
            out &= sh
    return out


def lookup(table: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """table[r, phi] (bool) at base-frame points; False outside the radial grid."""
    i, j, inside = polar_index(xy)
    return table[i, j] & inside


def reach_margin(any_ok: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Planar distance (m) from base-frame points to the edge of the map's reachable region.

    Taken as the distance to the nearest cell centre the map marks
    unreachable, minus half the radial step (the edge lies between cell
    centres), floored at 0. Resolution: 1 cm radially, 5 deg in azimuth
    (2.6 cm at r = 0.3 m). Points in an unreachable cell get 0.
    """
    rr, pp = np.meshgrid(np.array(R_GRID_M), np.radians(PHI_GRID_DEG), indexing="ij")
    bad = ~any_ok
    cells = np.column_stack([(rr * np.cos(pp))[bad], (rr * np.sin(pp))[bad]])
    # The radial grid's outer edge counts as unreachable too.
    ring = np.radians(np.arange(0.0, 360.0, 1.0))
    rmax = R_GRID_M[-1] + 0.01
    cells = np.vstack([cells, np.column_stack([rmax * np.cos(ring), rmax * np.sin(ring)])])
    from scipy.spatial import cKDTree

    d, _ = cKDTree(cells).query(np.atleast_2d(xy))
    inside = lookup(any_ok, np.atleast_2d(xy))
    half = (R_GRID_M[1] - R_GRID_M[0]) / 2
    return np.where(inside, np.maximum(d - half, 0.0), 0.0)


def config_dict() -> dict:
    return {
        "r_grid_m": list(R_GRID_M),
        "phi_grid_deg": list(PHI_GRID_DEG),
        "psi_grid_deg": list(PSI_GRID_DEG),
        "coarse_stride": COARSE_STRIDE,
        "families": FAMILIES,
        "ik_config": IKConfig().__dict__,
        "accept": "arm-table (box, decision 006; fin allowed only in scoop30) and one-arm mesh self-collision (N_MIN voxel points)",
        "arm": "left_ at the origin (identical to right_, decision 002)",
        "gripper_rad": 0.0,
    }


def save(path, maps: dict[str, ReachMap], meta: dict) -> None:
    import json

    arrays = {}
    for m in maps.values():
        arrays.update(m.to_arrays())
    arrays["meta_json"] = np.array(json.dumps(meta))
    np.savez_compressed(path, **arrays)


def load(path) -> tuple[dict[str, ReachMap], dict]:
    import json

    d = np.load(path, allow_pickle=False)
    meta = json.loads(str(d["meta_json"]))
    return {n: ReachMap.from_arrays(n, d) for n in meta["families_computed"]}, meta


def main(argv: list[str] | None = None) -> int:
    """Compute reach maps into an .npz (development cache; the study run computes its own)."""
    import argparse
    import hashlib
    import json
    import os

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out")
    ap.add_argument("--families", nargs="*", default=list(FAMILIES))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args(argv)
    cfg = config_dict()
    h = hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    maps, times = compute_maps(args.families, args.workers)
    save(args.out, maps, {"config": cfg, "config_hash": h, "families_computed": args.families, "wall_time_s": times["total_s"]})
    for n, m in maps.items():
        print(n, "cells ok", int(m.ok.sum()), "solved", int(m.solved.sum()))
    print("wall", round(times["total_s"], 1), "s ->", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
