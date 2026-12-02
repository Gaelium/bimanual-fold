"""Base-pose search on the reach maps (placement study, decision 007).

A candidate single-arm pose is (x, y, yaw) in the zone frame: x, y on a
square grid, yaw on a 15 deg grid, with the base's plan hull clear of the
shirt keep-out (geometry.shirt_keepout). For one pose and one GRASP POLICY,
the reach maps say, per zone sample and target, whether the arm can pick
there and whether it can place there. A pair of poses (two arms) then
covers each ITEM (geometry.Items) on some fraction of the zone samples:

- kp:<k>   the keypoint is pickable by at least one arm;
- pair:<t> one arm can pick the fold's pick candidate and reach its place point;
- hem2     the hem fold with both arms at once: one arm picks and places the
           left bottom corner, the other the right one (either assignment);
- relay:<corner>:<stage> and hem_relay: the two-stage hem fold of
           geometry.py (every stage of both corners by some arm).

Pairs are ranked LEXIMIN on the item coverages: the worst-covered item
first, then the second worst, and so on (the spec asks for the worst case;
decision 007). The search runs on the ERODED maps (reach_map.erode), so a
covered target keeps about one map cell of reachable space around it.

Grasp policies (which map families count):
- top_down:   picks td_pick; places td_place.                (Gate A's wording)
- from_above: picks and places also with the 75/60/45 deg tilted pinches.
- with_scoop: from_above, plus scoop30 for picks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from training.studies.placement import geometry as geo
from training.studies.placement import reach_map as rm

POLICIES: dict[str, dict[str, tuple[str, ...]]] = {
    "top_down": {"pick": ("td_pick",), "place": ("td_place",)},
    "from_above": {"pick": ("td_pick", "tilt75", "tilt60", "tilt45"), "place": ("td_place", "tilt75", "tilt60", "tilt45")},
    "with_scoop": {"pick": ("td_pick", "tilt75", "tilt60", "tilt45", "scoop30"), "place": ("td_place", "tilt75", "tilt60", "tilt45")},
}
POS_STEP_M = 0.03
YAW_STEP_DEG = 15.0
SEARCH_HALF_WIDTH_M = 1.2
BASE_CLEARANCE_M = 0.02  # base plan hull to base plan hull
SHIRT_CLEARANCE_M = 0.02  # base plan hull to the shirt keep-out


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    yaw: float  # rad

    def as_list(self) -> list[float]:
        return [round(self.x, 4), round(self.y, 4), round(math.degrees(self.yaw), 3)]


def policy_tables(maps: dict[str, rm.ReachMap], policy: str, eroded: bool) -> tuple[np.ndarray, np.ndarray]:
    """(pick, place) any-yaw tables [r, phi] for a policy."""
    pol = POLICIES[policy]

    def table(names):
        t = np.zeros_like(maps[names[0]].any_yaw)
        for n in names:
            t |= maps[n].any_yaw
        return rm.erode(t) if eroded else t

    return table(pol["pick"]), table(pol["place"])


def candidate_poses(base: object, config, footprint: geo.BaseFootprint, targets: np.ndarray, grid: geo.Grid = geo.Grid(),
                    step: float = POS_STEP_M, yaw_step_deg: float = YAW_STEP_DEG) -> list[Pose]:
    """Grid poses whose base hull clears the shirt keep-out and that are within the maps' radius of some target."""
    keep = geo.shirt_keepout(base, config, SHIRT_CLEARANCE_M, grid)
    xs = np.arange(-SEARCH_HALF_WIDTH_M, SEARCH_HALF_WIDTH_M + 1e-9, step)
    gx, gy = np.meshgrid(xs, xs)
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    from scipy.spatial import cKDTree

    d, _ = cKDTree(targets.reshape(-1, 2)).query(pts)
    useful = d <= rm.R_GRID_M[-1]
    out: list[Pose] = []
    for yaw_deg in np.arange(-180.0, 180.0, yaw_step_deg):
        yaw = math.radians(float(yaw_deg))
        forb = geo.forbidden_base_cells(keep, footprint.plan_hull, yaw, grid)
        i, j = grid.index(pts)
        okp = useful & (i >= 0) & (i < grid.n) & (j >= 0) & (j < grid.n)
        okp[okp] &= ~forb[i[okp], j[okp]]
        out += [Pose(float(p[0]), float(p[1]), yaw) for p in pts[okp]]
    return out


def arm_item_bits(pick: np.ndarray, place: np.ndarray, poses: list[Pose], targets: np.ndarray, items: geo.Items) -> tuple[np.ndarray, list[str]]:
    """Packed bits [pose, item, sample bytes] of single-arm item coverage. Items: kp, pair (hem corners are pairs)."""
    names = items.single
    S = targets.shape[0]
    kp_idx = list(items.kp.values())
    pairs = [*items.pair.values(), *items.relay.values()]
    pk_idx = [p for p, _ in pairs]
    pl_idx = [q for _, q in pairs]
    out = np.zeros((len(poses), len(names), (S + 7) // 8), np.uint8)
    flat = targets.reshape(-1, 2)
    for n, p in enumerate(poses):
        loc = geo.to_base_frame(flat, p.x, p.y, p.yaw).reshape(targets.shape)
        pk = rm.lookup(pick, loc)  # [S, T]
        pl = rm.lookup(place, loc)
        cov = np.concatenate([pk[:, kp_idx].T, (pk[:, pk_idx] & pl[:, pl_idx]).T], axis=0)  # [items, S]
        out[n] = np.packbits(cov, axis=1)
    return out, names


_POP = np.array([bin(i).count("1") for i in range(256)], np.int32)


def pair_counts(bits: np.ndarray, a: int, cand: np.ndarray, names: list[str]) -> np.ndarray:
    """Covered-sample counts [len(cand), items + 2] for arm A (pose a) with each candidate B; then hem2, hem_relay."""
    il = names.index("pair:hem_up:bottom_left_corner")
    ir = names.index("pair:hem_up:bottom_right_corner")
    rl = [i for i, n in enumerate(names) if n.startswith("relay:")]
    A = bits[a]
    B = bits[cand]
    both = B | A[None]
    single = _POP[both].sum(axis=2)
    hem = _POP[(A[il][None] & B[:, ir]) | (A[ir][None] & B[:, il])].sum(axis=1)
    relay = both[:, rl[0]]
    for i in rl[1:]:
        relay = relay & both[:, i]
    return np.column_stack([single, hem, _POP[relay].sum(axis=1)])


def leximin_best(counts: np.ndarray) -> int:
    """Row index with the lexicographically largest ascending-sorted row (ties: largest sum)."""
    srt = np.sort(counts, axis=1)
    keys = [counts.sum(axis=1)] + [srt[:, k] for k in range(srt.shape[1] - 1, -1, -1)]
    return int(np.lexsort(keys)[-1])


def leximin_key(counts: np.ndarray) -> tuple:
    return tuple(int(c) for c in np.sort(counts)) + (int(np.sum(counts)),)


def min_base_distance(footprint: geo.BaseFootprint) -> float:
    """Base centres at least this far apart: the bases' circumscribed circles (about the pan axis) clear by BASE_CLEARANCE_M."""
    return 2 * float(np.linalg.norm(footprint.plan_hull, axis=1).max()) + BASE_CLEARANCE_M


def clear_of(poses: list[Pose], a: int, footprint: geo.BaseFootprint, cand: np.ndarray, xy: np.ndarray | None = None) -> np.ndarray:
    """Mask over cand: base centres at least min_base_distance() from pose a (conservative, any yaw)."""
    pa = poses[a]
    if xy is None:
        xy = np.array([[poses[c].x, poses[c].y] for c in cand])
    return np.hypot(xy[:, 0] - pa.x, xy[:, 1] - pa.y) >= min_base_distance(footprint)


def coordinate_descent(bits: np.ndarray, names: list[str], poses: list[Pose], footprint: geo.BaseFootprint,
                       n_seeds: int = 24, max_iter: int = 12) -> tuple[tuple[int, int], np.ndarray, list[dict]]:
    """Leximin pair search: from each seed, alternate best partner until the pair stops changing."""
    N = len(poses)
    allidx = np.arange(N)
    allxy = np.array([[p.x, p.y] for p in poses])
    own = _POP[bits].sum(axis=2)  # [N, items]
    # Seeds: the best single poses by their own leximin-ish score at distinct positions.
    order = np.lexsort([own.sum(axis=1), np.sort(own, axis=1)[:, -1]])[::-1]
    seeds, seen = [], set()
    for i in order:
        key = (round(poses[i].x, 3), round(poses[i].y, 3))
        if key in seen:
            continue
        seen.add(key)
        seeds.append(int(i))
        if len(seeds) >= n_seeds:
            break
    best_key, best_pair, best_counts = None, (-1, -1), None
    trace = []
    for s in seeds:
        a, b, prev = s, -1, None
        for _ in range(max_iter):
            cand = allidx[clear_of(poses, a, footprint, allidx, allxy)]
            c = pair_counts(bits, a, cand, names)
            b = int(cand[leximin_best(c)])
            cand2 = allidx[clear_of(poses, b, footprint, allidx, allxy)]
            c2 = pair_counts(bits, b, cand2, names)
            a = int(cand2[leximin_best(c2)])
            if prev == (a, b):
                break
            prev = (a, b)
        counts = pair_counts(bits, a, np.array([b]), names)[0]
        key = leximin_key(counts)
        trace.append({"seed": poses[s].as_list(), "a": poses[a].as_list(), "b": poses[b].as_list(), "min_count": int(counts.min())})
        if best_key is None or key > best_key:
            best_key, best_pair, best_counts = key, (a, b), counts
    return best_pair, best_counts, trace


def evaluate_pair(pick: np.ndarray, place: np.ndarray, pa: Pose, pb: Pose, targets: np.ndarray, items: geo.Items) -> dict[str, np.ndarray]:
    """Per item, per sample coverage (bool [S]) of a pose pair on the given tables; also each arm alone."""
    bits, names = arm_item_bits(pick, place, [pa, pb], targets, items)
    S = targets.shape[0]
    cov = np.unpackbits(bits, axis=2)[:, :, :S].astype(bool)  # [2, items, S]
    out = {n: cov[0, k] | cov[1, k] for k, n in enumerate(names)}
    il, ir = names.index("pair:hem_up:bottom_left_corner"), names.index("pair:hem_up:bottom_right_corner")
    out["hem2"] = (cov[0, il] & cov[1, ir]) | (cov[0, ir] & cov[1, il])
    out["hem_relay"] = np.all([out[n] for n in items.relay], axis=0)
    out["_arm_a"] = cov[0]
    out["_arm_b"] = cov[1]
    out["_names"] = names
    return out


def refine(pick: np.ndarray, place: np.ndarray, pa: Pose, pb: Pose, targets: np.ndarray, items: geo.Items,
           footprint: geo.BaseFootprint, valid, steps=((0.02, 10.0), (0.01, 5.0)), max_rounds: int = 6) -> tuple[Pose, Pose, tuple]:
    """Local coordinate search around a pair (x, y, yaw of each base) on the full sample grid."""

    def key_of(a: Pose, b: Pose) -> tuple | None:
        if not (valid(a) and valid(b)):
            return None
        if math.hypot(a.x - b.x, a.y - b.y) < min_base_distance(footprint):
            return None
        ev = evaluate_pair(pick, place, a, b, targets, items)
        return leximin_key(np.array([int(ev[n].sum()) for n in items.names]))

    best = key_of(pa, pb)
    for dpos, dyaw in steps:
        for _ in range(max_rounds):
            improved = False
            for which in (0, 1):
                for dx, dy, dth in ((dpos, 0, 0), (-dpos, 0, 0), (0, dpos, 0), (0, -dpos, 0), (0, 0, dyaw), (0, 0, -dyaw)):
                    cur = [pa, pb]
                    p = cur[which]
                    cur[which] = Pose(p.x + dx, p.y + dy, p.yaw + math.radians(dth))
                    k = key_of(*cur)
                    if k is not None and (best is None or k > best):
                        best, (pa, pb), improved = k, cur, True
            if not improved:
                break
    return pa, pb, best


def make_validator(base, config, footprint: geo.BaseFootprint, grid: geo.Grid = geo.Grid()):
    """Pose -> True if the base hull clears the shirt keep-out (any yaw, exact raster test)."""
    keep = geo.shirt_keepout(base, config, SHIRT_CLEARANCE_M, grid)

    def valid(p: Pose) -> bool:
        off = geo.footprint_cells(footprint.plan_hull, p.yaw, grid)
        i, j = grid.index(np.array([p.x, p.y]))
        ii, jj = i + off[:, 0], j + off[:, 1]
        if ii.min() < 0 or jj.min() < 0 or ii.max() >= grid.n or jj.max() >= grid.n:
            return False
        return not keep[ii, jj].any()

    return valid, keep
