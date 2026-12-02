"""Gate A zone frontier (placement study section 3.8; decision 007, option (1)).

Question: if the Tier-1 zone shrinks (option (1) of decision 007's question),
to what? For the study's chosen candidate (Gildan 5000B youth XS, size
x0.9-1.1) this module searches symmetric zones, position +-d (x and y) and
yaw +-theta, d in {2, 3, 4, 6} cm and theta in {5, 7.5, 10, 15} deg, under
each grasp policy, and reports which zones pass Gate A's reachability.
Connor took +-2 cm / +-7.5 deg from this frontier (decision 020); zone
volumes are shares of spec 1's original +-8 cm / +-20 deg (ORIGINAL_ZONE).

Unchanged from the study (study.py, search.py):
- the search: study._search_one (coordinate descent over base-pose pairs on
  the 81 corner-and-centre samples of the zone, then local refinement on all
  375), on the study's reach maps;
- the objective: grouped leximin on the eroded maps;
- the pass rule: study.choose() rule 1, i.e. every fold keypoint and hem2
  (the hem fold with both arms at once) covered on 100% of the zone's 375
  samples on the eroded maps. The relay reading (hem_any instead of hem2)
  is reported next to it.

Policies, least tilted first, each one's grasp families a subset of the
next one's: top_down, from_above_60 (search.EXTRA_POLICIES: top-down plus
the 75 and 60 deg pinches), from_above (down to 45 deg), with_scoop.

Monotonicity. A zone inside another is covered by any placement that
covers the bigger one, and a placement that passes under a policy passes
under every policy whose families contain it. Cells are resolved largest
first (levels of the product order on (d, theta)). A cell inside a passing
cell (that policy or a less tilted one) is not searched: the passing cell's
placement is re-evaluated on this cell's own 375 samples and base keep-out,
and the cell passes if it passes there ("inherited"); otherwise it is
searched. After each level, a failed cell is re-checked the same way
against passing cells that contain it (same zone, less tilted policy):
"closure". Placements that pass under a MORE tilted policy are also
re-evaluated on cells they contain ("cross-check"): not implied by
monotonicity, but a pass there is a valid existence proof, and it guards
against a local-search miss. The two cells section 3.6 already searched (+-2 cm/+-5 deg and
+-4 cm/+-10 deg) are taken from the study's result.json for its three
policies and not searched again.

Then exact IK (study.verify_row: both arms, collision checks, the study's
seeded exhaustive check) on at most three frontier points: the largest
passing zone (by volume, d^2 x theta) of the least tilted policy that passes
anywhere, and its neighbours just outside it on the grid.

Later, on a finished run (--verify-cells, its own run and registry line):
exact IK at the recorded search placement of chosen cells, e.g. a cell the
map rule fails but the full maps cover.

Usage:
    python -m training.studies.placement.frontier                 # recorded run (registry line, runs/<run_id>/)
    python -m training.studies.placement.frontier --no-record --out DIR
    python -m training.studies.placement.frontier --verify-cells RUN_ID POLICY:D_CM:THETA_DEG [...]   # exact IK on cells of RUN_ID
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import multiprocessing as mp
import os
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import numpy as np

from tools import robot_sim
from tools.arm_model import REPO_ROOT
from training.garment import flat_shirt as fs
from training.garment.tier1 import Tier1Config
from training.kinematics.ik import IKConfig
from training.studies.placement import geometry as geo
from training.studies.placement import reach_map as rm
from training.studies.placement import search as se
from training.studies.placement import study as st
from training.studies.placement import verify as ve

STUDY_RUN_ID = "20261201-233049-A-arm-placement"
SIZE = "gildan_5000B_youth_XS"
D_M = (0.02, 0.03, 0.04, 0.06)
THETA_DEG = (5.0, 7.5, 10.0, 15.0)
ORIGINAL_ZONE = (0.08, 20.0)  # spec 1's Tier-1 zone (+-8 cm, +-20 deg), replaced by decision 020's (+-2 cm, +-7.5 deg)
STUDY_RUN_ZONES = ((0.04, 10.0), (0.02, 5.0), (0.0, 0.0))  # the smaller zones run 20261201-233049-A-arm-placement searched (its 3.6 rows)
POLICY_ORDER = ("top_down", "from_above_60", "from_above", "with_scoop")  # least tilted first
MAX_VERIFIED = 3
RUN_SLUG = "A-placement-frontier"
IK_RUN_SLUG = "A-placement-frontier-ik"

Cell = tuple[float, float]  # (d_m, theta_deg)
Key = tuple[str, Cell]  # (policy, cell)


# ---------------------------------------------------------------------------
# Zone grid and order
# ---------------------------------------------------------------------------


def cells() -> list[Cell]:
    return [(d, t) for d in D_M for t in THETA_DEG]


def inside(a: Cell, b: Cell) -> bool:
    """Zone a lies inside zone b (both symmetric: +-d in x and y, +-theta in yaw)."""
    return a[0] <= b[0] + 1e-12 and a[1] <= b[1] + 1e-12


def level(c: Cell) -> int:
    """Rank in the product order: 0 for the smallest cell, len(D_M) + len(THETA_DEG) - 2 for the largest."""
    return D_M.index(c[0]) + THETA_DEG.index(c[1])


def zone_volume(c: Cell) -> float:
    """Share of spec 1's original zone's volume (x, y, yaw): (d / 8 cm)^2 x (theta / 20 deg)."""
    return (c[0] / ORIGINAL_ZONE[0]) ** 2 * (c[1] / ORIGINAL_ZONE[1])


def label(c: Cell) -> str:
    return f"+-{c[0] * 100:g} cm, +-{c[1]:g} deg"


def policy_within(p: str, q: str) -> bool:
    """Every grasp family of policy p is in policy q (picks and places): a placement that passes under p passes under q."""
    a, b = se.policy_families(p), se.policy_families(q)
    return set(a["pick"]) <= set(b["pick"]) and set(a["place"]) <= set(b["place"])


def study_cells() -> list[Cell]:
    """Cells of the grid the study run already searched (STUDY_RUN_ZONES, section 3.6)."""
    return [c for c in cells() if any(abs(c[0] - pr) < 1e-9 and abs(c[1] - yr) < 1e-9 for pr, yr in STUDY_RUN_ZONES)]


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


def _worst(cov: dict[str, float], names: list[str]) -> tuple[str, float]:
    n = min(names, key=lambda k: cov[k])
    return n, cov[n]


def record(r: dict, policy: str, cell: Cell, source: str, origin: Key | None = None) -> dict:
    """One frontier cell from a search result (study._search_one or the study's comparisons row) or a re-evaluation."""
    items = geo.items()
    out = {"policy": policy, "d_m": cell[0], "theta_deg": cell[1], "label": label(cell), "source": source,
           "from": None if origin is None else {"policy": origin[0], "d_m": origin[1][0], "theta_deg": origin[1][1]},
           "pose_a": r["pose_a"], "pose_b": r["pose_b"]}
    ce = r["coverage_eroded"]
    out["pass"] = all(ce[n] >= 1.0 for n in items.gate_a)
    out["relay_pass"] = all(ce[n] >= 1.0 for n in items.gate_a_relay)
    for tag, cov in (("eroded", ce), ("map", r["coverage_map"])):
        kn, kv = _worst(cov, list(items.kp))
        gn, gv = _worst(cov, items.gate_a)
        out[tag] = {"keypoints_worst_item": kn, "keypoints_worst": kv, "hem2": cov["hem2"], "hem_relay": cov["hem_relay"],
                    "hem_any": cov["hem_any"], "gate_a_worst_item": gn, "gate_a_worst": gv,
                    "core_side_pairs_worst": _worst(cov, items.core_side_pairs)[1]}
    for k in ("n_candidate_poses", "wall_s"):
        if k in r:
            out[k] = r[k]
    return out


def frontier(recs: dict[Key, dict], policy: str, key: str = "pass") -> list[Cell]:
    """Maximal passing cells of a policy: passing, and inside no other passing cell."""
    ok = [c for c in cells() if (policy, c) in recs and recs[(policy, c)][key]]
    return [c for c in ok if not any(c2 != c and inside(c, c2) for c2 in ok)]


# ---------------------------------------------------------------------------
# Resolution with monotonicity
# ---------------------------------------------------------------------------


def _containers(k: Key, recs: dict[Key, dict], policies: tuple[str, ...]) -> list[Key]:
    """Passing resolved keys whose zone contains k's zone: first those under a policy within k's policy (monotone,
    same policy first, closest zone first), then those under any other policy (cross-checks), closest first."""
    p, c = k
    out = [k2 for k2, r in recs.items() if k2 != k and r["pass"] and inside(c, k2[1])]
    return sorted(out, key=lambda k2: (not policy_within(k2[0], p), k2[0] != p, zone_volume(k2[1]),
                                       policies.index(k2[0]) if k2[0] in policies else 99))


def _inherit(k: Key, recs: dict[Key, dict], reevaluate: Callable[[Key, dict], dict | None],
             policies: tuple[str, ...], tried: dict[Key, list]) -> dict | None:
    """k's record from a passing container's placement re-evaluated on k (None if none passes there).

    source: 'inherited' when the container's policy is within k's (monotonicity: expected to pass), else
    'cross-check' (another policy's placement that happens to pass under k's policy too: an existence proof).
    """
    for k2 in _containers(k, recs, policies):
        if k2 in tried.setdefault(k, []):
            continue
        r = reevaluate(k, recs[k2])
        if r is not None and r["pass"]:
            src = "inherited" if policy_within(k2[0], k[0]) else "cross-check"
            return r | {"source": src, "from": {"policy": k2[0], "d_m": k2[1][0], "theta_deg": k2[1][1]}}
        tried[k].append(k2)
    return None


def resolve(policies: tuple[str, ...], known: dict[Key, dict], search: Callable[[list[Key]], list[dict]],
            reevaluate: Callable[[Key, dict], dict | None]) -> tuple[dict[Key, dict], dict]:
    """Every (policy, cell) of the grid, largest zones first (see the module docstring).

    known: records taken as given (the study's own rows). search(keys) -> records, in order.
    reevaluate(key, container_record) -> a record of the container's placement on key's zone and
    policy, or None if the placement is not valid there (base keep-out, base distance).
    Returns (records, stats).
    """
    recs: dict[Key, dict] = {}
    tried: dict[Key, list] = {}
    stats = {"searched": 0, "inherited": 0, "closure": 0, "cross-check": 0, "from_study": 0, "reevaluations": 0}

    def reeval(k: Key, r2: dict) -> dict | None:
        stats["reevaluations"] += 1
        return reevaluate(k, r2)

    for lev in sorted({level(c) for c in cells()}, reverse=True):
        at = [(p, c) for p in policies for c in cells() if level(c) == lev]
        todo: list[Key] = []
        for k in at:
            if k in known:
                recs[k] = known[k]
                stats["from_study"] += 1
                continue
            r = _inherit(k, recs, reeval, policies, tried)
            if r is not None:
                recs[k] = r
                stats[r["source"]] += 1
            else:
                todo.append(k)
        if todo:
            for k, r in zip(todo, search(todo), strict=True):
                recs[k] = r | ({"inherit_failed_from": [list(t) for t in tried[k]]} if tried.get(k) else {})
            stats["searched"] += len(todo)
        changed = True
        while changed:  # closure: a failed cell against every passing container resolved since (same zone, other policies)
            changed = False
            for k in at:
                if recs[k]["pass"]:
                    continue
                r = _inherit(k, recs, reeval, policies, tried)
                if r is not None:
                    prev = recs[k]
                    src = "closure" if r["source"] == "inherited" else "cross-check"
                    recs[k] = r | {"source": src, "own_result": {x: prev[x] for x in ("source", "pose_a", "pose_b", "eroded", "map")}}
                    stats[src] += 1
                    changed = True
    return recs, stats


def verification_targets(recs: dict[Key, dict], policies: tuple[str, ...] = POLICY_ORDER,
                         max_n: int = MAX_VERIFIED) -> list[dict]:
    """The largest passing zone of the least tilted policy that passes anywhere, then its failing grid neighbours outside it."""
    for p in policies:
        fr = frontier(recs, p)
        if not fr:
            continue
        best = max(fr, key=lambda c: (zone_volume(c), c[0]))
        out = [{"role": "largest passing zone", "policy": p, "cell": best}]
        i, j = D_M.index(best[0]), THETA_DEG.index(best[1])
        for nb in ((D_M[i + 1], best[1]) if i + 1 < len(D_M) else None,
                   (best[0], THETA_DEG[j + 1]) if j + 1 < len(THETA_DEG) else None):
            if nb is not None and not recs[(p, nb)]["pass"]:
                out.append({"role": "neighbour just outside", "policy": p, "cell": nb})
        return out[:max_n]
    return []


def cross_check_all(recs: dict[Key, dict], reevaluate: Callable[[Key, dict], dict | None]) -> dict:
    """Post-hoc check of a finished frontier against the local search missing a pass.

    Every recorded placement is re-evaluated on every FAILING (policy, cell) inside its zone, under the
    failing cell's policy, whatever policy found the placement. Returns the number of evaluations, the cells
    some other placement passes ('flipped'; empty means the frontier stands) and, per failing cell that
    another placement improves, the best one ('improved', on the eroded maps' Gate A worst item).
    """
    flipped, improved, n = [], {}, 0
    for k, r in recs.items():
        if r["pass"]:
            continue
        best = None
        for k2, r2 in recs.items():
            if k2 == k or not inside(k[1], k2[1]):
                continue
            e = reevaluate(k, r2)
            n += 1
            if e is None:
                continue
            key = (e["pass"], e["eroded"]["gate_a_worst"])
            if best is None or key > best[0]:
                best = (key, k2, e)
        if best is None:
            continue
        (ok, worst), k2, e = best
        src = {"policy": k2[0], "d_m": k2[1][0], "theta_deg": k2[1][1]}
        if ok:
            flipped.append({"policy": k[0], "cell": list(k[1]), "from": src})
        if worst > r["eroded"]["gate_a_worst"]:
            improved[f"{k[0]}|{label(k[1])}"] = {
                "own_gate_a_worst_eroded": r["eroded"]["gate_a_worst"], "from": src,
                "gate_a_worst_eroded": e["eroded"]["gate_a_worst"], "gate_a_worst_item_eroded": e["eroded"]["gate_a_worst_item"],
                "gate_a_worst_map": e["map"]["gate_a_worst"], "pass": ok}
    return {"evaluations": n, "flipped": flipped, "improved": improved}


# ---------------------------------------------------------------------------
# The study's search and evaluation on one zone
# ---------------------------------------------------------------------------


def zone_config(c: Cell) -> Tier1Config:
    return Tier1Config(pos_range=c[0], yaw_range=math.radians(c[1]))


def job(params: fs.ShirtParams, k: Key) -> dict:
    p, c = k
    return {"size": SIZE, "params": params, "policy": p, "pos_range": c[0], "yaw_range_deg": c[1],
            "hypothetical": f"Tier-1 zone {label(c)} (frontier; spec 1's original zone is +-8 cm, +-20 deg)"}


class Evaluator:
    """Re-evaluates a placement on another zone and policy (the eroded and full maps; base keep-out and distance)."""

    def __init__(self, params: fs.ShirtParams, tables: dict):
        self.params, self.tables = params, tables
        self.items = geo.items()
        self.fp = geo.base_footprint("left")
        self._zone: dict[Cell, tuple] = {}

    def zone(self, c: Cell) -> tuple:
        if c not in self._zone:
            config = zone_config(c)
            samples = geo.zone_samples(config.pos_range, math.degrees(config.yaw_range))
            valid, _ = se.make_validator(self.params, config, self.fp)
            self._zone[c] = (geo.targets_zone(self.params, samples, config), valid)
        return self._zone[c]

    def __call__(self, k: Key, container: dict) -> dict | None:
        p, c = k
        targets, valid = self.zone(c)
        pa = se.Pose(container["pose_a"][0], container["pose_a"][1], math.radians(container["pose_a"][2]))
        pb = se.Pose(container["pose_b"][0], container["pose_b"][1], math.radians(container["pose_b"][2]))
        if not (valid(pa) and valid(pb)) or math.hypot(pa.x - pb.x, pa.y - pb.y) < se.min_base_distance(self.fp):
            return None
        ev_e = se.evaluate_pair(*self.tables[p]["eroded"], pa, pb, targets, self.items)
        ev_f = se.evaluate_pair(*self.tables[p]["full"], pa, pb, targets, self.items)
        r = {"pose_a": pa.as_list(), "pose_b": pb.as_list(),
             "coverage_eroded": {n: round(float(ev_e[n].mean()), 4) for n in self.items.names},
             "coverage_map": {n: round(float(ev_f[n].mean()), 4) for n in self.items.names}}
        return record(r, p, c, "reevaluated")


def known_from_study(result: dict) -> dict[Key, dict]:
    """Section 3.6's rows on this grid (the study's three policies), from the study's result.json."""
    out = {}
    for r in result["comparisons"]:
        if r["size"] != SIZE or r["default_orientation"] or abs(r["scale"] - 1.0) > 1e-12:
            continue
        c = (round(r["pos_range_m"], 6), round(r["yaw_range_deg"], 6))
        for cell in study_cells():
            if abs(cell[0] - c[0]) < 1e-9 and abs(cell[1] - c[1]) < 1e-9 and r["policy"] in st.POLICY_ORDER:
                out[(r["policy"], cell)] = record(r, r["policy"], cell, f"study {STUDY_RUN_ID} (section 3.6)")
    return out


def tables_for(maps: dict[str, rm.ReachMap], policies: tuple[str, ...] = POLICY_ORDER) -> dict:
    return {p: {"eroded": se.policy_tables(maps, p, True), "full": se.policy_tables(maps, p, False)} for p in policies}


def frontier_config(maps_meta: dict, maps_path: str) -> dict:
    return {
        "source_run": STUDY_RUN_ID,
        "reach_maps": {"path": maps_path, "config_hash": maps_meta.get("config_hash")},
        "size": SIZE,
        "zone_samples": {"pos_fraction": list(geo.POS_FRACTIONS),
                         "yaw_fraction": list(geo.YAW_FRACTIONS),
                         "scale": geo.SCALE_STEPS, "n": 375},
        "d_m": D_M,
        "theta_deg": THETA_DEG,
        "policies": {p: se.policy_families(p) for p in POLICY_ORDER},
        "pass_rule": "study.choose() rule 1: every fold keypoint and hem2 on 100% of the zone's samples, eroded maps",
        "relay_rule": "every fold keypoint and hem_any (hem2 or the relay) on 100%, eroded maps",
        "search": {
            "function": "study._search_one", "pos_step_m": se.POS_STEP_M, "yaw_step_deg": se.YAW_STEP_DEG,
            "half_width_m": se.SEARCH_HALF_WIDTH_M, "base_clearance_m": se.BASE_CLEARANCE_M,
            "shirt_clearance_m": se.SHIRT_CLEARANCE_M, "seed_spacing_m": se.SEED_SPACING_M,
            "objective": "grouped leximin on the eroded maps (search.py)",
        },
        "monotonicity": "largest cells first; a cell inside a passing cell (policy within) is re-evaluated with that placement, "
                        "searched only if that fails; failed cells re-checked against passing containers after each level",
        "from_study": [label(c) for c in study_cells()],
        "verify": {"max_points": MAX_VERIFIED, "exhaustive_frac": 0.02, "seed": st.ve_seed(), "park_samples": ve.PARK_SAMPLES},
        "ik_config": asdict(IKConfig()),
        "items": geo.items().names,
    }


def _verified_summary(v: dict) -> dict:
    s = v["summary"]
    it = s["items"]
    return {
        "placement": v["placement"], "nominal_shirt_yaw_deg": v["nominal_shirt_yaw_deg"], "layout": v["layout"],
        "gate_a_pass": s["gate_a_items_all_covered"], "gate_a_worst_item": s["gate_a_worst_item"],
        "gate_a_worst_fraction": s["gate_a_worst_fraction"],
        "relay_pass": s["gate_a_relay_items_all_covered"], "relay_worst_item": s["gate_a_relay_worst_item"],
        "relay_worst_fraction": s["gate_a_relay_worst_fraction"],
        "keypoints_worst_item": s["keypoints_worst_item"], "keypoints_worst_fraction": s["keypoints_worst_fraction"],
        "hem2": it["hem2"]["fraction"], "hem_relay": it["hem_relay"]["fraction"], "hem_any": it["hem_any"]["fraction"],
        "core_side_pairs_worst_fraction": s["core_side_pairs_worst_fraction"],
        "pos_err_mm": s["pos_err_mm"], "rot_err_mrad": s["rot_err_mrad"], "sigma_min_m_per_rad": s["sigma_min_m_per_rad"],
        "joint_margin_rad": s["joint_margin_rad"], "arm_arm_min_mm": s["arm_arm_min_mm"], "table_min_mm": s["table_min_mm"],
        "solutions_by_family": s["solutions_by_family"],
        "map_said_reachable_but_ik_failed": s["map_said_reachable_but_ik_failed"],
        "map_skipped_exhaustively_checked": s["map_skipped_exhaustively_checked"],
        "map_skipped_but_reachable": s["map_skipped_but_reachable"],
        "wall_s": v["wall_s"],
    }


def run(maps: dict[str, rm.ReachMap], study_result: dict | None, workers: int, verify: bool = True) -> tuple[dict, dict]:
    """(frontier document, raw verification results)."""
    params = fs.size_candidates()[SIZE].params
    tables = tables_for(maps)
    known = known_from_study(study_result) if study_result else {}
    evaluator = Evaluator(params, tables)
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers, initializer=st._init_search, initargs=(tables,)) as pool:

        def search(keys: list[Key]) -> list[dict]:
            res = pool.map(st._search_one, [job(params, k) for k in keys], chunksize=1)
            return [record(r, k[0], k[1], "searched") for k, r in zip(keys, res, strict=True)]

        recs, stats = resolve(POLICY_ORDER, known, search, evaluator)
    search_wall = time.time() - t0
    doc: dict = {
        "size": SIZE,
        "grid": {"d_m": D_M, "theta_deg": THETA_DEG},
        "policies": {p: se.policy_families(p) for p in POLICY_ORDER},
        "cells": [recs[(p, c)] for p in POLICY_ORDER for c in cells()],
        "frontier": {p: [list(c) for c in frontier(recs, p)] for p in POLICY_ORDER},
        "relay_frontier": {p: [list(c) for c in frontier(recs, p, "relay_pass")] for p in POLICY_ORDER},
        "stats": stats,
        "search_wall_s": round(search_wall, 1),
    }
    raw: dict = {}
    targets = verification_targets(recs)
    doc["verification_targets"] = [{"role": t["role"], "policy": t["policy"], "cell": list(t["cell"])} for t in targets]
    doc["verified"] = []
    if verify and targets:
        park, park_info = ve.park_pose()
        doc["park_q_rad"] = [round(float(x), 6) for x in park]
        doc["park_info"] = park_info
        if study_result:
            doc["park_matches_study"] = bool(np.allclose(park, study_result["park_q_rad"], atol=1e-6))
        for t in targets:
            rec = recs[(t["policy"], t["cell"])]
            r = {"policy": t["policy"], "pose_a": rec["pose_a"], "pose_b": rec["pose_b"],
                 "pos_range_m": t["cell"][0], "yaw_range_deg": t["cell"][1]}
            v = st.verify_row(r, params, maps, park, workers)
            raw[f"{t['policy']}|{label(t['cell'])}"] = v.pop("_raw")
            doc["verified"].append({"role": t["role"], "policy": t["policy"], "cell": list(t["cell"]), "label": label(t["cell"]),
                                    "map_pass": rec["pass"], "map_source": rec["source"], **_verified_summary(v)})
    return doc, raw


def metrics_of(doc: dict) -> dict:
    """The registry line's metrics: frontiers, every cell (pass flags, worst keypoint and hem2), verified rows."""
    cellm = {}
    for r in doc["cells"]:
        cellm[f"{r['policy']}|{r['label']}"] = {
            "pass": r["pass"], "relay_pass": r["relay_pass"], "source": r["source"],
            "keypoints_worst_map": r["map"]["keypoints_worst"], "hem2_map": r["map"]["hem2"], "hem_any_map": r["map"]["hem_any"],
            "keypoints_worst_eroded": r["eroded"]["keypoints_worst"], "hem2_eroded": r["eroded"]["hem2"],
            "hem_any_eroded": r["eroded"]["hem_any"],
        }
    return {
        "size": SIZE,
        "frontier": {p: [label(tuple(c)) for c in cs] for p, cs in doc["frontier"].items()},
        "relay_frontier": {p: [label(tuple(c)) for c in cs] for p, cs in doc["relay_frontier"].items()},
        "cells": cellm,
        "verified": {f"{v['policy']}|{v['label']}": {k: v[k] for k in (
            "role", "gate_a_pass", "gate_a_worst_item", "gate_a_worst_fraction", "keypoints_worst_item", "keypoints_worst_fraction",
            "hem2", "hem_any", "relay_pass", "relay_worst_fraction")} for v in doc["verified"]},
        "stats": doc["stats"],
    }


def _record_line(run_id: str, now: dt.datetime, rec: dict, cfg: dict, wall: float, metrics: dict, maps_path: str) -> None:
    line = {
        "run_id": run_id,
        "date": now.isoformat(timespec="seconds"),
        "kind": "study",
        "phase": "A",
        "gate": None,
        **rec,
        "config_hash": hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "config": cfg,
        "seeds": [st.ve_seed()],
        "wall_time_s": round(wall, 1),
        "metrics": metrics,
        "logs": [f"runs/{run_id}/frontier.json", f"runs/{run_id}/verify_raw.json", maps_path,
                 f"runs/{STUDY_RUN_ID}/result.json"],
        "media": [],
        "notes": "Gate A zone frontier for youth XS (placement study 3.8, decision 007 option 1): the study's search and pass rule "
                 "on symmetric zones +-d x +-theta, four grasp policies, monotonicity pruning; exact IK on the frontier.",
    }
    with (REPO_ROOT / "experiments" / "registry.jsonl").open("a") as f:
        f.write(json.dumps(line, separators=(",", ":")) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--maps", default=f"runs/{STUDY_RUN_ID}/reach_maps.npz",
                    help="reach maps (default: the study's; computed afresh, deterministically, if the file is missing)")
    ap.add_argument("--study", default=f"runs/{STUDY_RUN_ID}/result.json",
                    help="the study's result.json (its section 3.6 rows are reused; if missing, those cells are searched)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--no-record", action="store_true")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--out", help="with --no-record: write frontier.json here")
    ap.add_argument("--cross-check", metavar="RUN_ID",
                    help="post-hoc: re-evaluate every placement of runs/RUN_ID/frontier.json on the failing cells inside "
                         "its zone (cross_check_all); writes runs/RUN_ID/cross_check.json, no registry line")
    ap.add_argument("--sizes", action="store_true", help="print the toddler-chart context (size_context) and exit")
    ap.add_argument("--verify-cells", nargs="+", metavar="RUN_ID_THEN_CELLS",
                    help="RUN_ID POLICY:D_CM:THETA_DEG [...]: exact IK at the search placement runs/RUN_ID/frontier.json "
                         "recorded for each cell; its own run (runs/<run_id>/frontier_ik.json, registry line)")
    args = ap.parse_args(argv)
    if args.cross_check:
        return cross_check_main(args.cross_check)
    if args.verify_cells:
        if len(args.verify_cells) < 2:
            ap.error("--verify-cells needs RUN_ID and at least one POLICY:D_CM:THETA_DEG")
        return verify_cells_main(args.verify_cells[0], args.verify_cells[1:], args.workers, not args.no_record, args.out)
    if args.sizes:
        print(json.dumps(size_context(), indent=1))
        return 0
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + "-" + RUN_SLUG
    record_run = not args.no_record
    rec = robot_sim.run_record_fields(REPO_ROOT) if record_run else {}
    if rec.get("dirty"):
        print("WARNING: a tree is dirty; the registry line will say dirty: true")
    t0 = time.time()
    maps_path = Path(args.maps)
    maps_abs = maps_path if maps_path.is_absolute() else REPO_ROOT / maps_path
    code_hash = hashlib.sha256(json.dumps(rm.config_dict(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if maps_abs.exists():
        maps, meta = rm.load(maps_abs)
        if meta.get("config_hash") != code_hash or set(meta["families_computed"]) != set(rm.FAMILIES):
            raise SystemExit(f"{maps_path}: reach-map config hash {meta.get('config_hash')} != this code's {code_hash}")
    else:
        maps, times = rm.compute_maps(list(rm.FAMILIES), args.workers)
        meta = {"config_hash": code_hash, "families_computed": list(rm.FAMILIES), "wall_time_s": times["total_s"]}
    study_path = Path(args.study)
    study_abs = study_path if study_path.is_absolute() else REPO_ROOT / study_path
    study_result = json.loads(study_abs.read_text()) if study_abs.exists() else None
    maps_ref = str(maps_path) if maps_abs.exists() and not maps_path.is_absolute() else f"runs/{run_id}/reach_maps.npz"
    cfg = frontier_config(meta, maps_ref)
    doc, raw = run(maps, study_result, args.workers, verify=not args.no_verify)
    wall = time.time() - t0
    doc["run_id"] = run_id if record_run else None
    doc["config"] = cfg
    doc["wall_s"] = round(wall, 1)
    metrics = metrics_of(doc)
    print(json.dumps({k: metrics[k] for k in ("frontier", "relay_frontier", "verified", "stats")}, indent=1))
    if not record_run:
        if args.out:
            os.makedirs(args.out, exist_ok=True)
            Path(args.out, "frontier.json").write_text(json.dumps(doc, indent=1, default=float) + "\n")
            Path(args.out, "verify_raw.json").write_text(json.dumps(raw, default=float) + "\n")
        return 0
    log_dir = REPO_ROOT / "runs" / run_id
    log_dir.mkdir(parents=True, exist_ok=True)
    if not maps_abs.exists():
        rm.save(log_dir / "reach_maps.npz", maps, meta | {"config": rm.config_dict()})
    (log_dir / "frontier.json").write_text(json.dumps(doc, indent=1, default=float) + "\n")
    (log_dir / "verify_raw.json").write_text(json.dumps(raw, default=float) + "\n")
    _record_line(run_id, now, rec, cfg, wall, metrics, maps_ref)
    print(f"wrote runs/{run_id}/ and registry line {run_id}")
    return 0


# Option (2) context (not a size candidate, never searched): Gildan's toddler tee, the smallest sizes of the maker
# of decision 005's youth chart. Rows exactly as printed (the sheet prints no unit; inches, as on the 5000B sheet).
TODDLER_CHART = {
    "title": "Gildan Heavy Cotton Toddler T-Shirt 5100P, SPEC SHEET + MEASUREMENTS",
    "url": "https://www.blankstyle.com/files/specs/9385/SpecSheetMeasurements_5100P.pdf",
    "fetched": "2026-12-02",
    "table": "PRODUCT MEASUREMENTS (page 2)",
    "definitions": {
        "body_length_at_front": "Measure from high point shoulder to lowest point of hem at front.",
        "chest": "Measured across the chest one inch below armhole when laid flat.",
        "sleeve_length": "Start at center of neck and measure down shoulder, down sleeve to hem.",
    },
    "rows": {  # size: (body length at front, chest, sleeve length), inches
        "2T": (15.0, 11.0, 9.0), "3T": (16.0, 12.0, 10.0), "4T": (17.0, 13.0, 11.0),
        "5T": (18.0, 14.0, 11.5), "6T": (19.0, 15.0, 12.5),
    },
}


def size_context(scales: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8, 0.9)) -> dict:
    """Toddler chart rows next to the study's scaled youth-XS rows: chest, body length, ratio to youth XS, flat span.

    A toddler row's flat span uses decision 005's shape priors (fs.params_from_chart) with its body length at
    front taken as the body length at back and its sleeve from the centre of the neck as the sleeve from the
    centre back: proportion assumptions, UNVERIFIED. A scaled row is youth XS scaled uniformly.
    """
    pri = fs.load_size_priors()
    ratios = fs.shape_ratios(pri)
    xs_row = pri["candidates"][SIZE]
    xs_len, xs_chest, xs_sleeve = xs_row["body_length_at_back"], xs_row["chest"], xs_row["sleeve_length_from_center_back"]
    xs_span = fs.flat_span(fs.size_candidates()[SIZE].params)
    inch = 0.0254
    out = {"youth_xs": {"chest_in": xs_chest, "body_length_in": xs_len, "sleeve_in": xs_sleeve,
                        "flat_span_m": [round(x, 4) for x in xs_span]},
           "scaled": {}, "toddler": {}}
    for k in scales:
        out["scaled"][f"x{k:g}"] = {"chest_in": round(xs_chest * k, 3), "body_length_in": round(xs_len * k, 3),
                                   "chest_m": round(xs_chest * k * inch, 4), "body_length_m": round(xs_len * k * inch, 4),
                                   "flat_span_m": [round(x * k, 4) for x in xs_span]}
    for name, (length, chest, sleeve) in TODDLER_CHART["rows"].items():
        span = fs.flat_span(fs.params_from_chart(length, chest, sleeve, ratios))
        out["toddler"][name] = {"chest_in": chest, "body_length_in": length, "sleeve_in": sleeve,
                                "chest_m": round(chest * inch, 4), "body_length_m": round(length * inch, 4),
                                "chest_vs_xs": round(chest / xs_chest, 3), "length_vs_xs": round(length / xs_len, 3),
                                "sleeve_vs_xs": round(sleeve / xs_sleeve, 3),
                                "flat_span_m_UNVERIFIED_proportions": [round(x, 4) for x in span]}
    return out


def cross_check_main(run_id: str) -> int:
    run_dir = REPO_ROOT / "runs" / run_id
    doc = json.loads((run_dir / "frontier.json").read_text())
    maps_path = REPO_ROOT / doc["config"]["reach_maps"]["path"]
    maps, meta = rm.load(maps_path)
    if meta.get("config_hash") != doc["config"]["reach_maps"]["config_hash"]:
        raise SystemExit(f"{maps_path} is not the run's reach maps")
    recs = {(r["policy"], (r["d_m"], r["theta_deg"])): r for r in doc["cells"]}
    t0 = time.time()
    out = cross_check_all(recs, Evaluator(fs.size_candidates()[doc["size"]].params, tables_for(maps, tuple(doc["policies"]))))
    out |= {"run_id": run_id, "bimanual_fold_commit": robot_sim.head_commit(REPO_ROOT), "wall_s": round(time.time() - t0, 1)}
    (run_dir / "cross_check.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


# ---------------------------------------------------------------------------
# Exact IK on chosen cells of a finished run (--verify-cells)
# ---------------------------------------------------------------------------


def parse_cell(spec: str) -> Key:
    """'from_above:2:10' -> ('from_above', (0.02, 10.0)): a policy and a cell of the grid, position in cm, yaw in deg."""
    try:
        p, d_cm, th = spec.split(":")
        d, t = float(d_cm) / 100.0, float(th)
    except ValueError as e:
        raise ValueError(f"{spec!r}: expected POLICY:D_CM:THETA_DEG, e.g. from_above:2:10") from e
    if p not in POLICY_ORDER:
        raise ValueError(f"{spec!r}: policy must be one of {POLICY_ORDER}")
    for c in cells():
        if abs(c[0] - d) < 1e-9 and abs(c[1] - t) < 1e-9:
            return p, c
    raise ValueError(f"{spec!r}: not a cell of the grid (d in {[x * 100 for x in D_M]} cm, theta in {list(THETA_DEG)} deg)")


def _cell_record(doc: dict, k: Key) -> dict:
    p, c = k
    for r in doc["cells"]:
        if r["policy"] == p and abs(r["d_m"] - c[0]) < 1e-9 and abs(r["theta_deg"] - c[1]) < 1e-9:
            return r
    raise KeyError(f"{p} {label(c)} is not in the frontier document")


def verify_cells(doc: dict, keys: list[Key], params: fs.ShirtParams, maps: dict[str, rm.ReachMap], park: np.ndarray,
                 workers: int, verify_row: Callable = st.verify_row) -> tuple[list[dict], dict]:
    """Exact IK (study.verify_row, as run() does) at the search placement a finished frontier document recorded for
    each (policy, cell): (verified rows in the format of doc['verified'], raw results)."""
    out, raw = [], {}
    for p, c in keys:
        rec = _cell_record(doc, (p, c))
        r = {"policy": p, "pose_a": rec["pose_a"], "pose_b": rec["pose_b"], "pos_range_m": c[0], "yaw_range_deg": c[1]}
        v = verify_row(r, params, maps, park, workers)
        raw[f"{p}|{label(c)}"] = v.pop("_raw")
        out.append({"role": "extra check", "policy": p, "cell": list(c), "label": label(c), "map_pass": rec["pass"],
                    "map_source": rec["source"], **_verified_summary(v)})
    return out, raw


def ik_config(doc: dict, specs: list[str]) -> dict:
    keys = [parse_cell(x) for x in specs]
    src_cfg = doc["config"]
    return {
        "source_run": doc["run_id"],
        "source_config_hash": hashlib.sha256(json.dumps(src_cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "reach_maps": src_cfg["reach_maps"],
        "size": doc["size"],
        "cells": [f"{p}|{label(c)}" for p, c in keys],
        "placement": "the source run's search placement of each cell (frontier.json cells[].pose_a, pose_b)",
        "verify": {"function": "study.verify_row", **src_cfg["verify"]},
        "ik_config": asdict(IKConfig()),
    }


_IK_METRIC_KEYS = ("role", "map_pass", "gate_a_pass", "gate_a_worst_item", "gate_a_worst_fraction", "keypoints_worst_item",
                   "keypoints_worst_fraction", "hem2", "hem_any", "relay_pass", "relay_worst_fraction",
                   "core_side_pairs_worst_fraction", "arm_arm_min_mm", "table_min_mm", "pos_err_mm", "rot_err_mrad")


def _record_ik_line(run_id: str, now: dt.datetime, rec: dict, cfg: dict, wall: float, verified: list[dict],
                    maps_path: str) -> None:
    src = cfg["source_run"]
    line = {
        "run_id": run_id, "date": now.isoformat(timespec="seconds"), "kind": "study", "phase": "A", "gate": None, **rec,
        "config_hash": hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "config": cfg, "seeds": [st.ve_seed()], "wall_time_s": round(wall, 1),
        "metrics": {"verified": {f"{v['policy']}|{v['label']}": {k: v[k] for k in _IK_METRIC_KEYS if k in v} for v in verified}},
        "logs": [f"runs/{run_id}/frontier_ik.json", f"runs/{run_id}/verify_raw.json", f"runs/{src}/frontier.json", maps_path],
        "media": [],
        "notes": f"Exact IK at the search placement of chosen Gate A frontier cells of run {src} (placement study 3.8, "
                 "decision 007 option 1).",
    }
    with (REPO_ROOT / "experiments" / "registry.jsonl").open("a") as f:
        f.write(json.dumps(line, separators=(",", ":")) + "\n")


def verify_cells_main(src_run: str, specs: list[str], workers: int, record_run: bool, out_dir: str | None) -> int:
    doc = json.loads((REPO_ROOT / "runs" / src_run / "frontier.json").read_text())
    if doc.get("run_id") != src_run:
        raise SystemExit(f"runs/{src_run}/frontier.json carries run_id {doc.get('run_id')!r}")
    keys = [parse_cell(x) for x in specs]
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + "-" + IK_RUN_SLUG
    rec = robot_sim.run_record_fields(REPO_ROOT) if record_run else {}
    if rec.get("dirty"):
        print("WARNING: a tree is dirty; the registry line will say dirty: true")
    t0 = time.time()
    maps_path = doc["config"]["reach_maps"]["path"]
    maps, meta = rm.load(REPO_ROOT / maps_path)
    if meta.get("config_hash") != doc["config"]["reach_maps"]["config_hash"]:
        raise SystemExit(f"{maps_path} is not the reach maps of run {src_run}")
    park, _ = ve.park_pose()
    if not np.allclose(park, doc["park_q_rad"], atol=1e-6):
        raise SystemExit(f"the park pose differs from run {src_run}'s")
    cfg = ik_config(doc, specs)
    verified, raw = verify_cells(doc, keys, fs.size_candidates()[doc["size"]].params, maps, park, workers)
    wall = time.time() - t0
    out = {"run_id": run_id if record_run else None, "source_run": src_run, "config": cfg, "verified": verified,
           "park_q_rad": [round(float(x), 6) for x in park], "wall_s": round(wall, 1)}
    print(json.dumps({f"{v['policy']}|{v['label']}": {k: v[k] for k in _IK_METRIC_KEYS if k in v} for v in verified}, indent=1))
    if not record_run:
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            Path(out_dir, "frontier_ik.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
        return 0
    log_dir = REPO_ROOT / "runs" / run_id
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "frontier_ik.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    (log_dir / "verify_raw.json").write_text(json.dumps(raw, default=float) + "\n")
    _record_ik_line(run_id, now, rec, cfg, wall, verified, maps_path)
    print(f"wrote runs/{run_id}/ and registry line {run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
