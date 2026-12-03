"""The Tier-1 T-shirt fold task package: models/task/tier1_fold.json and its loader (decision 021).

The package is data that robot-sim's "Bimanual T-shirt fold" example and every native runner read: the start
distribution, the shirt's keypoints, the three-step fold and the success metric's parameters, in the rig's
zone frame (models/rig/rig.json). It holds no number of its own. Every value is generated from the code and
files that already define it, so the package cannot drift from them:

- start distribution: training.garment.tier1 (decision 020's +-2 cm / +-7.5 deg), the nominal pose and target
  size in models/rig/placement.json (decisions 007, 020), the size scale in training/garment/size_priors.json
  and the proportion, wrinkle and tuck priors in training/garment/garment_randomization.json (decision 027);
- keypoints and the fold sequence: training.garment.flat_shirt (decision 005);
- success metric: training.eval.fold_metric's constants (spec 1) and the rig's work surface for the table;
- held-out seeds: experiments/heldout_seeds.json by set name and file hash only (never the seeds).

Usage:
    python -m training.task_package           # write models/task/tier1_fold.json
    python -m training.task_package --check   # exit 1 if the committed file differs from a fresh build

Loader:
    task = load_task()
    task.tier1_config()      # training.garment.tier1.Tier1Config at the package's nominal pose
    task.metric_params()     # training.eval.fold_metric.MetricParams
    task.table_bounds()      # (xmin, xmax, ymin, ymax) of the table top, zone frame, for fold_metric.evaluate
    task.target_params()     # the target shirt's training.garment.flat_shirt.ShirtParams
    task.heldout_seeds("S2") # a held-out set, read from experiments/heldout_seeds.json (gate runs only)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
TASK_DIR = REPO_ROOT / "models" / "task"
TASK_JSON = TASK_DIR / "tier1_fold.json"
FORMAT = "bimanual-fold-task/1"
PLACEMENT = "models/rig/placement.json"
RIG_JSON = "models/rig/rig.json"
RANDOMIZATION = "training/garment/garment_randomization.json"
SIZE_PRIORS = "training/garment/size_priors.json"
HELDOUT = "experiments/heldout_seeds.json"
SPEC1_START = ("one T-shirt of the measured size lies flattened on the table, front up, in the orientation the "
               "placement study picks (default: collar away from the arms) ... with natural wrinkles and at most "
               "one sleeve or corner tucked under")
SPEC1_FOLD = ("left side and sleeve to the centre line, right side and sleeve to the centre line, then hem up to "
              "the collar. The result is a rectangle about one third of the flat width and half the flat length.")
SPEC1_SUCCESS = ("the folded footprint matches the target rectangle with IoU >= 0.70 in the shirt's starting frame, "
                 "covers <= 40% of the flat footprint, no vertex hangs off the table, and the policy finishes within "
                 "12 steps.")
KEYPOINT_DEFINITIONS = {
    # Per side (viewer's left = -x, right = +x, seen from the hem; training.garment.flat_shirt).
    "hps": "high point shoulder: where the neckband seam meets the shoulder line",
    "shoulder": "shoulder point: the outer end of the shoulder line, where the sleeve's top fold starts",
    "sleeve_hem_top": "upper corner of the sleeve hem (end of the sleeve's top fold)",
    "sleeve_hem_bottom": "lower corner of the sleeve hem (end of the underarm edge)",
    "sleeve_tip": "midpoint of the sleeve hem",
    "armpit": "underarm point: where the underarm edge meets the side of the body",
    "hem": "hem corner: where the side of the body meets the hem",
    # Centre line.
    "collar_front": "front neck seam at centre front",
    "collar_back": "back neck seam at centre back",
    "hem_centre": "midpoint of the hem",
}
# The held-out sets a Tier-1 fold runner evaluates on. T2 (spec 1, Gate T2) is left out: its starts are Tier 2's
# crumpled drop, which this package's start distribution does not describe.
GATE_SETS = ("S1", "S2", "validation", "benchmark")


def _sha256(rel: str) -> str:
    return hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest()


def _json(rel: str) -> dict:
    return json.loads((REPO_ROOT / rel).read_text())


def _r(x: float, nd: int = 6) -> float:
    v = round(float(x), nd)
    return 0.0 if v == 0 else v


def _pt(v) -> list[float]:
    return [_r(a) for a in np.asarray(v, float).ravel()]


def work_surface_bounds(rig: dict | None = None) -> list[float]:
    """The table top (xmin, xmax, ymin, ymax) from the rig manifest's work surface (zone frame, m)."""
    rig = rig or _json(RIG_JSON)
    ws = next(o for o in rig["staticObjects"] if o.get("role") == "work_surface")
    return [float(v) for v in ws["bounds_xy_m"]]


def build_task() -> dict:
    from training.eval import fold_metric as fm
    from training.garment import flat_shirt as fs
    from training.garment import tier1

    placement = _json(PLACEMENT)
    rnd = _json(RANDOMIZATION)
    heldout = _json(HELDOUT)
    sh = placement["shirt"]
    p = fs.ShirtParams(**sh["params_m"])
    nom = sh["nominal_pose"]
    yaw0 = math.radians(nom["yaw_deg"])
    to_zone = lambda v: tier1.shirt_to_zone(np.asarray(v, float), nom["x"], nom["y"], yaw0)[0]  # noqa: E731
    lo, hi = fs.size_scale_range()
    kps = fs.keypoints(p)
    keypoints = []
    for name in sorted(kps):
        base = name.rsplit("_", 1)[0] if name.endswith(("_left", "_right")) else name
        keypoints.append({
            "name": name,
            "definition": KEYPOINT_DEFINITIONS[base],
            "fold_keypoint": name in fs.FOLD_KEYPOINTS,
            "shirt_frame_m": _pt(kps[name]),
            "nominal_zone_m": _pt(to_zone(kps[name])),
        })
    steps = []
    for st in fs.fold_plan(p):
        side = {"left_side": "x < -W/4 (W = body width)", "right_side": "x > +W/4 (W = body width)", "hem_up": "y < 0"}[st.name]
        steps.append({
            "name": st.name,
            "line": {"point_shirt_m": _pt(st.line.point), "normal_into_moving_part": _pt(st.line.normal)},
            "moving_part": f"the shirt-frame points with {side}",
            "picks": sorted(st.picks),
            "nominal": {n: {"pick_zone_m": _pt(to_zone(st.picks[n])), "place_zone_m": _pt(to_zone(st.place_in_target[n]))}
                        for n in sorted(st.picks)},
        })
    rect = fs.target_rect(p)
    mp = fm.MetricParams()
    return {
        "format": FORMAT,
        "name": "tier1_tshirt_fold",
        "status": ("Accepted (decision 021). The start distribution's ranges are decision 020's (frozen); the "
                   "proportion, wrinkle and tuck ranges are decision 027's UNVERIFIED priors, frozen with the first "
                   "registry run that trains or gates on them; the hardware-phase refit replaces priors with "
                   "measurements (RULES)."),
        "decision": "docs/decisions/021-rig-and-task-package.md",
        "generated_by": "python -m training.task_package",
        "schema": "models/task/README.md",
        "rig": RIG_JSON,
        "frames": {
            "zone": "the rig's world frame (models/rig/rig.json `frame`): origin at the nominal shirt centre on the table top, z up",
            "shirt": ("training.garment.flat_shirt: origin at the body centre, +y hem to collar, +x the viewer's right "
                      "seen from the hem; a start places it at (x, y, yaw) in the zone frame"),
        },
        "spec": {"start": SPEC1_START, "fold": SPEC1_FOLD, "success": SPEC1_SUCCESS},
        "garment": {
            "target_size": sh["size_candidate"],
            "source_url": sh["source_url"],
            "source_row": sh["source_row"],
            "params_m": sh["params_m"],
            "lie": "flat, front up, collar away from the arms' base line (+y)",
            "mesh": "training.garment.mesh.build_mesh (decision 027): front and back panels with labelled keypoint vertices",
        },
        "start_distribution": {
            "tier": 1,
            "nominal_pose": {"x_m": nom["x"], "y_m": nom["y"], "yaw_deg": nom["yaw_deg"], "source": f"{PLACEMENT} shirt.nominal_pose (decision 007)"},
            "position_range_m": tier1.POS_RANGE_M,
            "yaw_range_deg": _r(math.degrees(tier1.YAW_RANGE_RAD), 9),
            "range_decision": "docs/decisions/020-connor-answers-gate-a.md",
            "size_scale_range": [lo, hi],
            "size_scale_source": f"{SIZE_PRIORS} randomization.size_scale_range (spec 6: +-10%)",
            "sampling": ("dx, dy ~ U(-position_range, +position_range), dyaw ~ U(-yaw_range, +yaw_range) about the nominal "
                         "pose, s ~ U(size_scale_range); one training_rng(seed) draw each in the order s, dx, dy, dyaw "
                         "(training.garment.tier1.sample_tier1_start). Training seeds only: reserved-range seeds raise."),
            "proportions": rnd["proportions"]["factors"],
            "wrinkles": rnd["wrinkles"],
            "tuck": rnd["tuck"],
            "garment_sampler": "training.garment.randomize.sample_garment (decision 027; proportion, wrinkle and tuck streams from SeedSequence spawn key 27)",
            "randomization_source": {"path": RANDOMIZATION, "sha256": _sha256(RANDOMIZATION), "status": rnd["status"]},
        },
        "keypoints": keypoints,
        "fold_sequence": {
            "steps": steps,
            "target_rect_shirt_m": {"xmin": _r(rect.xmin), "xmax": _r(rect.xmax), "ymin": _r(rect.ymin), "ymax": _r(rect.ymax)},
            "target_rect_rule": "[-W/4, W/4] x [0, L/2] of the episode's own shirt (decision 005)",
            "place_rule": "a pick's place is its mirror image across the step's line, folded back into the target band [-W/4, W/4] if it overhangs (flat_shirt.fold_plan place_in_target)",
            "nominal_note": "nominal = the target size at the nominal pose; an episode recomputes picks and places from its own start",
        },
        "success_metric": {
            "iou_min": mp.iou_min,
            "area_ratio_max": mp.area_ratio_max,
            "max_steps": mp.max_steps,
            "raster_cell_m": mp.cell,
            "below_table_tol_m": mp.below_table_tol,
            "table_bounds_m": work_surface_bounds(),
            "table_source": f"{RIG_JSON} staticObjects work_surface bounds_xy_m (decision 021)",
            "frame": "the episode's starting shirt frame (its Tier-1 start pose)",
            "implementation": "training.eval.fold_metric.evaluate (definitions in its docstring, decision 028)",
            "source": "training.eval.fold_metric constants IOU_MIN, AREA_RATIO_MAX, MAX_STEPS and MetricParams defaults",
        },
        "heldout_seeds": {
            "path": HELDOUT,
            "sha256": _sha256(HELDOUT),
            "frozen": heldout["frozen"],
            "training_range": heldout["training_range"],
            "reserved_range": heldout["reserved_range"],
            "sets": {n: heldout["sets"][n]["purpose"] for n in GATE_SETS},
            "rule": "Read the seeds from the file at run time, only for the gate a set is named for; never train or tune on them (RULES).",
            "gate_sampling": ("Held-out starts are drawn by the evaluation runner's own sampler, which does not exist yet "
                              "(the first gate or validation run adds it). start_distribution.sampling (sample_tier1_start) "
                              "takes training seeds only and raises on every seed in these sets."),
        },
    }


def task_text(task: dict) -> str:
    return json.dumps(task, indent=1, ensure_ascii=False) + "\n"


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TaskPackage:
    data: dict

    def tier1_config(self):
        from training.garment.tier1 import Tier1Config

        sd = self.data["start_distribution"]
        n = sd["nominal_pose"]
        return Tier1Config(nominal_x=n["x_m"], nominal_y=n["y_m"], nominal_yaw=math.radians(n["yaw_deg"]),
                           pos_range=sd["position_range_m"], yaw_range=math.radians(sd["yaw_range_deg"]))

    def metric_params(self):
        from training.eval.fold_metric import MetricParams

        sm = self.data["success_metric"]
        return MetricParams(iou_min=sm["iou_min"], area_ratio_max=sm["area_ratio_max"], max_steps=sm["max_steps"],
                            cell=sm["raster_cell_m"], below_table_tol=sm["below_table_tol_m"])

    def table_bounds(self) -> tuple[float, float, float, float]:
        b = self.data["success_metric"]["table_bounds_m"]
        return float(b[0]), float(b[1]), float(b[2]), float(b[3])

    def target_params(self):
        from training.garment.flat_shirt import ShirtParams

        return ShirtParams(**self.data["garment"]["params_m"])

    def heldout_seeds(self, name: str) -> list[int]:
        """A held-out set's seeds, read from experiments/heldout_seeds.json (whose hash must match the package).

        Only the seed list: sample_tier1_start refuses these seeds, and drawing a held-out start is the job of the
        evaluation runner's own sampler (not written yet; the first gate or validation run adds it)."""
        hs = self.data["heldout_seeds"]
        if name not in hs["sets"]:
            raise KeyError(f"held-out set {name!r} is not one of the package's {sorted(hs['sets'])}")
        if _sha256(hs["path"]) != hs["sha256"]:
            raise ValueError(f"{hs['path']} differs from the file the task package was built against")
        return [int(s) for s in _json(hs["path"])["sets"][name]["seeds"]]


def load_task(path: Path = TASK_JSON) -> TaskPackage:
    data = json.loads(Path(path).read_text())
    if data.get("format") != FORMAT:
        raise ValueError(f"{path}: format {data.get('format')!r}, expected {FORMAT!r}")
    return TaskPackage(data)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="compare with the committed file instead of writing")
    args = ap.parse_args(argv)
    text = task_text(build_task())
    if args.check:
        if not TASK_JSON.exists() or TASK_JSON.read_text() != text:
            print("models/task/tier1_fold.json is stale or missing (run python -m training.task_package)", file=sys.stderr)
            return 1
        print("models/task/tier1_fold.json is up to date")
        return 0
    TASK_DIR.mkdir(parents=True, exist_ok=True)
    TASK_JSON.write_text(text)
    print(f"wrote {TASK_JSON.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
