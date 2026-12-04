"""Per-grasp characterization of the grasp-check options (decision 033). Not the paired comparison.

    python -m training.sensors.study                 # runs/<run_id>/ + registry line
    python -m training.sensors.study --supersedes RUN_ID   # a correction (experiments/README.md)
    python -m training.sensors.study --no-record     # print only

For every option (the free baseline, each sensor alone, each sensor fused with
the baseline), both grasp kinds and two prior settings ("prior": every
parameter drawn per episode from sensor_priors.json; "nominal": every
parameter at its nominal value, reading noise only), it calibrates the kNN
check on class-balanced synthetic grasps (`synthetic.sample_state`) and
reports the confusion matrix on fresh synthetic grasps: recall per class with
Wilson 95 % intervals, balanced accuracy, and how often the check is confident
(confidence >= 0.8) and right when it is, and, for options whose device output
can saturate, how often a check reading sits at the end of its range
(`rail_fraction`). Every seed is a training-range seed (decision 001); the
paired comparison's seeds are not touched.

Each grasp is one episode: draw the episode's parameters and the grasp state
from `training_rng(seed)`, take the tare (an empty close of the same kind),
then the check reading, both from `ReadingStream(seed)`. Options read the same
episode with their own noise streams, so they are paired per seed.

The run uses no robot-sim code; its registry line records the lock's
robot-sim commit as every line does, and `robot_sim_matches_lock` says whether
the robot-sim checkout's HEAD at run time was that commit. Raw outputs go to runs/<run_id>/ and are
copied to ../bimanual-fold-raw/runs/<run_id>/.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from tools.robot_sim import _main_checkout_root, load_lock, run_record_fields
from training.seeds import training_rng, training_seed
from training.sensors import cost, models, priors, synthetic
from training.sensors.check import GraspCheck
from training.sensors.state import GRASP_KINDS, GraspClass

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_ROOT = (_main_checkout_root(REPO_ROOT) or REPO_ROOT).parent / "bimanual-fold-raw"
CAL_BASE = 330_000_000            # training range [0, 2e9); 33 for decision 033
TEST_BASE = 331_000_000
N_CAL_PER_CLASS = 600
N_TEST_PER_CLASS = 1000
CONFIDENT = 0.8
MODES = ("prior", "nominal")
KIND_OFFSET = {"top_down": 0, "scoop": 500_000}


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for k successes in n (decision 001)."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def episode_features(opts: dict[str, models.SignalModel], seed: int, cls: GraspClass, kind: str,
                     mode: str) -> tuple[dict[str, np.ndarray], dict[str, bool]]:
    """Every option's tared features for one synthetic grasp episode, and whether its check reading railed."""
    rng = training_rng(seed)
    p = priors.sample_episode(rng, mode)
    state = synthetic.sample_state(cls, kind, rng)
    assert state.true_class == cls
    out, railed = {}, {}
    for key, m in opts.items():
        stream = models.ReadingStream(seed)
        tare = m.tare(state, p, stream)
        reading = m.read(state, p, stream)
        out[key] = m.features(reading, tare, p)
        railed[key] = m.railed(reading)
    return out, railed


def collect(opts, base: int, n_per_class: int, kind: str, mode: str,
            railed: dict[str, list[bool]] | None = None) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Features and labels of 3 n_per_class grasps (classes in turn); appends rail flags to `railed` if given."""
    seeds = [training_seed(base + KIND_OFFSET[kind] + i) for i in range(3 * n_per_class)]
    feats: dict[str, list[np.ndarray]] = {k: [] for k in opts}
    labels = np.empty(len(seeds), dtype=int)
    for i, s in enumerate(seeds):
        cls = GraspClass(i % 3)
        labels[i] = int(cls)
        f, r = episode_features(opts, s, cls, kind, mode)
        for k in opts:
            feats[k].append(f[k])
            if railed is not None:
                railed.setdefault(k, []).append(r[k])
    return {k: np.vstack(v) for k, v in feats.items()}, labels


def score(y: np.ndarray, pred: np.ndarray, conf: np.ndarray) -> dict:
    conf_m = np.zeros((3, 3), dtype=int)
    for t, q in zip(y, pred):
        conf_m[t, q] += 1
    recall = {}
    for c in GraspClass:
        n = int(conf_m[c].sum())
        k = int(conf_m[c, c])
        lo, hi = wilson(k, n)
        recall[c.name.lower()] = {"rate": k / n if n else None, "wilson95": [round(lo, 4), round(hi, 4)], "n": n}
    sure = conf >= CONFIDENT
    return {
        "confusion_counts": conf_m.tolist(),
        "recall": recall,
        "balanced_accuracy": round(float(np.mean([conf_m[c, c] / conf_m[c].sum() for c in range(3)])), 4),
        "confident_fraction": round(float(sure.mean()), 4),
        "confident_accuracy": round(float((pred[sure] == y[sure]).mean()), 4) if sure.any() else None,
    }


def study(n_cal: int, n_test: int) -> dict:
    opts = models.options()
    out: dict = {}
    for mode in MODES:
        for kind in GRASP_KINDS:
            Xc, yc = collect(opts, CAL_BASE, n_cal, kind, mode)
            railed: dict[str, list[bool]] = {}
            Xt, yt = collect(opts, TEST_BASE, n_test, kind, mode, railed)
            for key, m in opts.items():
                chk = GraspCheck().fit(kind, Xc[key], yc)
                pred, conf = chk.classify(kind, Xt[key])
                res = score(yt, pred, conf)
                if m.can_rail:
                    res["rail_fraction"] = round(float(np.mean(railed[key])), 4)
                out.setdefault(key, {}).setdefault(mode, {})[kind] = res
    return out


def power_state() -> str | None:
    """`pmset -g batt` in one line, or None where pmset is missing (same format as training/cloth/sweep.py)."""
    try:
        txt = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    src = re.search(r"drawing from '([^']+)'", txt)
    bat = re.search(r"\t(\d+%);\s*([^;]+);", txt)
    parts = [src.group(1) if src else None, *(bat.groups() if bat else ())]
    return "; ".join(x.strip() for x in parts if x) or None


def summary(result: dict) -> dict:
    """Balanced accuracy per option, mode and kind, and the option totals at fetched prices."""
    tot = cost.totals()
    s = {}
    for key, by_mode in result.items():
        s[key] = {f"{mode}.{kind}.balanced_accuracy": by_mode[mode][kind]["balanced_accuracy"]
                  for mode in by_mode for kind in by_mode[mode]}
        s[key].update({f"{mode}.{kind}.rail_fraction": by_mode[mode][kind]["rail_fraction"]
                       for mode in by_mode for kind in by_mode[mode] if "rail_fraction" in by_mode[mode][kind]})
        parts = key.split("+")
        usd = [tot.get(p) for p in parts]
        s[key]["two_grippers_usd"] = None if any(u is None for u in usd) else float(sum(usd))
    return s


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cal", type=int, default=N_CAL_PER_CLASS, help="calibration grasps per class and kind")
    ap.add_argument("--test", type=int, default=N_TEST_PER_CLASS, help="test grasps per class and kind")
    ap.add_argument("--no-record", action="store_true")
    ap.add_argument("--supersedes", metavar="RUN_ID", help="run_id of the earlier run this one corrects")
    args = ap.parse_args(argv)
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + "-C-sensor-signal-models"
    rec = run_record_fields(REPO_ROOT)
    lock = load_lock(REPO_ROOT / "robot_sim.lock.json")
    out = None if args.no_record else REPO_ROOT / "runs" / run_id
    if out:
        out.mkdir(parents=True, exist_ok=False)
    cfg = {
        "priors_sha256": hashlib.sha256(priors.PRIORS_PATH.read_bytes()).hexdigest(),
        "material_priors_sha256": hashlib.sha256(priors.MATERIAL_PATH.read_bytes()).hexdigest(),
        "cost_table_sha256": hashlib.sha256(cost.COST_TABLE.read_bytes()).hexdigest(),
        "options": {k: m.label for k, m in models.options().items()},
        "modes": list(MODES),
        "kinds": list(GRASP_KINDS),
        "knn_k": GraspCheck().k,
        "calibration": {"base_seed": CAL_BASE, "per_class_per_kind": args.cal},
        "test": {"base_seed": TEST_BASE, "per_class_per_kind": args.test},
        "kind_seed_offset": KIND_OFFSET,
        "confident_threshold": CONFIDENT,
        "numpy": np.__version__,
        "mlx90393": {"resolution_uT_per_lsb": priors.nominal("mlx90393_resolution_uT"),
                     "output_range_lsb": priors.nominal("mlx90393_output_range_lsb")},
        "knn_tie_break": "stable sort: distance, then calibration row",
    }
    power_start = power_state()
    t0 = time.perf_counter()
    result = study(args.cal, args.test)
    wall = time.perf_counter() - t0
    power_end = power_state()
    summ = summary(result)
    print(json.dumps(summ, indent=1))
    if not out:
        return 0
    (out / "result.json").write_text(json.dumps({"config": cfg, "summary": summ, "result": result}, indent=1) + "\n")
    seed_ranges = [[CAL_BASE + off, CAL_BASE + off + 3 * args.cal] for off in KIND_OFFSET.values()] + \
                  [[TEST_BASE + off, TEST_BASE + off + 3 * args.test] for off in KIND_OFFSET.values()]
    line = {
        "run_id": run_id,
        "date": now.isoformat(timespec="seconds"),
        "kind": "study",
        "phase": "C",
        "gate": None,
        "bimanual_fold_commit": rec["bimanual_fold_commit"],
        "robot_sim_commit": lock["commit"],
        "robot_sim_matches_lock": rec["robot_sim_matches_lock"],
        "robot_sim_used": False,
        "dirty": rec["dirty"],
        "config_hash": hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "config": cfg,
        "seeds": {"ranges": seed_ranges},
        "wall_time_s": round(wall, 1),
        "metrics": summ,
        "logs": [f"runs/{run_id}/result.json", f"../bimanual-fold-raw/runs/{run_id}/"],
        "media": [],
        "power": {"start": power_start, "end": power_end},
        "notes": ("Phase C sensor signal models (decision 033): per-grasp confusion of each grasp-check option on "
                  "synthetic training-range grasps, full priors and nominal. Not the paired comparison. Uses no "
                  f"robot-sim code (the checkout's HEAD at run time was {rec['robot_sim_commit'][:7]})."),
    }
    if args.supersedes:
        line["supersedes"] = args.supersedes
        line["notes"] += f" Corrects {args.supersedes}; decision 033 says what changed."
    with (REPO_ROOT / "experiments" / "registry.jsonl").open("a") as f:
        f.write(json.dumps(line, separators=(",", ":")) + "\n")
    raw = RAW_ROOT / "runs" / run_id
    shutil.copytree(out, raw)
    print(f"wrote runs/{run_id}/, raw copy {raw}, registry line {run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
