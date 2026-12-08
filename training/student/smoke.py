"""A software test of the student pipeline end to end on the real path (render, decision 034's pipeline, the floating
executor, the expert labelling, policy 1's keypoint labels, the dataset with decision 043's rule, training on MPS, ONNX
export, the student acting through onnxruntime in worker processes): for each policy (policy 2's pick-and-place net,
policy 1's keypoint net with its planner), behaviour cloning on a handful of expert episodes, then one DAgger round.

It is a TEST, never a result (spec 8: no student is trained before the expert's >= 90% full-arm gate): at most 20
episodes in all, a tiny network, a few hundred training steps; no registry line; its episodes are not counted in
decision 043's ledger (the rule is applied and reported, against an empty in-memory ledger). Seeds: training range,
outside Gate B's paired seeds, apart from expert v1's development and confirmation seeds (1000-1049, 7000-7199) so that
no reader mistakes these episodes for theirs: 7600-7607 for policy 2, 7608-7615 for policy 1.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from training.student import dagger as DG
from training.student import stretch_rule as SR
from training.student import train as T

DEFAULT_ROUNDS = {"policy2": "7600,7601,7602,7603;7604,7605,7606,7607",
                  "policy1": "7608,7609,7610,7611;7612,7613,7614,7615"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--policy", default="both", choices=["policy2", "policy1", "both"])
    ap.add_argument("--rounds", default=None, help="seeds per round: round;round, comma-separated (one policy only)")
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.environ.setdefault("MUJOCO_GL", "cgl")
    policies = ["policy2", "policy1"] if a.policy == "both" else [a.policy]
    if a.rounds is not None and len(policies) > 1:
        raise SystemExit("--rounds names one policy's rounds: give --policy too")
    plan = {k: [[int(s) for s in r.split(",") if s] for r in (a.rounds or DEFAULT_ROUNDS[k]).split(";")]
            for k in policies}
    if sum(len(r) for rounds in plan.values() for r in rounds) > 20:
        raise SystemExit("a smoke run has at most 20 episodes")
    out = {}
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for k, rounds in plan.items():
        cfg = DG.DaggerConfig(width=a.width, max_rounds=len(rounds), policy=k,
                              train=T.TrainConfig(steps=a.steps, batch_size=16, lr=1e-3, seed=0, device="auto"))
        t0 = time.perf_counter()
        res = DG.run(rounds, DG.pool_collect(a.processes, k), cfg, Path(a.out) / k, SR.Ledger(SR.Counts(), {}, []),
                     f"smoke-{stamp}-{k}", registry=None, mode="smoke")  # a test: no registry line (docstring)
        out[k] = {"wall_s": time.perf_counter() - t0, **res.to_dict()}
    (Path(a.out) / "smoke.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    print(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
