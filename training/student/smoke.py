"""A software test of the student pipeline end to end on the real path (render, decision 034's pipeline, the floating
executor, the expert labelling, the dataset with decision 043's rule, training on MPS, ONNX export, the student acting
through onnxruntime in worker processes): behaviour cloning on a handful of expert episodes, then one DAgger round.

It is a TEST, never a result (spec 8: no student is trained before the expert's >= 90% full-arm gate): at most 20
episodes, a tiny network, a few hundred training steps; no registry line; its episodes are not counted in decision
043's ledger (the rule is applied and reported, against an empty in-memory ledger). Seeds: training range, outside
Gate B's paired seeds, apart from expert v1's development and confirmation seeds (1000-1049, 7000-7199) so that no
reader mistakes these episodes for theirs.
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

DEFAULT_ROUNDS = "7600,7601,7602,7603;7604,7605,7606,7607"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rounds", default=DEFAULT_ROUNDS, help="seeds per round: round;round, comma-separated")
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.environ.setdefault("MUJOCO_GL", "cgl")
    rounds = [[int(s) for s in r.split(",") if s] for r in a.rounds.split(";")]
    if sum(len(r) for r in rounds) > 20:
        raise SystemExit("a smoke run has at most 20 episodes")
    cfg = DG.DaggerConfig(width=a.width, max_rounds=len(rounds),
                          train=T.TrainConfig(steps=a.steps, batch_size=16, lr=1e-3, seed=0, device="auto"))
    t0 = time.perf_counter()
    res = DG.run(rounds, DG.pool_collect(a.processes), cfg, Path(a.out), SR.Ledger(SR.Counts(), {}, []),
                 "smoke-" + time.strftime("%Y%m%d-%H%M%S"))
    wall = time.perf_counter() - t0
    out = {"wall_s": wall, **res.to_dict()}
    (Path(a.out) / "smoke.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    print(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
