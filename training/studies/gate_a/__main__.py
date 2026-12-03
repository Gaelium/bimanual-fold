"""python -m training.studies.gate_a <native-replay | round-trip | e2e | existing-tests | cloth-gpu> [options] (see the package docstring)."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("MUJOCO_GL", "cgl")


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in ("native-replay", "round-trip", "e2e", "existing-tests", "cloth-gpu"):
        print(__doc__, file=sys.stderr)
        return 2
    cmd, rest = argv[0], argv[1:]
    if cmd == "native-replay":
        from training.studies.gate_a import native_replay

        return native_replay.main(rest)
    from training.studies.gate_a import robot_sim_suites

    return robot_sim_suites.main([cmd, *rest])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
