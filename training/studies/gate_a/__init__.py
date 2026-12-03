"""Gate A's registered runs at the robot-sim pin (spec 5, Gate A; Gate A records item).

    python -m training.studies.gate_a native-replay   # bullet 2: native replay vs WASM, rig arms (#51's recorder and runner)
    python -m training.studies.gate_a round-trip      # bullet 2: save -> reload -> export -> re-import (robot-sim's tests)
    python -m training.studies.gate_a e2e --spec bimanual-plan          # bullet 3, with Playwright video
    python -m training.studies.gate_a e2e --spec bimanual-rig-example   # the rig example (decision 025), screenshots
    python -m training.studies.gate_a existing-tests  # bullet 1: every existing test and frozen number (MEMGUARD_TOTAL_GB=28)
    python -m training.studies.gate_a cloth-gpu       # bullet 1: the cloth-gpu e2e project against the baseline's 7 failures

Each command runs robot-sim's own code in the checkout tools.robot_sim finds (set ROBOT_SIM_DIR to a clean
checkout at the pinned commit), appends one line to experiments/registry.jsonl and writes its raw output to
../bimanual-fold-raw/runs/<run_id>/. Run each under .agent/bin/heavylock (one heavy job at a time).
"""
