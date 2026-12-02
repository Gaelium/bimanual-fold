# Decision records

One file per real choice: `NNN-short-title.md`, numbered in order, never renumbered. Copy [`000-template.md`](000-template.md). A decision made in Connor's place says so in its header.

| # | Decision | Phase | Status |
| --- | --- | --- | --- |
| [001](001-scaffolding-conventions.md) | Scaffolding conventions: run IDs, seed split, statistics, media, commit identity | Setup | Accepted |
| [002](002-right-arm-model.md) | Right arm model: a renamed copy of the left (identical build), placed by base pose, not a mirror | A | Accepted |
| [003](003-arm-mass-and-actuator-priors.md) | Arm mass and actuator priors: 30 g camera prior for the phantom 1.271 kg, servos at datasheet masses, force ranges = stall × 0.6, gains unchanged | A | Accepted |
| [004](004-python-env-and-robot-sim-pin.md) | Python environment (exact pins in `pyproject.toml`) and the robot-sim pin (`robot_sim.lock.json`, `tools/robot_sim.py`) | A | Accepted |
