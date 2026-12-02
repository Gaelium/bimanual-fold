# Decision records

One file per real choice: `NNN-short-title.md`, numbered in order, never renumbered. Copy [`000-template.md`](000-template.md). A decision made in Connor's place says so in its header.

| # | Decision | Phase | Status |
| --- | --- | --- | --- |
| [001](001-scaffolding-conventions.md) | Scaffolding conventions: run IDs, seed split, statistics, media, commit identity | Setup | Accepted |
| [002](002-right-arm-model.md) | Right arm model: a renamed copy of the left (identical build), placed by base pose, not a mirror | A | Accepted |
| [003](003-arm-mass-and-actuator-priors.md) | Arm mass and actuator priors: 30 g camera prior for the phantom 1.271 kg, servos at datasheet masses, force ranges = stall × 0.6, gains unchanged | A | Accepted |
| [004](004-python-env-and-robot-sim-pin.md) | Python environment (exact pins in `pyproject.toml`) and the robot-sim pin (`robot_sim.lock.json`, `tools/robot_sim.py`) | A | Accepted |
| [005](005-target-shirt-and-tier1-zone.md) | Target shirt geometry (body-centre frame, sides to the centre line, target W/2 × L/2), size candidates from fetched blank-tee sheets (final size left to the reach study), Tier-1 start distribution and zone frame | A | Accepted |
| [006](006-ik-and-collision-algorithm.md) | Per-arm DLS IK (frozen constants, Halton restarts, planning limits), top-down and scoop grasp frames from the URDF gripper axes, exact arm–arm / arm–table distance checks with 10 mm / 5 mm margins, a scoop fingertip at most 3 mm into the table, sweep-bounded trajectory sampling | A | Accepted |
| [007](007-arm-placement.md) | Arm placement and target shirt size from a reach study (reach maps, leximin base-pose search, exact IK verification on 375 Tier-1 samples), 1:1 paper template. Gate A reachability FAILS with top-down grasps for every size; the placement is provisional and the study stops to ask Connor. Post-hoc checks: the base keep-out swept over the Tier-1 zone, not reach alone, rules out the hem fold with both arms | A | Proposed (provisional) |
