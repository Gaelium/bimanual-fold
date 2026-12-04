"""Gripper grasp-check signal models for the Phase C sensor decision (spec 7; decision 033).

Every option reads one grasp from the same backend-independent state: how many
cloth layers lie between the pads along the pad (a `LayerProfile`) and the
jaw opening. Any cloth backend can supply the profile from its vertex
positions and triangles (`training.sensors.layers`); the models never look at
which backend produced it.

- `priors`   cited numbers from `models/sensors/sensor_priors.json`, per-episode draws
- `pinch`    force balance of a force-limited parallel-jaw squeeze on compliant pads
- `models`   readings: the free STS3215 baseline, IR proximity (VCNL4040), time of
             flight (VL6180X, VL53L4CD), a magnetic pad (MLX90393 under a magnet in a
             soft pad) and a magnetic gap gauge (magnet across the jaw gap)
- `check`    the executor's interface: empty / one / several with a confidence, and
             the check-and-retry decision
- `layers`   the layer profile from a mesh (ray crossings between the pads), fixed when the
             attachment grasp chooses its caught set (`snapshot_at_close`, `GraspSnapshot.at_check`)
- `cost`     the cost table in `hardware/sensors/cost-table.csv`
- `study`    the registered per-grasp characterization run (not the paired comparison)

Nothing here reads simulator ground truth at check time: the check sees only
readings (and the tare reading the executor takes itself).
"""
