# real

Camera service (ZED Mini over UVC, rectification, stereo depth), calibration procedures and tools, and the trial runner. Built and tested against mock hardware and replayed frames during the design phase.

- `depth/`, `stereo_render/`: E1's depth pipeline and the stereo renders of the rig ([decision 034](../docs/decisions/034-depth-pipeline.md)).
- `camera/`: E1's local camera service: live UVC capture or a replayed recording, the frozen pipeline, frames, height maps and the observation grid over a loopback WebSocket with the bridge's pairing and Origin rules, and the trial recorder ([README](camera/README.md), [wire protocol](camera/PROTOCOL.md); decision 034's addendum).
- `calibration/`: E3's calibration ([decision 035](../docs/decisions/035-calibration-methods.md)).
