# real

Camera service (ZED Mini over UVC, rectification, stereo depth), calibration procedures and tools, and the trial runner. Built and tested against mock hardware and replayed frames during the design phase.

- `depth/`, `stereo_render/`: E1's depth pipeline and the stereo renders of the rig ([decision 034](../docs/decisions/034-depth-pipeline.md)).
- `camera/`: E1's local camera service: live UVC capture or a replayed recording, the frozen pipeline, frames, height maps and the observation grid over a loopback WebSocket with the bridge's pairing and Origin rules, and the trial recorder ([README](camera/README.md), [wire protocol](camera/PROTOCOL.md); decision 034's addendum).
- `calibration/`: E3's calibration ([decision 035](../docs/decisions/035-calibration-methods.md)).
- `loop/`: E4's real loop and the Phase E readiness gate on mock arms: observe through the camera service, the policy (a plumbing stand-in until the student exists), decision 045's executor planning from the joint readback, a native sim twin of both arms streamed to robot-sim's fleet (run from a clean robot-sim checkout at the lock by a Node runner), the readback barrier at the executor's two arrive points (before the jaw closes and before it opens) and after each primitive's release and park, the trial start (Tier-1 outline on the camera image) and the trial log ([README](loop/README.md), [decision 046](../docs/decisions/046-real-loop.md), [study](../docs/studies/e4-readiness.md)).
