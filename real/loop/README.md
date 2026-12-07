# real/loop: spec 9 E4's real loop and the Phase E readiness gate

Decision [046](../../docs/decisions/046-real-loop.md); protocol and results in
[docs/studies/e4-readiness.md](../../docs/studies/e4-readiness.md).

```
camera service (replay)  --observe-->  policy  --step-->  plan_step(executor, step, joint readback)
        ^                                                        |
        |                                              twin (rig-cloth arms, real time)
        |                                                        |  pose every 10 ms
   re-observe  <--  settle  <--  realArmsLoop.waitForReadback  <--  robot-sim fleet (Node runner): mirror -> 2 bridges
```

Within a primitive the twin's program is split at the executor's two arrive waits; at each the loop runs
`realArmsLoop.waitForReadback`, and the jaw closes (or opens) only after the real arms read back within tolerance
(decision 046, option 11). The primitive's own barrier follows its release and park. The executor plans only from a
fresh readback of both arms with no store error and every joint finite (option 12), and no segment with a
non-finite waypoint or duration reaches the twin. Any fault, failed barrier, lost camera, aborted primitive, stale
or incomplete readback, refused plan or error stops both arms with no further primitive (`loop.py`'s docstring).

| File | What |
| --- | --- |
| `loop.py` | The loop: phases, stops (fault, barrier failure, lost camera, infeasible step (decision 045's `plan_step` and hook: a scoop is `unsupported`), error: an exception, a primitive aborted without a fault, a joint readback that is not fresh or has a missing or non-finite joint, or a plan with a non-finite or malformed segment), done and the 12-step limit |
| `policy.py` | The policy interface (`act`, optional `step_infeasible`) and the plumbing stand-in (reads only the grid) |
| `twin.py` | The sim twin: `models/rig-cloth/rig.xml`'s arms following the executor's segments in real time; it refuses a program with a non-finite or malformed item before it starts |
| `fleet.py`, `node/fleet.loop.ts`, `node/vitest.loop.config.mjs` | robot-sim's fleet in Node, from a clean checkout at the lock, over loopback |
| `bridges.py` | Mock bridges (robot-sim's mock driver), fault injection and the drill's stop timing |
| `camera.py` | The camera service in replay, and `CameraLost` |
| `start_pose.py` | The trial start: the Tier-1 draw and its outline on the camera image |
| `trial_log.py` | The trial log and its byte bound |
| `safety.py` | Mock arms only, the bridge's safety defaults, loopback ports >= 5300 |
| `stream.py` | The replayed stream: a rendered full-arm episode as a camera-service recording |
| `gate.py` | The readiness gate's cases, runs and criteria; `reevaluate` re-applies the current criteria to a recorded run's logs |
| `clip.py` | A clip of one trial, from its logs |

Run (design phase, mock arms only; needs a robot-sim checkout at the lock's commit with `pnpm install` done, and
robot-sim's bridge Python):

```
ROBOT_SIM_DIR=<robot-sim checkout> ROBOT_SIM_PYTHON=<robot-sim>/training/.venv/bin/python \
  python -m real.loop.gate run --stream <stream run>/recording-<seed> --part e2e --slug e4-gate-e2e
```

Hardware phase (not built here): the same loop with the live camera (`--source uvc`), the arms' real ports and E3's
profiles, in a session Connor starts; `safety.check_arm_ports` refuses anything but `mock` today, on purpose.
