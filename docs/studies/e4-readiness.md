# Phase E readiness gate: the real loop on two mock arms and a replayed stream

Spec 9, readiness gate (design phase): "the whole real loop runs end to end against two mock arms and a replayed stream of rendered stereo frames, and an injected fault on either arm stops both." Spec 9 E4 describes the loop: "The executor is unchanged: the sim arms follow commands as a twin, the mirror streams to both real arms, and each primitive waits for real joint readback within tolerance."

Code: `real/loop/` (`loop.py` the loop, `twin.py` the sim twin, `policy.py` the policy interface and the plumbing stand-in, `fleet.py` and `node/fleet.loop.ts` robot-sim's fleet in Node, `bridges.py` the mock arms and the drill's fault timing, `camera.py` the camera service in replay, `start_pose.py` the trial start, `trial_log.py` the trial log, `stream.py` the replayed stream, `gate.py` the gate); tests `tests/test_loop_*.py`. Decision [046](../decisions/046-real-loop.md) records the choices. Nothing in robot-sim is changed; it runs from a clean checkout at the lock's commit.

## 1. Protocol (committed before any gate run)

This section was committed before the stream was generated and before any gate run. Smoke runs used to build the harness are not gate runs and are kept off the registry.

### 1.1 What runs

One trial is one run of the real loop with fresh processes:

- **Arms:** two robot-sim bridges with the mock driver, one per arm (`python -m bridge --mock --watchdog-ms 450`, the two-arm setting of `packages/robot-sim-bridge/docs/two-arms.md`; the torque cap, the slew and every other safety default left at the bridge's own). The arms' profiles are the committed cloth profiles (`models/profiles/am-arm200-{left,right}-cloth.profile.json`) with their design zeros taken as the calibration (the mock servos start at 2048, the design zero). The loop refuses to start if any arm's port is not the mock.
- **Fleet:** robot-sim's real-robot stack (`realArmsLoop`, the per-arm stores, their mirror, decision 039's group stop) at the lock's commit `7ef1a21`, loaded by a Node runner from a clean checkout (decision 046), driven over one loopback TCP connection. Decision 039.17 (robot-sim `e35827b`: a stop that lands during a group's go-to-start pose read) is not in that commit and not on this gate's path: every fault here is injected after both arms are mirroring.
- **Camera:** bimanual-fold's camera service (`python -m real.camera serve --source replay --clock step`) replaying the stream (1.2): each observe serves the next frame in recorded order and runs decision 034's frozen pipeline on it; `record_start` writes the trial log's frames and grids.
- **Twin:** `models/rig-cloth/rig.xml`'s two arms (no cloth) in real time, following the executor's planned segments, with the executor's arrive rule before the jaw closes or opens; its pose goes to the fleet's simulation store every 10 ms, which robot-sim's mirror streams to both arms.
- **Executor:** decision 045's `Executor.plan(action, start)`, unchanged, planning from the arms' joint readback. The grasp check stays decision 045's stub (`GraspCheckHook`, accept): spec 7's check is not claimed. The gripper servo's position and load are logged after every close and release.
- **Policy:** the plumbing stand-in (`real/loop/policy.py`): it reads only the observation grid and applies decision 045's exercise recipe to it (the arm's own hem corner from the cloth mask, carried 8 cm toward the cloth's centre, lift 0.8 x half the carry), the left arm at step 0, the right at step 1, then done. It is not a folding policy; the student replaces it through the same interface.
- **Start:** the trial runner draws the seed's Tier-1 start (decision 020's ranges) and draws its outline on the first camera image with the service's own K and pose; then the replay goes back to its first frame. No R1/R2 seed set is drawn.

### 1.2 The replayed stream and its seed

The stream is one full-arm simulated episode on the training cloth (`emp256_m0.5_2k_mu_mem256`, rig-cloth arms, grasp noise off), driven in closed loop by the same stand-in on the same pipeline: at each observation the cloth is rendered as decision 034's ZED Mini pair (the seed's appearance and camera-pose perturbation, HD2K), the pair goes through the camera service's processor with the recording's own calibration and pose, and the stand-in acts on that grid. One frame per observation (3 for the stand-in's 2 steps).

**Seed rule:** the candidates are decision 045's exercise seeds on which the executor planned both arms (run `20261207-031634-D-executor-exercise`), in increasing order: 1000, 1002, 1003, 1004, 1005. The stream is the first candidate on which the stand-in's steps are all planned and run to the end; every seed tried is recorded. Training range only (never 20000–21999, 7000–7199 or a reserved seed).

The replay does not respond to the mock arms: its cloth moved as the simulated episode moved it.

### 1.3 Loop settings (fixed before the runs)

| Setting | Value | Why |
| --- | --- | --- |
| Barrier tolerance | 0.05 rad on each of the six joints, 2 mm on the jaw slide | 0.05 rad is robot-sim's own two-arm barrier tests' tolerance (`realRobotFleet.test.ts`). The arms are parked when the barrier runs, so it checks arrival, not accuracy. Prior; E3's servo fit decides the real value. |
| Barrier timeout | 3000 ms | Prior: the twin's park segment ends with the arms within the mirror's lag of it (the executor's speed caps are half the bridge's 2.0 rad/s slew); 3 s is ample for the mock. |
| Barrier `pollMs` | 100 | Each poll is one state read per arm over its bridge (seven servos on the real bus). 100 ms is the profiles' own state-poll interval (robot-sim `DEFAULT_MOTION.pollIntervalMs`) and leaves the bus to the stream (25 ms writes) and the bridge's safety monitor (150 ms ticks). A fault does not wait for a poll: the barrier checks the fleet's latched fault before and after each poll, and the loop also hears the fault as a pushed event. |
| Settle before re-observing | 0.5 s less the barrier's time | FoldScript's `settle_time`, as the simulated episode holds it after each step. |
| Step limit | 12 | Spec 1. |
| Fault watch | robot-sim's own (decision 039): group re-send every ≤ 300 ms, 300 ms unanswered write = fault, dead-man 450 ms | Not changed. |

### 1.4 Cases

- **Part e2e (criterion a):** 3 full trials.
- **Part faults (criterion b):** each of the eight fault kinds the drill injects (decision 039: `thermal`, `overload`, `buserror`, `hang` through the mock's fault file; `kill` (SIGKILL) and `freeze` (SIGSTOP) of the arm's bridge; `disconnect` (the page's socket cut) and `deadman` (the arm's stream stopped with its torque on)), on each arm, at each of three loop points: 48 cases.
  - **During a primitive's stream:** when the twin starts the carry of the faulted arm's own step (left: step 0, right: step 1).
  - **During the readback barrier:** when robot-sim's barrier starts polling after step 0 (both arms are in it).
  - **During observe and plan with the arms parked:** just before the observe request of step 1.
- **Lost camera:** the camera service is killed (SIGKILL) (1) when the twin starts step 0's carry (the loop finds it at the next observe) and (2) just before step 1's observe request.

### 1.5 Measurements

- **Stop timing, as robot-sim's drill measures it** (`real/loop/bridges.py`), from the mocks' event logs (`time.monotonic()`, shared by every process on the machine): for `thermal`, `overload`, `deadman` and `disconnect`, the spread between the two arms' torque-offs; for `kill` and `freeze`, the other arm's torque-off after the faulted bridge's last logged write; for `buserror` and `hang`, after the moment the mock applied the fault. A killed, frozen, failed or hung arm cannot be torqued off by anything (its bridge or its bus is gone): for those the faulted arm keeps torque and only the other arm's stop is timed. The logs are read as they stand 3 s after the loop ends, before the trial's processes are stopped (a frozen bridge resumed or a hung bus released at teardown may torque its arm off later; that is not the stop being measured).
- **The loop:** when the fleet's fault reached the loop (the pushed event), which phase it fell in, every primitive's start time, the verdict.
- **Per step:** observe round trip, the service's processing time, policy, plan, execute (and the twin's real-time factor: simulated over wall time), barrier time and polls.
- **Mock temperatures:** the hottest servo reading per trial (the mock heats with the ticks it travels while powered and does not cool under torque; decision 046).
- `pmset -g log` Sleep/Wake lines over each run: a run that spans one is invalid and is re-run.

### 1.6 Criteria

- **(a)** Each e2e trial runs from its first observation to done or the step limit; every primitive passes the readback barrier; no fault latches; the logs are complete: one camera frame and grid per observation (observations = primitives + 1), a step record per primitive, gripper feedback after every close and release, the twin's joint log, the final photo, both mocks' event logs, the trial record, and no log line dropped at the byte bound.
- **(b)** Each fault case: the fault was injected; both arms stopped as the drill requires within 700 ms (both torqued off, or for `kill`, `freeze`, `buserror` and `hang` the other arm torqued off and the faulted arm left with torque); no primitive starts after the fleet's fault reached the loop (the primitive running then is aborted); the trial ends with the `fault` verdict; the trial's logs are written. Which arm and kind the fleet latched, and how long after the injection, are reported for every case.
  - Thermal and overload faults are found by the bridge's safety monitor, which reads one servo per 150 ms tick and wants three readings in a row (about 2.1 s in decision 039's drill). A primitive that starts between the injection and that detection is counted and reported; the loop cannot know of the fault earlier, and the criterion is about what it does once it knows.
- **Lost camera:** the trial ends with the `camera_lost` verdict; no primitive starts after the loop found the loss; both arms are torqued off (robot-sim's `stopAll`); no arm fault latches. No time bound is set (spec 9 sets none for the camera); the time from the loss being found to each arm's torque-off is reported.
- **The gate passes** if every e2e trial meets (a), every fault case meets (b), and both lost-camera cases meet theirs. Every case is reported; a failed case is reported as FAIL, with its numbers.

### 1.7 Records

Registry lines for the stream run and each gate part (both repos' commits, the robot-sim checkout at the lock's commit, clean trees, power state), run tags, the per-case table here, the trial logs under `../bimanual-fold-raw/runs/<run_id>/`, a timeline figure (observe, plan, execute and readback per step, and the fault stops), and a clip of one loop run and one fault stop.
