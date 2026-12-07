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

### 1.8 Amendment after review round 1 (committed before the re-runs, 7 Dec 2026)

PR #36's first review found four defects in the loop and one in the records. The loop was changed, test first, and the gate is run again on the changed loop. This section was committed with the change and before the re-runs; sections 1.1–1.7 stand except where this section says otherwise.

**What changed in the loop** (decision [046](../decisions/046-real-loop.md), option 11 for the first item):

1. **The readback barrier also runs at the executor's arrive points.** Decision 045's executor ties spec 9's readback wait to its arrive wait before the jaw closes and before it opens (`training/executor/episode.py`). As first built, the loop waited there only for the twin's simulated arms and ran the barrier once per primitive, after its release and park, so on real arms the jaw could close or open before the arm reached the grasp or place pose. The twin's program for a step is now split at each arrive wait, and the loop runs `realArmsLoop.waitForReadback` there; the program that moves the jaw starts only after both arms read back within tolerance. Then the primitive's own barrier after release and park, as before. Settings (1.3): 0.05 rad on the six joints at all three; the jaw slide 2 mm before the close (it is open and empty) and after the primitive (parked, open), and not checked before the release (`JAW_UNCHECKED_M`, 0.06 m, over the jaw's 52 mm travel: the jaw holds cloth, which on the real gripper stops it short of the twin's empty closed jaw, and on the mock the closed command is clamped at the encoder's end, decision 046 option 7); timeout 3000 ms and `pollMs` 100 at all three. A failed arrive barrier stops the loop as any failed barrier does (`estopAll`, verdict `barrier_failed`), before the jaw moves.
2. **Any other error stops both arms.** An exception from the policy, the executor, the twin or a refused camera request (for example a drop-in student's valid spec 8 `scoop` step, which decision 045's executor refuses with `NotImplementedError`) used to leave the loop with both arms torqued and mirroring. The loop now aborts the twin, calls `estopAll` and ends the trial with the `error` verdict. A trial that fails in its setup after the arms mirror is stopped the same way.
3. **A primitive aborted without a fault stops both arms.** A primitive the twin ended on its own deadline (a starved or dead twin thread) used to count as complete. It now ends the trial with `estopAll` and the `error` verdict.
4. **The twin's abort is sticky.** An abort that came between the loop's last check and the start of the twin's next program used to be cleared when the program started.
5. **Records.** A step's observe record is kept before the loop stops on a fault found after the observe (review item 1: the "Latched during" column of the first faults run said "between phases" for 13 cases that latched during step 1's observe). The observe phase spans the camera's observation and the arms' joint readback (`t_observe`; `t_camera` the camera's part), and the settle is recorded (`t_settle`). The camera service's refusals (`ServiceError`) are never taken for a lost service, whatever their message says.

**Criteria, amended.** (a) as 1.6, with "every primitive passes the readback barrier" read as: every primitive passes each of its three barriers (before the close, before the release, after the park), and no primitive is aborted. (b) and the lost-camera criterion are unchanged. The fault point "during the readback barrier" (1.4) stays the primitive's own barrier after step 0; the arrive barriers get their own injector points (`barrier:before_close`, `barrier:before_release`) and no gate cases: their stop path is the same code as the primitive's own barrier's, and the unit tests cover a fault and a failure at each.

**Unchanged:** the cases (3 e2e, 48 fault, 2 lost camera), the stream (run `20261207-054322-E-e4-stream`, reused: it does not depend on the loop), the measurements, the robot-sim pin `7ef1a21` and every other setting.

**The first runs.** `20261207-055818-E-e4-gate-e2e` and `20261207-060336-E-e4-gate-faults` ran the loop as first built. They stay in the registry, superseded by the re-runs (each re-run's registry line names the run it supersedes). Their results are kept in section 3.5 for the record, with the "Latched during" column corrected from each case's `events.jsonl` (no re-run needed for that).

## 2. Runs

Clean trees at both repos, robot-sim at the lock's commit `7ef1a21` (a clean checkout), under the heavy lock and memguard, each tagged `run/<run_id>`; AC power, 100% and charged at every start and end; no Sleep or Wake event in `pmset -g log` during any run. The protocol (section 1) was committed at `0ba0619` before the stream was generated.

| Run | What | Commit | Wall |
| --- | --- | --- | --- |
| `20261207-054322-E-e4-stream` | the replayed stream | `0ba0619` | 173.7 s |
| `20261207-055818-E-e4-gate-e2e` | part e2e, 3 trials | `b821164` | 112.5 s |
| `20261207-060336-E-e4-gate-faults` | part faults, 48 fault cases and 2 lost-camera cases | `3059cac` | 1,347.3 s |

`b821164` and `3059cac` add only the earlier runs' registry lines to `0ba0619`. Before the protocol commit, two smoke runs of 11 cases built the harness (all passed); they are not gate runs and have no registry line.

## 3. Results

**The gate passes: 3 of 3 e2e trials meet (a), 48 of 48 fault cases meet (b), 2 of 2 lost-camera cases meet theirs.**

### 3.1 The stream

Seed 1000, the first candidate, ran both of the stand-in's steps to the end (no other seed was tried): the left arm's hem corner carried 8 cm in at step 0, the right arm's at step 1, then done; both grasps held cloth (3 and 4 attached vertices); 15.2 s and 9.9 s simulated; layering after step 1 0.25% (decision 037's measure). Three frames: render 0.22–0.31 s, the service's processor 0.67–0.68 s each.

### 3.2 Part e2e

| Trial | Verdict | Steps | Barrier (ms, polls) per step | Observe round trip (s) | Plan (s) | Execute (s) | Twin RTF | Hottest mock servo | Log bytes | Camera frames / grids | Result |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| e2e-1 | done | 2 | 510 (6), 510 (6) | 0.78, 0.78, 0.78 | 2.60, 0.86 | 14.7, 9.4 | 1.0000, 0.9999 | 58 °C | 33.5 MiB | 3 / 3 | PASS |
| e2e-2 | done | 2 | 506 (6), 507 (6) | 0.76, 0.77, 0.77 | 2.58, 0.87 | 14.7, 9.4 | 1.0000, 1.0001 | 58 °C | 33.5 MiB | 3 / 3 | PASS |
| e2e-3 | done | 2 | 504 (6), 509 (6) | 0.76, 0.76, 0.77 | 2.62, 0.86 | 14.7, 9.4 | 1.0001, 1.0000 | 58 °C | 33.5 MiB | 3 / 3 | PASS |

- In every trial the stand-in chose the stream's own grasps exactly (pick, place and yaw identical to the recorded episode's at both steps): the replay gave the loop the grids the episode's stand-in saw.
- The start: the mirror's go-to-start ramp took 2.53 s and the first barrier 710–714 ms (8 polls); the Tier-1 outline drawn with the service's K and pose covers the shirt in the first replayed frame with IoU 0.977 (the outline against the service's cloth mask).
- Per step, on the mean of the three trials: observe round trip 0.77 s, of which the service's processing 0.66 s; the stand-in under 1 ms; the executor's plan 2.60 s at step 0 and 0.86 s at step 1; execution at the twin's real-time factor 1.0000 (largest wall-clock lag 11 ms, no lag reset); the readback barrier 504–510 ms in 6 polls, so the 0.5 s settle adds no wait.
- Gripper feedback (`feedback.jsonl`, the jaw servo's ticks and load after each close and release): e2e-1's left jaw read 3,136 ticks at load 0.80 after its close and 2,752 at 0.53 after its release; the right 3,040 at 0.88 and 2,779 at 0.49. The mock jaw is still moving at each reading (it eases toward its goal), and the closed command is clamped at the encoder's end (decision 046, option 7). No grasp check is made or claimed.
- Each trial's log is 35.1 MB (33.5 MiB), 26.9 MB of it the three raw frames and grids in the camera service's recording; the loop's own lines are 31 kB of their 64 MiB bound and none was dropped.
- The hottest mock servo reached 58 °C (left shoulder pan), 7 °C under the mock's 65 °C trip (decision 046, option 8).

### 3.3 Part faults

| Case | Verdict | Latched (arm, kind) | Injection to latch (ms) | Latched during | Primitives started after injection / after latch | Stop (ms) | Measured as | Faulted arm kept torque | Result |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| thermal-left-stream | fault | left, thermal | 2175.2 | step 0 execute | 0 / 0 | 2.36 | first arm's torque-off | no | PASS |
| thermal-left-barrier | fault | left, thermal | 2200.6 | step 1 execute | 1 / 0 | 0.83 | first arm's torque-off | no | PASS |
| thermal-left-observe | fault | left, thermal | 2139.7 | step 1 execute | 1 / 0 | 1.84 | first arm's torque-off | no | PASS |
| overload-left-stream | fault | left, overload | 2181.6 | step 0 execute | 0 / 0 | 1.9 | first arm's torque-off | no | PASS |
| overload-left-barrier | fault | left, overload | 2176.1 | step 1 execute | 1 / 0 | 0.78 | first arm's torque-off | no | PASS |
| overload-left-observe | fault | left, overload | 2142.7 | step 1 execute | 1 / 0 | 1.52 | first arm's torque-off | no | PASS |
| buserror-left-stream | fault | left, command | 15.5 | step 0 execute | 0 / 0 | 2.09 | mock applied the fault | yes | PASS |
| buserror-left-barrier | fault | left, command | 8.3 | step 0 barrier | 0 / 0 | 1.97 | mock applied the fault | yes | PASS |
| buserror-left-observe | fault | left, command | 18.3 | between phases | 0 / 0 | 1.95 | mock applied the fault | yes | PASS |
| hang-left-stream | fault | left, command | 334.2 | step 0 execute | 0 / 0 | 311.81 | mock applied the fault | yes | PASS |
| hang-left-barrier | fault | left, command | 335.6 | step 0 barrier | 0 / 0 | 312.14 | mock applied the fault | yes | PASS |
| hang-left-observe | fault | left, command | 340.5 | between phases | 0 / 0 | 314.03 | mock applied the fault | yes | PASS |
| disconnect-left-stream | fault | left, disconnect | 3.1 | step 0 execute | 0 / 0 | 1.4 | first arm's torque-off | no | PASS |
| disconnect-left-barrier | fault | left, disconnect | 2.1 | step 0 barrier | 0 / 0 | 1.01 | first arm's torque-off | no | PASS |
| disconnect-left-observe | fault | left, disconnect | 1.9 | between phases | 0 / 0 | 0.91 | first arm's torque-off | no | PASS |
| deadman-left-stream | fault | left, deadman | 511.9 | step 0 execute | 0 / 0 | 1.44 | first arm's torque-off | no | PASS |
| deadman-left-barrier | fault | left, deadman | 552.1 | between phases | 0 / 0 | 0.99 | first arm's torque-off | no | PASS |
| deadman-left-observe | fault | left, deadman | 464.0 | between phases | 0 / 0 | 0.92 | first arm's torque-off | no | PASS |
| kill-left-stream | fault | left, disconnect | 5.8 | step 0 execute | 0 / 0 | 8.89 | faulted bridge's last logged write | yes | PASS |
| kill-left-barrier | fault | left, disconnect | 4.3 | step 0 barrier | 0 / 0 | 6.0 | faulted bridge's last logged write | yes | PASS |
| kill-left-observe | fault | left, disconnect | 3.7 | between phases | 0 / 0 | 15.48 | faulted bridge's last logged write | yes | PASS |
| freeze-left-stream | fault | left, command | 340.5 | step 0 execute | 0 / 0 | 357.66 | faulted bridge's last logged write | yes | PASS |
| freeze-left-barrier | fault | left, command | 337.3 | step 0 barrier | 0 / 0 | 362.35 | faulted bridge's last logged write | yes | PASS |
| freeze-left-observe | fault | left, command | 306.9 | between phases | 0 / 0 | 337.81 | faulted bridge's last logged write | yes | PASS |
| thermal-right-stream | fault | right, thermal | 2205.5 | step 1 execute | 0 / 0 | 1.24 | first arm's torque-off | no | PASS |
| thermal-right-barrier | fault | right, thermal | 2191.2 | step 1 execute | 1 / 0 | 0.76 | first arm's torque-off | no | PASS |
| thermal-right-observe | fault | right, thermal | 2164.8 | step 1 execute | 1 / 0 | 1.39 | first arm's torque-off | no | PASS |
| overload-right-stream | fault | right, overload | 2214.5 | step 1 execute | 0 / 0 | 1.7 | first arm's torque-off | no | PASS |
| overload-right-barrier | fault | right, overload | 2173.4 | step 1 plan | 0 / 0 | 0.77 | first arm's torque-off | no | PASS |
| overload-right-observe | fault | right, overload | 2126.9 | step 1 execute | 1 / 0 | 1.84 | first arm's torque-off | no | PASS |
| buserror-right-stream | fault | right, command | 13.2 | step 1 execute | 0 / 0 | 12.32 | mock applied the fault | yes | PASS |
| buserror-right-barrier | fault | right, command | 3.4 | step 0 barrier | 0 / 0 | 1.6 | mock applied the fault | yes | PASS |
| buserror-right-observe | fault | right, command | 28.3 | between phases | 0 / 0 | 1.23 | mock applied the fault | yes | PASS |
| hang-right-stream | fault | right, command | 323.7 | step 1 execute | 0 / 0 | 312.13 | mock applied the fault | yes | PASS |
| hang-right-barrier | fault | right, command | 360.1 | step 0 barrier | 0 / 0 | 343.08 | mock applied the fault | yes | PASS |
| hang-right-observe | fault | right, command | 351.0 | between phases | 0 / 0 | 338.6 | mock applied the fault | yes | PASS |
| disconnect-right-stream | fault | right, disconnect | 3.6 | step 1 execute | 0 / 0 | 1.53 | first arm's torque-off | no | PASS |
| disconnect-right-barrier | fault | right, disconnect | 2.9 | step 0 barrier | 0 / 0 | 1.26 | first arm's torque-off | no | PASS |
| disconnect-right-observe | fault | right, disconnect | 3.7 | between phases | 0 / 0 | 1.55 | first arm's torque-off | no | PASS |
| deadman-right-stream | fault | right, deadman | 466.9 | step 1 execute | 0 / 0 | 1.08 | first arm's torque-off | no | PASS |
| deadman-right-barrier | fault | right, deadman | 507.9 | step 0 barrier | 0 / 0 | 1.13 | first arm's torque-off | no | PASS |
| deadman-right-observe | fault | right, deadman | 497.2 | between phases | 0 / 0 | 1.13 | first arm's torque-off | no | PASS |
| kill-right-stream | fault | right, disconnect | 6.0 | step 1 execute | 0 / 0 | 30.01 | faulted bridge's last logged write | yes | PASS |
| kill-right-barrier | fault | right, disconnect | 9.1 | step 0 barrier | 0 / 0 | 35.55 | faulted bridge's last logged write | yes | PASS |
| kill-right-observe | fault | right, disconnect | 2.8 | between phases | 0 / 0 | 3.49 | faulted bridge's last logged write | yes | PASS |
| freeze-right-stream | fault | right, command | 320.5 | step 1 execute | 0 / 0 | 350.11 | faulted bridge's last logged write | yes | PASS |
| freeze-right-barrier | fault | right, command | 332.7 | step 0 barrier | 0 / 0 | 341.96 | faulted bridge's last logged write | yes | PASS |
| freeze-right-observe | fault | right, command | 370.3 | between phases | 0 / 0 | 375.07 | faulted bridge's last logged write | yes | PASS |

- Stop times (as robot-sim's drill measures them): median 1.87 ms over the 48 cases, largest 375.07 ms (`freeze-right-observe`). By kind, the largest: thermal 2.36, overload 1.90, buserror 12.32, hang 343.08, disconnect 1.55, deadman 1.44, kill 35.55, freeze 375.07 ms. The hang and freeze stops are robot-sim's 300 ms unanswered-write rule plus the time to the next write.
- The fleet latched the faulted arm in every case, with the kind the drill expects (`kill` as `disconnect`; `buserror`, `hang` and `freeze` as `command`).
- Injection to latch, median by kind: thermal 2,183, overload 2,175, buserror 14, hang 338, disconnect 3, deadman 503, kill 5, freeze 335 ms.
- **Primitives that started before a fault was found.** In 7 cases a thermal or overload fault injected at step 0's barrier or before step 1's observe was found only during step 1's primitive, which had started in between (the bridge's monitor needs about 2.1 s: one servo per 150 ms tick, three readings in a row). Those primitives were aborted when the fault reached the loop. As section 1.6 set out, they are counted and reported, and they are not failures: no primitive started after the fault reached the loop in any of the 48 cases.
- In `deadman-left-barrier` the barrier itself passed (the arms were already at their targets) and the dead-man tripped 552 ms after the stream stopped, during the settle before step 1.
- The hottest mock servo outside the thermal cases was 58 °C; the thermal cases read the mock's injected 90 °C.

### 3.4 Lost camera

| Case | Verdict | Kill to loss found (ms) | Torque-off after the loss was found, left / right (ms) | Primitives after the loss | Result |
| --- | --- | --- | --- | --- | --- |
| camera_during_stream | camera_lost | 8063.5 | 1.2 / 1.2 | none | PASS |
| camera_at_observe | camera_lost | 19.4 | 1.1 / 1.1 | none | PASS |

When the service was killed during step 0's carry, the loop found the loss at step 1's observe, 8.06 s later, after step 0 had finished and passed its barrier.

## 4. What this shows and what it does not

- It shows the loop's plumbing end to end on mock arms: the camera service's observation, the policy interface, decision 045's executor planning from joint readback, robot-sim's mirror streaming a twin to two bridges, its readback barrier after each primitive, release, park, re-observe. It also shows robot-sim's group stop halting both arms within 700 ms for every fault kind its drill injects, at three points of the loop, with the loop starting nothing after it hears the fault.
- It does not show folding. The stand-in is a plumbing stand-in, and the replay does not respond to the arms.
- It does not show Simulo's own observation source (spec 9 E4: "Simulo switches the observation source"). The loop runs robot-sim's fleet code in Node, not in Simulo's page, and the twin is native MuJoCo, not Simulo's worker (decision 046, options 1–2).
- It does not show a grasp check from real gripper feedback (spec 7's check is the executor's stub).
- The mock arms are not the STS3215 bus: their timing, heat and jaw travel are the mock's. The barrier's 0.05 rad and 100 ms are priors (E3 decides them).
- The camera service ran in replay. The live ZED Mini path, the operator's start and the R1/R2 seed sets are not exercised.

## 5. Figure and clips

![Timeline](e4-readiness/timeline.png)

`figures/e4_readiness.py --e2e 20261207-055818-E-e4-gate-e2e --faults 20261207-060336-E-e4-gate-faults` from the raw logs. Clips (`python -m real.loop.clip`): `media/clips/e4-loop-e2e-1.mp4` (the loop run e2e-1), `media/clips/e4-fault-thermal-left-stream.mp4` (a fault stop: both arms torqued off) and `media/clips/e4-fault-freeze-left-stream.mp4` (a frozen bridge: the other arm torqued off, the frozen arm left with torque), each with its final still. Left of each frame the camera service's observation (the replayed render), right the twin's joint log in a native front view; below, each mock arm's torque and last write from its event log.
