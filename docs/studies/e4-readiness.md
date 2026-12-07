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
  - *Note added in review round 5 (7 Dec 2026, after the runs):* two corrections to this bullet. (1) The loop reaches `Executor.plan` through decision 045's `episode.plan_step`, as decision 045's episode loop does since PR #37 (`5869b87`): a step the executor does not model (a scoop) is then an infeasible step with the reason `unsupported`, handed to the policy's `step_infeasible` (section 3.9). The loop had called `Executor.plan` directly for a step's first attempt. The stand-in plans pinches only, so no gate step is affected. (2) "The grasp check stays decision 045's stub" was wrong: the loop never calls `GraspCheckHook`, and it has no grasp check point. The gripper readings after each close are taken on their own thread while the carry runs, so nothing could stop the carry on them. Spec 7's check from real gripper feedback needs a check point after the close (the twin's program split there, as it is at the arrive barriers); that is for the hardware phase (decision 046).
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
  - *Note added in review round 4 (7 Dec 2026, after the runs; the criterion is unchanged):* the 2.1 s holds when every servo of the arm reads hot, which is what the gate injects (`{kind: "all"}` in the mock's fault file). A single hot servo is found later. robot-sim's bridge bounds it at about 3 × n_servos × 0.15 s, roughly 3.2 s for 7 servos (the comment above `_SAFETY_STRIKES` in `packages/robot-sim-bridge/bridge/server.py` at `7ef1a21`): one servo is read per tick, and only that servo's own reads count toward its three. For the hardware phase, 3.2 s is the bound to read, not 2.1 s.
  - *Note added in review round 5 (7 Dec 2026, after the runs):* the harness now also checks what this criterion asked only to report, and that the stop it times came from the fault. The fleet must latch the faulted arm, with the kind the drill expects (`bridges.LATCHED_KIND`: `kill` as `disconnect`; `freeze`, `buserror` and `hang` as `command`). The spread must not be negative, which would mean the other arm torqued off before the faulted bridge's last write or before the mock applied the fault. Every torque-off timed must follow the injection. These checks were added after the runs, for the hardware phase's use of the harness. Re-applied to the recorded logs (`python -m real.loop.gate reevaluate`), they leave every case's verdict as recorded (section 3.9).
- **Lost camera:** the trial ends with the `camera_lost` verdict; no primitive starts after the loop found the loss; both arms are torqued off (robot-sim's `stopAll`); no arm fault latches. No time bound is set (spec 9 sets none for the camera); the time from the loss being found to each arm's torque-off is reported.
- **The gate passes** if every e2e trial meets (a), every fault case meets (b), and both lost-camera cases meet theirs. Every case is reported; a failed case is reported as FAIL, with its numbers.

### 1.7 Records

Registry lines for the stream run and each gate part (both repos' commits, the robot-sim checkout at the lock's commit, clean trees, power state), run tags, the per-case table here, the trial logs under `../bimanual-fold-raw/runs/<run_id>/`, a timeline figure (observe, plan, execute and readback per step, and the fault stops), and a clip of one loop run and one fault stop.

### 1.8 Amendment after review round 1 (committed before the re-runs, 7 Dec 2026)

PR #36's first review found four defects in the loop and one in the records. The loop was changed, test first, and the gate is run again on the changed loop. This section was committed with the change and before the re-runs; sections 1.1–1.7 stand except where this section says otherwise.

**What changed in the loop** (decision [046](../decisions/046-real-loop.md), option 11 for the first item):

1. **The readback barrier also runs at the executor's arrive points.** Decision 045's executor ties spec 9's readback wait to its arrive wait before the jaw closes and before it opens (`training/executor/episode.py`). As first built, the loop waited there only for the twin's simulated arms and ran the barrier once per primitive, after its release and park, so on real arms the jaw could close or open before the arm reached the grasp or place pose. The twin's program for a step is now split at each arrive wait, and the loop runs `realArmsLoop.waitForReadback` there; the program that moves the jaw starts only after both arms read back within tolerance. Then the primitive's own barrier after release and park, as before. Settings (1.3): 0.05 rad on the six joints at all three; the jaw slide 2 mm before the close (it is open and empty) and after the primitive (parked, open), and not checked before the release (`JAW_UNCHECKED_M`, 0.06 m, over the jaw's 52 mm travel: the jaw holds cloth, which on the real gripper stops it short of the twin's empty closed jaw, and on the mock the closed command is clamped at the encoder's end, decision 046 option 7); timeout 3000 ms and `pollMs` 100 at all three. A failed arrive barrier stops the loop as any failed barrier does (`estopAll`, verdict `barrier_failed`), before the jaw moves.
2. **Any other error stops both arms.** An exception from the policy, the executor, the twin or a refused camera request (for example a drop-in student's valid spec 8 `scoop` step, which decision 045's executor refuses with `NotImplementedError`) used to leave the loop with both arms torqued and mirroring. The loop now aborts the twin, calls `estopAll` and ends the trial with the `error` verdict. A trial that fails in its setup after the arms mirror is stopped the same way.

   *Note added in review round 5 (7 Dec 2026):* the scoop example in this item is wrong. Since PR #37 (`5869b87`, onto which this branch was rebased in review round 3), decision 045's episode loop plans every step through `episode.plan_step`, which makes a scoop an infeasible step with the reason `unsupported` for the planner's hook. The loop still called `Executor.plan` directly for a step's first attempt, so a first-choice scoop raised `NotImplementedError` and ended as `error`, while the same scoop given as the hook's answer was reported `unsupported`. The loop now plans every step through `plan_step` (section 3.9), so a scoop is not an error. The rule of this item stands for any other exception.
3. **A primitive aborted without a fault stops both arms.** A primitive the twin ended on its own deadline (a starved or dead twin thread) used to count as complete. It now ends the trial with `estopAll` and the `error` verdict.
4. **The twin's abort is sticky.** An abort that came between the loop's last check and the start of the twin's next program used to be cleared when the program started.
5. **Records.** A step's observe record is kept before the loop stops on a fault found after the observe (review item 1: the "Latched during" column of the first faults run said "between phases" for 13 cases that latched during step 1's observe). The observe phase spans the camera's observation and the arms' joint readback (`t_observe`; `t_camera` the camera's part), and the settle is recorded (`t_settle`). The camera service's refusals (`ServiceError`) are never taken for a lost service, whatever their message says.

**Criteria, amended.** (a) as 1.6, with "every primitive passes the readback barrier" read as: every primitive passes each of its three barriers (before the close, before the release, after the park), and no primitive is aborted. (b) and the lost-camera criterion are unchanged. The fault point "during the readback barrier" (1.4) stays the primitive's own barrier after step 0; the arrive barriers get their own injector points (`barrier:before_close`, `barrier:before_release`) and no gate cases: their stop path is the same code as the primitive's own barrier's, and the unit tests cover a fault and a failure at each.

**Unchanged:** the cases (3 e2e, 48 fault, 2 lost camera), the stream (run `20261207-054322-E-e4-stream`, reused: it does not depend on the loop), the measurements, the robot-sim pin `7ef1a21` and every other setting.

**The first runs.** `20261207-055818-E-e4-gate-e2e` and `20261207-060336-E-e4-gate-faults` ran the loop as first built. They stay in the registry, superseded by the re-runs (each re-run's registry line names the run it supersedes). Their results are kept in section 3.5 for the record, with the "Latched during" column corrected from each case's `events.jsonl` (no re-run needed for that).

## 2. Runs

Clean trees at both repos, robot-sim at the lock's commit `7ef1a21` (a clean checkout), under the heavy lock and memguard, each tagged `run/<run_id>`; AC power, 100% and charged at every start and end; no Sleep, Wake or DarkWake event in `pmset -g log` on 7 Dec 2026 before 08:31, so none during any run. The protocol (section 1) was committed at `0ba0619` before the stream was generated; its amendment (1.8) at `82efa19`, before the re-runs.

| Run | What | Commit | Wall |
| --- | --- | --- | --- |
| `20261207-054322-E-e4-stream` | the replayed stream | `0ba0619` | 173.7 s |
| `20261207-080503-E-e4-gate-e2e` | part e2e, 3 trials, on the amended loop (supersedes `20261207-055818-E-e4-gate-e2e`) | `82efa19` | 117.3 s |
| `20261207-080714-E-e4-gate-faults` | part faults, 48 fault cases and 2 lost-camera cases, on the amended loop (supersedes `20261207-060336-E-e4-gate-faults`) | `ea540b2` | 1,378.0 s |
| `20261207-055818-E-e4-gate-e2e` | part e2e on the loop as first built (superseded; section 3.5) | `b821164` | 112.5 s |
| `20261207-060336-E-e4-gate-faults` | part faults on the loop as first built (superseded; section 3.5) | `3059cac` | 1,347.3 s |

`ea540b2` adds only the e2e re-run's registry line to `82efa19`, as `b821164` and `3059cac` add only the earlier runs' lines to `0ba0619`. The branch was rebased onto main after the first runs, so those three commits are reachable through their run tags, not the branch. Smoke runs built the harness before the protocol commit (two, 11 cases) and checked the amended loop before the re-runs (two, 5 cases: `e2e-1`, `hang-left-barrier`, `deadman-left-barrier`, `kill-right-observe`, `camera_during_stream`, all passed); they are not gate runs and have no registry line.

## 3. Results

**The gate passes on the amended loop: 3 of 3 e2e trials meet (a), 48 of 48 fault cases meet (b), 2 of 2 lost-camera cases meet theirs.** Sections 3.2–3.4 are the re-runs; section 3.5 is the first runs.

### 3.1 The stream

Seed 1000, the first candidate, ran both of the stand-in's steps to the end (no other seed was tried): the left arm's hem corner carried 8 cm in at step 0, the right arm's at step 1, then done; both grasps held cloth (3 and 4 attached vertices); 15.2 s and 9.9 s simulated; layering after step 1 0.25% (decision 037's measure). Three frames: render 0.22–0.31 s, the service's processor 0.67–0.68 s each.

### 3.2 Part e2e

| Trial | Verdict | Steps | Barriers per step, before close / before release / after the park (ms, polls) | Observe (s) | Plan (s) | Execute (s) | Twin RTF | Hottest mock servo | Log bytes | Camera frames / grids | Result |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| e2e-1 | done | 2 | 504 (6) / 303 (4) / 510 (6); 405 (5) / 303 (4) / 506 (6) | 0.80, 0.78, 0.78 | 2.64, 0.88 | 15.5, 10.1 | 1.0003, 1.0004 | 60 °C | 33.5 MiB | 3 / 3 | PASS |
| e2e-2 | done | 2 | 511 (6) / 306 (4) / 509 (6); 406 (5) / 303 (4) / 508 (6) | 0.76, 0.77, 0.76 | 2.64, 0.89 | 15.6, 10.1 | 1.0002, 1.0001 | 60 °C | 33.5 MiB | 3 / 3 | PASS |
| e2e-3 | done | 2 | 507 (6) / 307 (4) / 508 (6); 408 (5) / 304 (4) / 508 (6) | 0.78, 0.79, 0.77 | 2.61, 0.89 | 15.6, 10.1 | 1.0002, 1.0003 | 60 °C | 33.5 MiB | 3 / 3 | PASS |

- In every trial the stand-in chose the stream's own grasps exactly (pick, place and yaw identical to the recorded episode's at both steps): the replay gave the loop the grids the episode's stand-in saw. No primitive was aborted.
- **The barriers.** Every primitive passed all three. The arrive barrier before the close took 405–511 ms (5–6 polls), the one before the release 303–307 ms (4 polls), the primitive's own after the park 506–510 ms (6 polls). The acting arm passed each with its largest joint error 0.025–0.048 rad against the 0.05 rad tolerance: the mock arm was still easing toward the twin's held pose, and the barrier passes it as soon as every joint is within tolerance. Execution, arrive barriers included, took 15.55 s at step 0 and 10.13 s at step 1 on the mean, of which the twin's programs took 14.74 s and 9.42 s.
- The start: the mirror's go-to-start ramp took 2.52 s and the first barrier 710–711 ms (8 polls); the Tier-1 outline drawn with the service's K and pose covers the shirt in the first replayed frame with IoU 0.977 (the outline against the service's cloth mask).
- **Latency per step, on the mean of the three trials:** observe 0.78 s (the camera's round trip 0.78 s, of which the service's processing 0.66–0.67 s; the joint readback about 1 ms more); the stand-in under 1 ms; the executor's plan 2.63 s at step 0 and 0.89 s at step 1; the twin at real-time factor 1.0002 and 1.0003 (simulated over wall time of its programs; largest wall-clock lag 10 ms, no lag reset); the barriers as above, so the 0.5 s settle adds no wait.
- Gripper feedback (`feedback.jsonl`, the jaw servo's ticks and load after each close and release): e2e-1's left jaw read 2,867 ticks at load 1.0 after its close and 3,298 at 0.93 after its release; the right 2,897 at 1.0 and 3,286 at 0.94. The mock jaw is still moving at each reading: closing when read after the close; after the release, opening from the clamped closed position it reached during the arrive barrier (decision 046, option 7). No grasp check is made or claimed.
- Each trial's log is 35.1 MB (33.5 MiB), 26.9 MB of it the three raw frames and grids in the camera service's recording; the loop's own lines are 33 kB of their 64 MiB bound and none was dropped.
- **Mock heat.** The hottest mock servo reached 60 °C (the left shoulder pan) and the jaws 55 °C, 5 °C under the mock's 65 °C trip (decision 046, option 8). The first runs read 58 °C and 48–49 °C. The jaws are hotter because the arrive barrier before the release gives each jaw time to reach the clamped closed position, so each now travels the full 2 × 2,047-tick stroke (about 26 °C from the mock's 30 °C).

### 3.3 Part faults

| Case | Verdict | Latched (arm, kind) | Injection to latch (ms) | Latched during | Primitives started after injection / after latch | Stop (ms) | Measured as | Faulted arm kept torque | Result |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| thermal-left-stream | fault | left, thermal | 2150.0 | step 0 execute | 0 / 0 | 0.74 | first arm's torque-off | no | PASS |
| thermal-left-barrier | fault | left, thermal | 2133.4 | step 1 plan | 0 / 0 | 0.87 | first arm's torque-off | no | PASS |
| thermal-left-observe | fault | left, thermal | 2236.6 | step 1 execute | 1 / 0 | 1.71 | first arm's torque-off | no | PASS |
| overload-left-stream | fault | left, overload | 2177.9 | step 0 execute | 0 / 0 | 1.42 | first arm's torque-off | no | PASS |
| overload-left-barrier | fault | left, overload | 2255.7 | step 1 execute | 1 / 0 | 0.86 | first arm's torque-off | no | PASS |
| overload-left-observe | fault | left, overload | 2235.9 | step 1 execute | 1 / 0 | 1.64 | first arm's torque-off | no | PASS |
| buserror-left-stream | fault | left, command | 19.4 | step 0 execute | 0 / 0 | 1.66 | mock applied the fault | yes | PASS |
| buserror-left-barrier | fault | left, command | 22.9 | step 0 barrier | 0 / 0 | 1.72 | mock applied the fault | yes | PASS |
| buserror-left-observe | fault | left, command | 19.2 | step 1 observe | 0 / 0 | 1.77 | mock applied the fault | yes | PASS |
| hang-left-stream | fault | left, command | 341.1 | step 0 execute | 0 / 0 | 321.79 | mock applied the fault | yes | PASS |
| hang-left-barrier | fault | left, command | 338.3 | step 0 barrier | 0 / 0 | 322.58 | mock applied the fault | yes | PASS |
| hang-left-observe | fault | left, command | 359.8 | step 1 observe | 0 / 0 | 341.05 | mock applied the fault | yes | PASS |
| disconnect-left-stream | fault | left, disconnect | 2.9 | step 0 execute | 0 / 0 | 1.05 | first arm's torque-off | no | PASS |
| disconnect-left-barrier | fault | left, disconnect | 2.7 | step 0 barrier | 0 / 0 | 1.22 | first arm's torque-off | no | PASS |
| disconnect-left-observe | fault | left, disconnect | 3.4 | step 1 observe | 0 / 0 | 1.56 | first arm's torque-off | no | PASS |
| deadman-left-stream | fault | left, deadman | 586.1 | step 0 execute | 0 / 0 | 1.73 | first arm's torque-off | no | PASS |
| deadman-left-barrier | fault | left, deadman | 476.1 | step 0 settle | 0 / 0 | 1.46 | first arm's torque-off | no | PASS |
| deadman-left-observe | fault | left, deadman | 502.1 | step 1 observe | 0 / 0 | 1.06 | first arm's torque-off | no | PASS |
| kill-left-stream | fault | left, disconnect | 4.4 | step 0 execute | 0 / 0 | 6.82 | faulted bridge's last logged write | yes | PASS |
| kill-left-barrier | fault | left, disconnect | 5.4 | step 0 barrier | 0 / 0 | 30.08 | faulted bridge's last logged write | yes | PASS |
| kill-left-observe | fault | left, disconnect | 5.5 | step 1 observe | 0 / 0 | 28.55 | faulted bridge's last logged write | yes | PASS |
| freeze-left-stream | fault | left, command | 363.2 | step 0 execute | 0 / 0 | 372.12 | faulted bridge's last logged write | yes | PASS |
| freeze-left-barrier | fault | left, command | 314.0 | step 0 barrier | 0 / 0 | 330.96 | faulted bridge's last logged write | yes | PASS |
| freeze-left-observe | fault | left, command | 355.5 | step 1 observe | 0 / 0 | 357.1 | faulted bridge's last logged write | yes | PASS |
| thermal-right-stream | fault | right, thermal | 2211.4 | step 1 execute | 0 / 0 | 1.35 | first arm's torque-off | no | PASS |
| thermal-right-barrier | fault | right, thermal | 2130.6 | step 1 plan | 0 / 0 | 0.7 | first arm's torque-off | no | PASS |
| thermal-right-observe | fault | right, thermal | 2165.9 | step 1 execute | 1 / 0 | 1.59 | first arm's torque-off | no | PASS |
| overload-right-stream | fault | right, overload | 2150.7 | step 1 execute | 0 / 0 | 1.28 | first arm's torque-off | no | PASS |
| overload-right-barrier | fault | right, overload | 2224.0 | step 1 execute | 1 / 0 | 0.87 | first arm's torque-off | no | PASS |
| overload-right-observe | fault | right, overload | 2232.8 | step 1 execute | 1 / 0 | 1.34 | first arm's torque-off | no | PASS |
| buserror-right-stream | fault | right, command | 12.1 | step 1 execute | 0 / 0 | 1.89 | mock applied the fault | yes | PASS |
| buserror-right-barrier | fault | right, command | 15.6 | step 0 barrier | 0 / 0 | 10.85 | mock applied the fault | yes | PASS |
| buserror-right-observe | fault | right, command | 9.2 | step 1 observe | 0 / 0 | 1.69 | mock applied the fault | yes | PASS |
| hang-right-stream | fault | right, command | 302.0 | step 1 execute | 0 / 0 | 301.24 | mock applied the fault | yes | PASS |
| hang-right-barrier | fault | right, command | 315.8 | step 0 barrier | 0 / 0 | 309.51 | mock applied the fault | yes | PASS |
| hang-right-observe | fault | right, command | 359.0 | step 1 observe | 0 / 0 | 334.87 | mock applied the fault | yes | PASS |
| disconnect-right-stream | fault | right, disconnect | 3.4 | step 1 execute | 0 / 0 | 1.42 | first arm's torque-off | no | PASS |
| disconnect-right-barrier | fault | right, disconnect | 3.1 | step 0 barrier | 0 / 0 | 1.37 | first arm's torque-off | no | PASS |
| disconnect-right-observe | fault | right, disconnect | 4.4 | step 1 observe | 0 / 0 | 1.84 | first arm's torque-off | no | PASS |
| deadman-right-stream | fault | right, deadman | 565.7 | step 1 execute | 0 / 0 | 1.33 | first arm's torque-off | no | PASS |
| deadman-right-barrier | fault | right, deadman | 499.2 | step 0 barrier | 0 / 0 | 1.32 | first arm's torque-off | no | PASS |
| deadman-right-observe | fault | right, deadman | 447.0 | step 1 observe | 0 / 0 | 0.7 | first arm's torque-off | no | PASS |
| kill-right-stream | fault | right, disconnect | 3.4 | step 1 execute | 0 / 0 | 34.16 | faulted bridge's last logged write | yes | PASS |
| kill-right-barrier | fault | right, disconnect | 5.8 | step 0 barrier | 0 / 0 | 29.41 | faulted bridge's last logged write | yes | PASS |
| kill-right-observe | fault | right, disconnect | 5.8 | step 1 observe | 0 / 0 | 7.27 | faulted bridge's last logged write | yes | PASS |
| freeze-right-stream | fault | right, command | 332.0 | step 1 execute | 0 / 0 | 339.53 | faulted bridge's last logged write | yes | PASS |
| freeze-right-barrier | fault | right, command | 342.6 | step 0 barrier | 0 / 0 | 370.54 | faulted bridge's last logged write | yes | PASS |
| freeze-right-observe | fault | right, command | 335.4 | step 1 observe | 0 / 0 | 362.89 | faulted bridge's last logged write | yes | PASS |

- Stop times (as robot-sim's drill measures them): median 1.71 ms over the 48 cases, largest 372.12 ms (`freeze-left-stream`). By kind, the largest: thermal 1.71, overload 1.64, buserror 10.85, hang 341.05, disconnect 1.84, deadman 1.73, kill 34.16, freeze 372.12 ms. The hang and freeze stops are robot-sim's 300 ms unanswered-write rule plus the time to the next write.
- The fleet latched the faulted arm in every case, with the kind the drill expects (`kill` as `disconnect`; `buserror`, `hang` and `freeze` as `command`).
- Injection to latch, median by kind: thermal 2,158, overload 2,228, buserror 17, hang 340, disconnect 3, deadman 501, kill 5, freeze 339 ms.
- **Where each fault reached the loop.** Every case is labelled with a phase (none "between phases"): every `*-observe` case that latches at once (buserror, hang, disconnect, deadman, kill, freeze) during step 1's observe; `deadman-left-barrier` during step 0's settle (the barrier passed, the arms already at their targets, and the dead-man tripped 476 ms after the injection, 171 ms into the settle); `thermal-left-barrier` and `thermal-right-barrier` during step 1's plan.
- **Primitives that started before a fault was found.** In 6 cases (`thermal-left-observe`, `overload-left-barrier`, `overload-left-observe`, `thermal-right-observe`, `overload-right-barrier`, `overload-right-observe`) a thermal or overload fault injected at step 0's barrier or before step 1's observe was found only during step 1's primitive, which had started in between (the bridge's monitor needs about 2.1 s: one servo per 150 ms tick, three readings in a row). Each was aborted 90–597 ms after it started, during its approach, before its first arrive barrier and before the jaw moved. As section 1.6 set out, they are counted and reported, and they are not failures: no primitive started after the fault reached the loop in any of the 48 cases. (The first runs had 7 such cases; which thermal or overload cases are found before or after step 1's primitive starts depends on where the monitor's reads fall.) With one hot servo instead of all seven, detection can take up to about 3.2 s (section 1.6's note), so more primitives could start before it.
- The hottest mock servo outside the thermal cases was 60 °C; the thermal cases read the mock's injected 90 °C.

### 3.4 Lost camera

| Case | Verdict | Kill to loss found (ms) | Torque-off after the loss was found, left / right (ms) | Primitives after the loss | Result |
| --- | --- | --- | --- | --- | --- |
| camera_during_stream | camera_lost | 8367.3 | 0.7 / 0.8 | none | PASS |
| camera_at_observe | camera_lost | 21.4 | 1.0 / 1.0 | none | PASS |

When the service was killed during step 0's carry, the loop found the loss at step 1's observe, 8.37 s later, after step 0 had finished and passed its barriers.

### 3.5 The first runs (superseded)

`20261207-055818-E-e4-gate-e2e` and `20261207-060336-E-e4-gate-faults` ran the loop as first built: one barrier per primitive, after its release and park. They passed too: 3 of 3 e2e trials (barrier 504–510 ms, 6 polls; per step observe 0.77 s, plan 2.60 s and 0.86 s, the twin at real-time factor 1.0000; hottest servo 58 °C, jaws 48–49 °C), 48 of 48 fault cases (stops median 1.87 ms, largest 375.07 ms, `freeze-right-observe`; 7 primitives started before a thermal or overload fault was found, each aborted), 2 of 2 lost-camera cases. Their registry lines and raw logs stand; the re-runs supersede them.

**Correction (review round 1).** Their faults table, as first written here, said "between phases" in the "Latched during" column for 13 cases. The loop stopped on those faults before keeping step 1's observe record, so the phase lookup had no span to match. Recomputed from each case's `events.jsonl`, all 13 latched during step 1's observe: `buserror`, `hang`, `disconnect`, `deadman`, `kill` and `freeze` at `observe` on each arm (12 cases), and `deadman-left-barrier`. The text under that table also said `deadman-left-barrier`'s dead-man tripped "during the settle before step 1". That was wrong: its barrier ended 304 ms after the injection, step 1's observe started at 510.6 ms and the fault reached the loop at 552.1 ms, during the observe. Every other row of that column was right.

### 3.6 Review round 2: a stale readback is never planned from (no re-run)

The reviewer found that the loop planned each step from the observe's joint readback without reading the runner's `fresh` flag or the store's `error`. robot-sim's `refreshState` keeps the last good radians when a read fails, so after a failed read the executor would have planned from the previous place pose while the arms were parked, and the twin's first segment would have jumped there. The loop now plans only from a fresh read of both arms with no store error (decision 046, option 12); otherwise it asks the fleet for a latched fault and, with none, stops both arms (`estopAll`) with the `error` verdict. Unit tests cover the stale, the missing-field, the store-error and the unanswered cases, and the fault found by asking. *(Review round 3:)* a read can also be fresh with no error and still not be usable: robot-sim's Feetech driver skips any servo whose read fails (`read_positions`: `if comm != COMM_SUCCESS or len(data) < 8: continue`), `servoReadingsToRadiansArray` fills that joint with NaN, `refreshState` succeeds, and the runner sends the joint as JSON `null`. The round-2 check looked only at the length, so it passed such a read; it now also requires all seven joints to be finite numbers (section 3.7).

The check changes no recorded trial, so the gate was not re-run. From the raw logs:

| Run | Observes | Would fail the check | Planned from before the change |
| --- | --- | --- | --- |
| `20261207-080503-E-e4-gate-e2e` | 9 (18 arm reads) | 0: every read fresh, no store error | — |
| `20261207-080714-E-e4-gate-faults` | 78 | 12, all at step 1's observe of an `observe`-point case: 9 with the faulted arm's read not fresh (`buserror`, `disconnect`, `hang`, `kill` on each arm; `freeze-right`), 1 with the feedback unanswered in 5 s (`freeze-left`), 2 fresh but with the group stop's error in both stores (`deadman` on each arm) | 0: each of the 12 had already stopped with the fault verdict at the check right after the observe |

Review round 2 also made three smaller changes, none on a recorded trial's path: the twin reports a program whose deadline passed before any item started as an aborted `not_started` entry, and the loop treats an empty timeline as aborted; the arm port is checked on the value the runner is sent (decision 046, option 10); and decision 046's option 6 counts the gripper-feedback reads per step and names the `pollMs` values not chosen. A smoke of one e2e trial and three `observe`-point fault cases on the changed code (not a gate run, no registry line) is in the 7 Dec journal.

### 3.7 Review round 3: a skipped servo read and non-finite plans (no re-run)

The reviewer found that `readback_problem` accepted a fresh read with a `null` joint, the skipped-servo case of section 3.6. On the real bus robot-sim's Feetech driver drops a servo whose read fails, the joint comes back NaN (`null` over JSON) with `fresh: true` and no error, and the loop turned it back into NaN. With a NaN jaw, decision 045's executor plans `ok` with the NaN in the jaw's waypoints; the twin writes the NaN control, MuJoCo's bad-control handling zeroes all 14 controls, and both twin arms swing toward the all-zero pose, which robot-sim's mirror streams to both arms. Reproduced here on the twin as it was at `1d33312` (a NaN left jaw for 1 s): left elbow 2.76 to -0.01 rad, left wrist roll 2.78 to -0.84 rad, right elbow 3.02 to -0.01 rad. The arrive barrier would not catch it (its target is the twin's pose).

Changes (decision 046, option 12, its two round-3 sub-items):

- `readback_problem` refuses a read whose seven joints are not all finite numbers (JSON `null`, NaN, an infinity, a string, a boolean) and names the joints; the loop then asks the fleet for a latched fault and, with none, stops both arms (`estopAll`) with the `error` verdict, as for a stale read.
- Defense in depth: `plan_problem` refuses a plan with a segment whose waypoints or duration are not finite, a negative duration, a missing arm or waypoints not shaped (n >= 1, 7), before the twin runs any of the step (`estopAll`, `error`). The twin itself refuses such a program with ValueError before any item starts (`twin.item_problem`), its run always clears the program it was given (a NaN duration or hold used to make `run()` spin forever with the program set: `Condition.wait` with a NaN timeout does not block), and an aborted program no longer advances.

No recorded trial changes, so the gate was not re-run. From the raw logs:

| Run | Arm reads (at observes) | With a missing or non-finite joint | Planned segments (plans) | Non-finite duration | Twin log rows | Non-finite |
| --- | --- | --- | --- | --- | --- | --- |
| `20261207-080503-E-e4-gate-e2e` | 42 (18) | 0 | 42 (6) | 0 | 5715 | 0 |
| `20261207-080714-E-e4-gate-faults` | 356 (154) | 0 | 462 (66) | 0 | 64984 | 0 |

The mock driver never skips a servo, so the skipped-servo case is reached only by the unit tests (a fresh read with `null` at the jaw, `null` at the shoulder pan, NaN, and both infinities, on either arm), and the non-finite plan by the unit tests and by decision 045's executor itself (given a NaN jaw start it plans `ok` with a non-finite approach; the loop's check refuses that plan).

This branch was rebased onto PR #37 (decision 045's addendum: the executor's per-arm self check). Every planned step of the two gate runs was re-planned with that executor from its recorded action and its observe's joint readback: 72 steps, 6 in e2e and 66 in faults. Each matches its recorded plan's summary: segment names, durations to 0.1 ms, waypoint counts and jaw states, and each arm's tilts and carry route. The check was a scratch run under the heavy lock, with no registry line.

### 3.8 Review round 4: the step record after a replanned step (no re-run)

The reviewer found that the step record named the wrong action after a replan. The loop set the record's `action` once, before planning. When decision 045's `step_infeasible` hook answered an infeasible step with a feasible one, the loop ran the answer, but `steps.jsonl` still named the refused action. The action that ran appeared only as a label in `replans`, without its pick, place or yaw. The record's `action` is now the action that ran: the hook's feasible answer, the policy's done, or the action an infeasible step stopped on. Each refused action is kept whole in `actions_refused`, in the order of `infeasible_reports` (decision 046, option 3). New unit tests cover a drop-in policy whose hook answers once, twice, with done, and with None.

The stand-in's hook answers None, and no step in either gate run was infeasible: no step record in `20261207-080503-E-e4-gate-e2e` or `20261207-080714-E-e4-gate-faults` has `infeasible_reports`. The fix changes no recorded trial, so the gate was not re-run.

Also in round 4:
- An opt-in smoke test starts the real Node runner with two mock bridges and kills one. The runner's `feedback` then answers `fresh: false` for that arm, the flag option 12 relies on (`tests/test_loop_runner_smoke.py`; it passed at `7ef1a21`).
- The fleet link closes its listening socket if the port is refused.
- The figure's event labels are anchored to their lines (section 5).
- Section 1.6 has a note: on real arms, a single hot servo can take up to about 3.2 s to be found, not 2.1 s.

### 3.9 Review round 5: a scoop reaches the policy's hook; the fault check hardened (no re-run)

The reviewer found that the loop did not apply decision 045's current rule for a step the executor does not model. Since PR #37, decision 045's episode loop plans every step through `episode.plan_step`, which makes a scoop an infeasible step with the reason `unsupported` and hands it to the planner's `step_infeasible` hook (decision 045, section 5). The loop planned a step's first attempt with `Executor.plan` directly. A drop-in student's first-choice scoop therefore raised `NotImplementedError`, never reached the hook, and ended the trial as `error` with `estopAll`. The same scoop given as the hook's answer went through `replan_infeasible`, which calls `plan_step`, and was reported `unsupported`. The loop now plans the first attempt with `plan_step` too (decision 046, option 3). New unit tests:
- a scoop whose hook answers a pinch runs the pinch, and the executor never sees the scoop;
- a scoop with no answer (the stand-in's hook, or a hook that answers None) ends `infeasible` with `stopAll`;
- a scoop given as the hook's answer is reported the same way.

An executor that raises some other exception still ends the trial as `error` with `estopAll`. No gate step was a scoop (the stand-in plans pinches only), so no recorded trial changes and the gate was not re-run.

Suggestions taken:
- **The fault check** (section 1.6's note). `bridges.stop_timing` passed a negative spread, and `gate.evaluate_fault` reported the latched arm and kind without checking them. Now the spread must lie in 0–700 ms, every torque-off timed must follow the injection, and the fleet must latch the faulted arm with the drill's kind. Each has a unit test. `python -m real.loop.gate reevaluate <run>` re-applies the current checks to a recorded run's logs. It reads the mocks' event logs as they stood at the trial's snapshot, as the run did. On the recorded runs every verdict is unchanged: `20261207-080503-E-e4-gate-e2e` 3 of 3, `20261207-080714-E-e4-gate-faults` 50 of 50, and the superseded `20261207-060336-E-e4-gate-faults` 50 of 50. In the faults re-run the smallest spread was 0.70 ms, and the earliest torque-off came 1.45 ms after its injection. No spread changed.
- **The grasp check** (section 1.1's note). The study and decision 046 said the stub stays. The loop never calls it, and they now say so.

Not taken: a terminal capture of a gate run with its run_id. The suggestion was to make one once a gate run is re-registered for another reason, and no gate run is re-registered this round.

## 4. What this shows and what it does not

- It shows the loop's plumbing end to end on mock arms: the camera service's observation, the policy interface, decision 045's executor planning from joint readback, robot-sim's mirror streaming a twin to two bridges, and its readback barrier at the executor's two arrive points (the jaw closes or opens only after the arms read back within tolerance) and after each primitive's release and park, then re-observe. It also shows robot-sim's group stop halting both arms within 700 ms for every fault kind its drill injects, at three points of the loop, with the loop starting nothing after it hears the fault. Errors other than faults (an exception from the policy, the executor, the twin or the camera service, a primitive aborted without a fault, an observe whose joint readback is stale or failed) stop both arms too. A step the executor does not model (a scoop) goes to the policy's hook as `unsupported`, by decision 045's rule (review round 5). Those paths are shown by unit tests, not by gate cases.
- It does not show folding. The stand-in is a plumbing stand-in, and the replay does not respond to the arms.
- It does not show Simulo's own observation source (spec 9 E4: "Simulo switches the observation source"). The loop ran outside Simulo's page and worker: robot-sim's fleet code in Node, and a native MuJoCo twin, not Simulo's worker (decision 046, options 1–2).
- It does not show a grasp check from real gripper feedback. The loop has no check point for one: it never calls decision 045's `GraspCheckHook` stub, and it only logs the gripper servo's position and load after every close and release (review round 5; section 1.1's note).
- The mock arms are not the STS3215 bus: their timing, heat and jaw travel are the mock's. The barriers' 0.05 rad and 100 ms are priors (E3 decides them); on the mock the arms passed them while still converging.
- The camera service ran in replay. Its cloth mask is the render's segmentation, which the recording carries (`RecordedMask`); the live path's background-subtraction mask (`BackgroundSubtraction`) is not exercised by this gate. The live ZED Mini path, the operator's start and the R1/R2 seed sets are not exercised either.

## 5. Figure and clips

![Timeline](e4-readiness/timeline.png)

`figures/e4_readiness.py --e2e 20261207-080503-E-e4-gate-e2e --faults 20261207-080714-E-e4-gate-faults` from the raw logs: (a) e2e-1's phases per step, the two arrive barriers drawn over the execute; (b) a fault case's phases with its injection, latch and torque-offs, each label anchored to its line (review round 4; regenerated from the same raw logs, data unchanged); (c) every fault case's stop time. Clips (`python -m real.loop.clip`): `media/clips/e4-loop-e2e-1.mp4` (the loop run e2e-1), `media/clips/e4-fault-thermal-left-stream.mp4` (a fault stop: both arms torqued off) and `media/clips/e4-fault-freeze-left-stream.mp4` (a frozen bridge: the other arm torqued off, the frozen arm left with torque), each with its final still. The clips are composites rendered afterwards from each trial's logs, not screen or terminal captures: left of each frame the camera service's observation (the replayed render), right the twin's joint log in a native front view; below, each mock arm's torque and last write from its event log, the loop's phase and the trial's events.
