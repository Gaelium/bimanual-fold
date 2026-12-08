# Session 5: Real trials (spec 11, step 5): skeleton

Spec 11: "Real trials: 10 on the calibration shirt and 10 on the unseen shirt, per the trial protocol in Phase E."

**This page is a skeleton.** It quotes the protocol and bars the trials follow and names what fills the procedure and
what it waits on. No step is written yet: the trial runner, the real loop and the shipped policy do not exist. Nothing
here is a step to run.

<!-- every-session checklist: tests/test_hardware_kit.py checks that each session file carries it verbatim -->
- [ ] **The power switch within reach** of Connor for the whole session. It is the e-stop (spec 9, E4). Stop a bridge
      with Ctrl-C: that runs its shutdown, which cuts its arm's torque; a closed terminal window or a killed process
      leaves its arm powered (robot-sim PR #59, `packages/robot-sim-bridge/docs/two-arms.md` on its branch).
- [ ] **A clear workspace**: nothing on the work surface but what this session uses; no cables across an arm's path.
- [ ] **The agent's speed caps active**: every bridge at its defaults or stricter (torque cap 0.6, 700 ms dead-man,
      the mirror's slew cap; RULES). With two arms, each bridge also runs `--watchdog-ms 450` (decision 039, robot-sim
      PR #59). Never the bring-up log's `--torque-limit 0.9`
      (`robot-sim:packages/robot-sim-bridge/bridge/HARDWARE-NOTES.md`).
- [ ] **Nothing moves until Connor starts it.** The agent never runs a command that enables torque on its own.
- [ ] **A phone recording** running for the video (spec 10).
<!-- end every-session checklist -->

## The protocol, as the spec writes it

- **Trial protocol** (spec 9, E4): "a script draws a start pose from the Tier-1 distribution and overlays it on the
  live camera image. Connor places and flattens the shirt, steps back and starts the trial, and does not touch it until
  it ends. The power switch is the e-stop."
- **Start poses:** the Tier-1 zone, ±2 cm and ±7.5° around the nominal pose, applies to the real trials' start poses
  (decision 020, SPEC Amendments).
- **Logs per trial** (spec 9, E4): "raw stereo frames, observation grids, actions, joint logs, gripper feedback, the
  final photo and the verdict." The ZED left camera records during every real trial and Connor films on his phone
  (spec 10).
- **Real success** (spec 1): "the same footprint test, computed from the final ZED Mini observation, plus a top-down
  photo. The independent verifier (section 10) confirms every verdict."

| Gate | Trials | Bar (spec 1) |
| --- | --- | --- |
| R1 Real fold | calibration shirt, 10 | ≥ 7/10, and no e-stop caused by the system |
| R2 Real fold, unseen shirt | second shirt of similar size, 10 | reported |

Gate E (spec 9): R1 with R2 reported; both arms connected, calibrated and mirrored from Simulo under the full safety
stack; and `docs/sim-to-real-gap.md` comparing failure categories per step in real and sim. Fallback if R1 fails
(spec 9): check calibration residuals and the depth model on the failed frames; refit the camera pipeline and widen
randomization where real data falls outside it; retrain in sim; run R1 again; if it still fails, report it as failed
with the failure categories. Real data never trains the policy. Afterwards a subagent that built and trained nothing
re-scores R1 and R2 from the trial logs and photos (spec 10, `docs/verification.md`).

## What fills this page, and what it waits on

- **Phase D:** the shipped policy, with S1, S2 and S3 passed, and after the refit's recheck ([04-refit.md](04-refit.md)).
- **E2:** the two-arm real-robot stack, robot-sim PR #59, merged into `feat/bimanual-fold` at `563ed53` on 5 Dec 2026
  at 23:00 EST (6 Dec, 04:00 UTC), with its E-STOP follow-ups PRs #62 and #64. Its record is
  [decision 039](../decisions/039-two-arm-estop.md), with two questions for Connor open (Q-E1, Q-E2). *(Corrected
  7 Dec 2026: this line said "open on 5 Dec 2026".)* *(Later on 7 Dec 2026: Connor answered Q-E1, Q-E2 and PR #59's
  questions 1 and 3–7 (decision 047, answers 4–11). They were built in robot-sim PR #65 (two arms, merge `bb6124e`)
  and PR #66 (a single arm, merge `170a21a`), decision 039's follow-ups 3 and 4. With them a two-arm group refuses to
  power any arm while a connected arm's bridge reports a dead-man over 450 ms, or none. After a lost connection it waits for "Its power
  switch is off" before releasing its latch. This page's steps were not re-read against them.)*
- **E4's real loop:** built for the design phase in `real/loop/` (decision 046,
  [real/loop/README.md](../../real/loop/README.md)): the camera service's observation, the policy, decision 045's
  executor planning from the joint readback (only a fresh read of both arms with every joint finite, decision 046
  option 12; a plan with a non-finite segment never reaches the twin), a sim twin
  streamed to robot-sim's fleet, and its readback barrier
  (`waitForArmsReadback`, PR #59) at the executor's arrive points before the jaw closes and before it opens, and again
  after each primitive's release and park; then re-observe (decision 046, option 11). Still open: Simulo's own
  real-camera observation source (robot-sim; `real/camera/PROTOCOL.md` is its contract), grasp checks from real
  gripper feedback (spec 7; the loop logs the gripper servo's position and load and has no check point yet: it never
  calls decision 045's `GraspCheckHook`, and a check that can stop the carry needs the twin's program split after the
  close, as it is at the arrive barriers), the student in place of
  the loop's plumbing stand-in, and the arms' real ports and E3's profiles (`real/loop/safety.py` refuses anything but
  the mock today).
- **The Phase E readiness gate:** the whole real loop end to end against two mock arms and a replayed stream of
  rendered stereo frames, with an injected fault on either arm stopping both (spec 9). Protocol and results:
  [docs/studies/e4-readiness.md](../studies/e4-readiness.md); runner `python -m real.loop.gate`. Before the
  hardware phase: if the lock has moved past `7ef1a21` (decision 039.17), run at least a smoke of the gate at the new
  pin, because the loop's start calls `mirrorAllArms(true)`, which 039.17 changes. A thermal or overload fault on a
  single servo can take up to about 3.2 s to be found (robot-sim's bound); the gate's 2.1 s had every servo
  faulted (decision 046). The gate's fault check also requires the latch on the faulted arm with the drill's kind and
  every torque-off after the injection (decision 046, option 5); `python -m real.loop.gate reevaluate <run>` applies
  it to a recorded run.
- **The trial runner:** its start (the Tier-1 draw and its outline on the camera image, `real/loop/start_pose.py`)
  and its log (raw stereo frames and grids through the camera service's recorder, actions, joint logs, gripper
  feedback, the final photo and the verdict, `real/loop/trial_log.py`) run in the readiness gate on replayed frames;
  the live image, the operator's start and the R1/R2 seeds are not built.
- **The 20 start poses' seeds:** `experiments/heldout_seeds.json` holds no set for R1 or R2; fixing one belongs to the
  trial runner's item, before any trial.
- **The two shirts** measured in [02-measure.md](02-measure.md), and the grippers past their bench and 20-grasp tests
  ([03-calibrate.md](03-calibrate.md)).
