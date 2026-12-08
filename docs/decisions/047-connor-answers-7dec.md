# 047 — Connor's answers of 7 Dec 2026 (answers 2–20): the pinch's fingertip rule, the expert's whole-mesh reading and its hidden-pick report, the two-arm and single-arm safety changes, the gripper's six questions, the camera platform, the work surface and the pipeline diagram

- **Date:** 2026-12-07
- **Phase:** C, D, E and the hardware phase (records only)
- **Status:** **Accepted: decided by Connor on 7 Dec 2026.** Nothing is built here. Each answer names where it is recorded and what implements it (section "What comes next"). No implementing item has run yet. *Later on 7 Dec 2026: the executor item ran (decision [048](048-executor-pinch-rule.md), answers 2 and 13), and both robot-sim items were built and merged into `feat/bimanual-fold`: the two-arm item as robot-sim PR #65 and the single-arm item as PR #66 (decision [039](039-two-arm-estop.md), follow-ups 3 and 4: 039.18 and 039.19). "What comes next" gives each item's status.*
- **Made in Connor's place:** no, for his answers. Yes, for every reading beyond his words. Each is marked **Reading** below:
  - answer 2: how his rule is measured; that the tips may not touch at the place either; which finger geoms are "the tips"; and where "carrying" starts (lift-off bounded by the carry's first 5 mm of horizontal motion, added 7 Dec in review);
  - answer 3: what "a point the camera can't see" is, and that the rate is reported, not used to exclude anything;
  - answer 4 and the third case of answer 11: that his answer covers the change of one existing robot-sim test's expectation each;
  - answer 6: what "refuse to start" covers;
  - answer 11: which case is "the third case" (the two-arm item confirms it with him before it builds the latch; *changed 7 Dec 2026 at PR #38's merge: the orchestrator ruled that his words repeat the list's default for question 11 verbatim, so this reading stands and the item built it without asking again, robot-sim PR #65, 039.18 (d)*);
  - answer 12: that no print-estimate inertial variant is added;
  - answer 13: that the speed limit he set for closing also holds for opening (the release ramp); *and (added 7 Dec 2026, from decision 048) that it limits the jaw's command, not its executed speed;*
  - answer 14: which friction "the printed pad's friction" sets;
  - answer 18: what "that additional money" is.

  Two points his words do not settle are not read here (answers 14–17, Gate C's open points): the Gate C item sets and records open point (i) before its first run, and asks Connor about open point (ii). *(Open point (ii) was answered by Connor at about 12:40 on 7 Dec, his answer B; recorded here on 8 Dec in PR #41's review, under the open points.)*
- **Commits / runs:** PR `records/connor-7dec`. No run was made for this record.
  - His answers are quoted in full below, from the orchestrator's verbatim copy. The copy is kept outside the repo and is not committed.
  - The diagram he supplied: [`docs/pipeline-diagram.svg`](../pipeline-diagram.svg), unchanged (14,368 bytes; sha256 `c034d39faea2944114967b5a04ef754b6dae94dc2834c6ad30211f12753049c5`).
  - Its copy with two labels updated: [`docs/paper/pipeline-diagram.svg`](../paper/pipeline-diagram.svg).

## Context

On 7 Dec 2026 the orchestrator sent Connor a numbered list of the 20 questions then open. They came from:
- PR #33's stop;
- decisions 031 (its six questions), 042 (option 6) and 045 (option 6);
- decision 039 (Q-E1, Q-E2) and robot-sim PR #59 (its questions 1 and 3–7);
- decision 032's platform BOM, whose sale prices end on 10 Dec 2026;
- decision 034's open work-surface question;
- spec section 4's lost diagram.

He answered the same day; the first message did not answer question 19, and its attachment did not arrive. A follow-up at about 09:15 brought the diagram file and answer 19.

**Answer 1 is recorded in decision [043](043-gate-b-training-cloth-waiver.md)** (PR #33): the Gate B stability FAIL is kept on record and waived for `emp256_m0.5_2k_mu_mem256`, with the Phase D stretch flag. It is not recorded again here.

## The questions as listed, and his answers, verbatim

The list, as the orchestrator numbered it that day:

> 1. Gate B on the training cloth: (a) keep the bar so the cloth fails; (b) change the stretch reading; (c) keep the cloth, bar and FAIL, waive for this cloth.
> 2. Fingertips on the table during a pinch: (a) both tips anywhere in a pinch up to 3 mm (executor now); (b) only descending, closing, lifting off; (c) S3 as written.
> 3. Decision 042 option 6: the expert reads the whole cloth mesh, not named keypoints.
> 4. Q-E1: a per-arm stop during Mirror all's go-to-start also keeps the other arm from powering on.
> 5. Q-E2: E-STOP clears a far-move "Proceed" prompt already showing (single and two-arm panels).
> 6. robot-sim #59 Q1: the 450 ms dead-man flag.
> 7. #59 Q3: single-arm Torque on (writes once; trips 0.7-0.85 s later; powered with dead-man unarmed if no live reading).
> 8. #59 Q4: after a killed bridge, require a "power switch is off" acknowledgement before Disconnect releases the group latch.
> 9. #59 Q5: single-arm panel refuses re-calibration while mirroring.
> 10. #59 Q6: single-arm double start during go-to-start: refuse in the store, or disable the button.
> 11. #59 Q7: pulled USB cable; options: leave it / latch a group fault only when an arm's Torque on failed partway and its estop failed too / any failed or unanswered poll stops the group. Plus the known display issue: a trip or Disconnect while set_torque(true) is in flight can leave the panel showing torque on.
> 12. Decision 031 Q1, C5 mass basis.  13. Q2, slide gripper and its 0.1 kg armature.  14. Q3, TPU 95A pads.  15. Q4, closing on bundles over 4.8 mm.  16. Q5, Gate C grasps with the miss-and-slip randomization off.  17. Q6, lower z-blades 1.0 or 1.2 mm.
> 18. Camera platform parts (sale ends 10 Dec).  19. Work surface textured or plain.  20. Spec section 4's pipeline diagram.

His answers:

```
1c. Keep the FAIL on record and waive it for emp256_m0.5_2k_mu_mem256:
    one edge per episode, inside the stack, folds succeed, no other sign
    of instability. Flag every Phase D episode (expert and DAgger) with
    any edge over 1.3x at rest, leave flagged ones out of training, and
    stop if more than 1% get flagged.
2.  (b), but including the wait: the tips may touch, up to 3 mm deep,
    from touchdown to lift-off at the pick spot, staying within 5 mm
    (horizontal) of where they touched down. No contact while carrying.
3.  Accept. Also report how often the expert picks a point the camera
    can't see (under another layer); the student can't learn those.
4.  Yes.  5. Yes.
6.  Have the bridge report its dead-man setting, and have the two-arm
    panel refuse to start above 450 ms.
7.  Both: refuse Torque on until there's a live reading, then keep
    resending as groups do.
8.  Yes.  9. Yes.  10. Refuse in the store.
11. Stop the other arm in the third case only. The torque display
    issue: fix it, low priority.
12. Printed basis; accept the overrun, since the wrist only goes from
    0.111 to 0.116 of stall. Weigh the printed jaw on the bench.
13. Use the slide in Phase C, Phase D and Simulo. Keep 0.1 kg and limit
    closing to the servo's no-load speed.
14. Accept 95A for the first print, as long as Gate C's sim uses the
    printed pad's friction. Design and price the silicone pad before
    the hardware phase.
15 and 17. Keep the 1.0 mm blades and lower the gripper servo's torque
    limit so tip force tops out near 10 N. That puts the blade near 0.6
    of buckling and also caps thick bundles. Only if Gate C's sim
    grasps hold at that force; otherwise report back.
16. Agreed: gate with the randomization off and report both.
20. The original is attached (pipeline-diagram.svg). Update its two
    stale labels.
```

Same message: "Don't buy anything, but I am willing to spend that additional money on the platform parts or build my own for a lesser price that matches the specs. So continue using it in sim"

Follow-up, about 09:15: "Done, the diagram is there" / "I believe it's plain. The table is a smooth wood"

## Answer by answer

### Answer 2: the pinch's fingertips on the table (decision 045, option 6; spec S3)

**The question.** Decision [045](045-full-arm-executor.md) (option 6) let both fingers go 3 mm into the table on every segment of a pinch. That departs from S3 ("no arm–table contact except the lower fingertip during a scoop") and from decision 006. In the executor's exercise the fingertips touched the table in 10,690 of 146,034 control steps (close 7,783, carry 1,861, the wait before the close 842, descend 204). The options were (a) as coded, (b) only around the grasp, enforced by segment, (c) S3 as written.

**His answer.** "(b), but including the wait: the tips may touch, up to 3 mm deep, from touchdown to lift-off at the pick spot, staying within 5 mm (horizontal) of where they touched down. No contact while carrying."

**What it changes.** S3 gains a pinch exception (SPEC Amendments, 7 Dec 2026). The scoop keeps S3's own words. Everything else in S3 is unchanged (no arm–arm contact, servo torque ≤ 60% of stall, no joint-limit hits).

**Reading (made in Connor's place by the orchestrator, in the brief for this record): no contact at the place.** His answer allows contact only at the pick spot. So at the place the tips may not touch the table, as while carrying.

**How the rule is measured** (Reading, made in his place, so that the executor item can test it). It is measured per arm, per step, at every physics step of every simulated episode that S3 covers.

1. **The tips.** **Reading:** the four sprung fingertip geoms of decision 031's model:
   - the lower finger's `lower_wedge_grip` and `lower_wedge_outer`;
   - the upper finger's `upper_tip` and `upper_tip_block`.

   These are the geoms that ride on the two z-flexures (`hardware/gripper/sim_checks.py`). Decision 031's `FINGER_GEOMS` also names `upper_post`, the upper finger's post. The post is not a tip, so under this reading its table contact counts as arm–table contact. In the exercise neither `upper_tip_block` nor `upper_post` touched the table (0 geom-steps each), so the reading changes no recorded count.
2. **Touchdown and lift-off are events.**
   - *Touchdown* is the first physics step of the step at which any tip geom of that arm is in contact with the table. It must fall in the descend, the wait before the close, or the close. A contact before the descend starts (in the approach) is a violation.
   - *Lift-off* is the first physics step after the close ends at which no tip geom of that arm is in contact with the table.
   - The window runs from touchdown up to lift-off, and contact is allowed only inside it.
   - **Lift-off always falls inside the carry.** Decision 045's carry segment starts at the grasp pose (`training/executor/motion.py` builds it from the closed grasp configuration), so the close ends where the carry begins. Under this definition, tip contact in the carry before lift-off is inside the window, and only the 3 mm and 5 mm limits below bound it. Connor's "No contact while carrying" is therefore read with a bound on lift-off:
   - **Reading (added 7 Dec in review): "carrying" starts when the carry's commanded path has moved the jaw's grasp point 5 mm horizontally from where it was at the end of the close.** Lift-off must come before that physics step; a tip still on the table at or after it is contact while carrying, a violation. The bound is on the plan, so the plan check and the runtime test read the same step. The 5 mm is the one his answer already names. Both of decision 045's carries leave the grasp vertically: the half-ellipse (`arc`) moves the grasp point horizontally by half the pick-to-place span times (1 − cos θ) while it rises by the action's lift times sin θ, and the joint-space carry first backs up the pick's own descent. Arithmetic, not a measurement: on a 0.2 m span the 5 mm is reached at θ ≈ 0.32 rad, when the jaw has risen 0.31 of the action's lift.
   - Any tip contact after lift-off and before the arm's next step's descend is a violation: the rest of the carry, the release and rise at the place, the park and the settles. Contact by any other arm geom is a violation as S3 already says.
   - Tips that leave the table and touch it again inside the window (before the close has ended) are still inside it.
3. **"up to 3 mm deep"** is decision 031's C2 press reading. Each finger's *rigid tip point* is the point where its tip would be without its z-flexure, and its depth below the table top must stay at or under 3.0 mm at every physics step of the window, with no tolerance.
   - For the lower finger this is exactly C2's reading: `sim_checks._tip_z`, the point `hardware.gripper.model.TIP_POINT_F_M` on the `<side>_Fixed_Jaw` body.
   - For the upper finger it is the same reading at its own rigid tip point (**Reading**).

   The table stops the sprung tip itself: in the C2 presses the tips sank 0.006–0.62 mm into the table, depending on the pitch and the contact model, while the flexures took the rest.
4. **"within 5 mm (horizontal) of where they touched down"** is the horizontal distance of each fingertip contact point from where that point of the tip was when its finger touched down.
   - Each finger has its own touchdown step: the first step of the window at which any of its tip geoms touches the table.
   - At every later step of the window, take each contact point *c* between one of its tip geoms *g* and the table. Express *c* in *g*'s frame, and take the same body-fixed point at *g*'s pose at the finger's touchdown. The distance between the two in the table plane (x, y) must be at most 5.0 mm.
   - So no point of a touching tip has slid more than 5 mm across the table since its finger touched down. A tip that rocks from one edge onto another without sliding does not count as moving: a box on a plane makes its contact points at its corners, and those jump when it rocks.
   - *Changed later on 7 Dec by Connor's answer A ([decision 048](048-executor-pinch-rule.md)): "The 5 mm rule is about dragging the jaw, not the jaw's own stroke. The fixed finger stays within 5 mm of touchdown; the moving finger may travel along the closing direction and drift no more than 5 mm in any other direction; both tips stay within 3 mm depth." The fixed (lower) finger keeps the measurement above; the moving (upper) finger's distance is taken less its component along the jaw's closing direction. This item's text above is the earlier reading, kept as written.*
5. **What is reported.** Per episode and per arm:
   - the windows;
   - the steps with a tip on the table;
   - the largest depth and the largest horizontal distance;
   - every violation, with its kind (outside the window, at the place, while carrying, depth over 3 mm, drift over 5 mm, a non-tip geom) and its segment.

   S3 counts an episode with any violation as a failure.

For scale, not under this rule: in the exercise the jaw closed 1.1–2.3 mm into the table, within 4.0 mm of the pick (decision 045, Evidence). No episode has been measured under the rule.

**Where it is implemented: the next executor item** (`training/executor`), test-first, before any S3 or gate report uses the full-arm executor:
- the plan check's allowance by segment, so that a plan it accepts can meet the rule (how it keeps the post off the table is that item's to set and record);
- the runtime events and measurements above;
- a re-run of the exercise.

Until then decision 045's allowance (both fingers, any segment of a pinch) is wider than the rule. Decision 045 already bars every S3 and gate report until this lands. Its other bar, the per-arm self-collision check, landed on `main` on 7 Dec (decision 045's addendum, PR #37).

### Answer 3: the expert reads the whole cloth mesh (decision 042, option 6)

**The question.** Decision [042](042-expert-v1.md) (option 6.2): the expert plans from the whole vertex array, not from the named keypoint vertices that spec 8's wording names. So spec 8's policy 1, which runs the expert's planning code on predicted keypoints, would need an adapter.

**His answer.** "Accept. Also report how often the expert picks a point the camera can't see (under another layer); the student can't learn those."

**What it changes.**
- **The expert's reading.** Spec 8's expert reads the whole cloth mesh (SPEC Amendments, 7 Dec 2026). Decision 042's option 6.2 is now his choice, not a reading made in his place.
- **Policy 1 is not decided here.** His answer accepts the expert's reading and does not choose between building the adapter and policy 2. Decision 042's option 6 list says what an adapter would have to predict; it is built when policy 1 is trained, if it is.
- **A new report, the hidden-pick rate.** For every expert run from expert v2 on: how many of the expert's picks, and what share of them, grasp a point that the camera cannot see because another layer of cloth covers it. It is reported per run, per arm, and per kind of step (side folds, hem fold, corrections), with Wilson intervals.
  - **Reading** (made in his place): "the camera can't see" is read from the fixed camera of decision 008, from its left camera, which gives the mask (spec 8). It is read at the state the step's pick is planned from, which is the observation the student would act on.
  - **Reading:** a pick is hidden when the line from that camera's optical centre to the grasped point passes through another part of the cloth before reaching it.
  - The exact test (which vertex is "the point", the tolerance that tells another layer from the point's own layer) is expert v2's to set and test before its first run.
  - **Reading:** the rate is reported, not gated. It changes no success count and excludes no episode or pick from training: he asked for a report.

**Where it is implemented:** the expert v2 item (`training/expert`), together with decision 043's stretch flag. Not yet built.

### Answers 4–11: the two-arm and single-arm real-robot stack (decision 039; robot-sim PR #59)

Nothing changes in robot-sim by this record. Each change below is a robot-sim item, test-first with new tests, recorded in that item's PR body and module docs, as robot-sim PR #62 recorded Connor's 5 Dec approval. Spec 9 (E2) and robot-sim's rules hold:
- every frozen robot-sim number stays, and so do the bridge's safety defaults (torque cap 0.6, the 700 ms dead-man, the slew limits);
- answers 5, 7, 9, 10 and 11's display fix change single-robot behaviour, and these answers are Connor's approval for those changes only;
- any existing test whose expectation an answer would change, other than the two named under answers 4 and 11, is a stop-and-ask for the item that meets it.

The planned split: a **two-arm item** (answers 4, 6, 8 and the latch of answer 11), then a **single-arm item** (answers 5, 7, 9, 10 and the display fix of answer 11).

| # | Question (record) | His answer | What changes | Item |
| --- | --- | --- | --- | --- |
| 4 | Q-E1 (decision 039): with two arms, should a per-arm stop (Torque off, Stop mirroring or Disconnect) during Mirror all's go-to-start also stop the other arm before it powers on? Today the other arm gets torque on and ramps, then Mirror all's all-or-nothing rule torques both off (039.17, item 4). | "Yes." | Such a stop also ends the other arm's start before its `set_torque(true)`, as the same stop during Mirror all's far-from-sim read already does (039.17). This reverses 039.17's item 4. **Reading:** decision 039 named the cost of a yes: the existing fleet test "Torque off on one arm while both reads are out (Mirror all)…" (`src/store/realRobotFleet.test.ts`, line 1364 at `e35827b`) pins the old behaviour. His yes is read as approving that one test's expectation changing. The item writes the new tests first and states the edit, as his, in its PR body. | two-arm |
| 5 | Q-E2 (decision 039): an E-STOP does not clear a far-move "Proceed" prompt already showing, so one click after an E-STOP can start the move (by code reading at `e35827b`: the single store's `estop()` leaves `pendingMirrorConfirm` set, the fleet's `estopAllArms()` leaves `pendingConfirm` set). | "Yes." | An E-STOP clears a far-move prompt that is showing, in the single-arm and the two-arm panels. The single-robot part is a behaviour change, approved here. The click path was found by code reading only (decision 039); the item's new tests exercise it first. | single-arm (the fleet's prompt with it) |
| 6 | PR #59 Q1 (039.3): the stalled-page half of the two-arm guarantee depends on each bridge running `--watchdog-ms 450`, which Simulo cannot check without a protocol change. Is the flag plus the panel's warning enough? | "Have the bridge report its dead-man setting, and have the two-arm panel refuse to start above 450 ms." | Each bridge reports its dead-man setting. This is a wire-protocol change, which spec 3 would otherwise stop on; Connor approved it here. Spec 9 (E2): "Protocol changes bump the protocol version." The two-arm panel refuses to start when any arm's bridge reports more than 450 ms. The bridge's default stays 700 ms, and a single arm is unaffected. **Reading:** "refuse to start" covers every action that would power an arm of the group: go-to-start, an arm's own mirror start, Mirror all and Torque on. A bridge that reports no setting (an older protocol) is refused too. The public bridge repo picks the change up at robot-sim's next snapshot; the agent does not run snapshots. | two-arm |
| 7 | PR #59 Q3: the single-robot Torque on writes the pose once and sends `set_torque(true)`. The bridge's dead-man then trips about 0.7–0.85 s later; with no live reading, the arm is powered with its dead-man never armed. | "Both: refuse Torque on until there's a live reading, then keep resending as groups do." | The single-robot Torque on is refused, with nothing sent, until a live reading exists. With one, it holds the pose and re-sends it as a group arm's hold does (039.12), so the dead-man stays armed and fed. A single-robot behaviour change, approved here. | single-arm |
| 8 | PR #59 Q4 (039.8): after a killed bridge that arm may still be powered, and Disconnect releases the group latch with nothing asking the operator to confirm. | "Yes." | After a lost connection, Disconnect releases the group latch only after an explicit "its power switch is off" acknowledgement in the banner. | two-arm |
| 9 | PR #59 Q5: the single-robot panel offers Re-calibrate while the arm mirrors, and Finish swaps the calibration under the running mirror; a group refuses Finish while an arm mirrors or ramps (039.11). | "Yes." | The single-robot path refuses the calibration wizard's Finish while the arm mirrors or ramps, as a group does. A single-robot behaviour change, approved here. | single-arm |
| 10 | PR #59 Q6: the single-robot double start: a second Mirror to real (or Proceed) during go-to-start runs a second `startMirror`. Refuse it in the store, or disable the button? | "Refuse in the store." | The single-robot store refuses a second start while one is in go-to-start, as 039.13 does for a group. A single-robot behaviour change, approved here. | single-arm |
| 11 | PR #59 Q7: is a pulled USB cable the spec's "disconnect"? Its three cases: the arm is sent targets (the other arm stops); the arm is idle (nothing stops the other arm; 039.15); an arm whose Torque on fails partway and whose estop then fails too (no group fault, and the arm may be partly powered). Plus the known display issue: a trip or Disconnect while `set_torque(true)` is in flight can leave the panel showing torque on while the arm is off. | "Stop the other arm in the third case only. The torque display issue: fix it, low priority." | **Reading: "the third case" is the third case of PR #59's question**, the arm whose Torque on fails partway and whose estop then fails too. The change is the narrower latch PR #59 offered: a group fault when `set_torque(true)` went out and the estop after it failed, so the other arm stops. "Only" keeps the idle case as it is: 039.15 stands, a pulled cable on an idle arm stops nothing, and option (b), any failed or unanswered poll as a group fault, is not taken. The orchestrator's one-line list gave three *options* for this question, and the third of those was option (b). This reading takes "case" and "only" as pointing at PR #59's cases. Option (b) is the more conservative of the two for safety, so **the two-arm item confirms this reading with Connor before it builds the latch**; if he meant option (b), it builds that instead. *(Changed 7 Dec 2026: at PR #38's merge the orchestrator ruled that Connor's words repeat, verbatim, the default the list gave for question 11, whose third case is this one, so the two-arm item built the narrower latch without asking again: robot-sim PR #65, decision 039.18 (d).)* **Reading:** PR #59 named the cost of the narrower latch: it reverses round 6's own test of 039.14 ("… no fault"). His answer is read as approving that one test's expectation changing, as for answer 4. The display issue is fixed at low priority, a single-robot display change approved here. | two-arm (the latch); single-arm (the display) |

### Answers 12–17: decision 031's six questions (the cloth gripper)

| # | Decision 031's question | His answer | What changes | Where implemented |
| --- | --- | --- | --- | --- |
| 12 | Q1, C5's basis: CAD solid mass (+19.4%, PASS) or printed mass (+65% on a 4-wall, 20%-infill estimate, FAIL)? | "Printed basis; accept the overrun, since the wrist only goes from 0.111 to 0.116 of stall. Weigh the printed jaw on the bench." | C5 is read on the printed basis. This gripper fails it as written: 110.19 g against 66.62 g on the print estimate, +65.4% against a +20% bar. Connor accepts the overrun for this gripper on the wrist's static gravity load, 0.111 → 0.116 of stall (decision 031, C5 wrist row). No lighter rack design is made, and no print file changes. **Reading:** the arm models keep the solid-basis inertials, the heavier bound (decision 031, C8); no print-estimate variant is added. The refit uses the jaw's weighed mass. | The bench (hardware phase): weigh one printed gripper's new parts with their screws and nuts, the servo excluded. Compare with decision 031's print estimate (110.19 g) and its solid mass (136.28 g). [`03-calibrate.md`](../hardware/03-calibrate.md) step 6, `hardware/gripper/README.md` (bench list) and [`01-build.md`](../hardware/01-build.md) section 2 |
| 13 | Q2: may Phase C/D use the slide (prismatic) gripper, and check it in Simulo? Its armature: 0.1 kg (what Simulo applies) or a per-joint key? | "Use the slide in Phase C, Phase D and Simulo. Keep 0.1 kg and limit closing to the servo's no-load speed." | The cloth arms keep the slide, with armature 0.1 kg and friction loss 0.1 N. No per-joint key is added. Closing is limited to the gripper servo's no-load speed on the 12.5 mm pinion: 59 mm/s, 0.81 s from open to the pads touching (STS3215 0.222 s per 60°, `models/servos.json`; decision 031). **Reading:** his words limit closing; this record holds every commanded jaw motion to the same speed, opening (the release ramp) included. That goes beyond his words, on the conservative side, and is what the executor already does. *Added 7 Dec 2026, **Reading** (made in his place in decision [048](048-executor-pinch-rule.md); the orchestrator told him on 7 Dec): the limit holds the jaw's command, not its motion. In the native exercise the command never exceeds 58.9 mm/s, while the slide's executed speed peaks at 82.7 mm/s in the close and 74.7 mm/s in the carry: the sim's position servo on the slide has no velocity limit.* The floating grippers have no slide (spec 6's kinematic jaws) and are unaffected. | **Already met** by the full-arm executor's close and release ramps (decision 045: `training/executor/motion.py`'s `grip_speed_m_s`, pinned by `tests/test_executor_motion.py::test_jaw_ramp_speed_is_the_gripper_servos_no_load_speed_on_the_pinion`). The next executor item holds every segment that moves the jaw to the cap, under test. Gate C's grasps use the same cap. **Not assigned yet:** a check of the slide in Simulo, in robot-sim: the cloth arms' prismatic gripper under the profile's v2 keys, in the loader, the hardware panel, the wizard's zero capture and the bridge's tick conversion. Until it runs, no Simulo result uses the cloth arms |
| 14 | Q3, R4's durometer: printed TPU 95A instead of 30–50A. Accept for the first print, with a bonded 40A silicone pad as the bench alternative? | "Accept 95A for the first print, as long as Gate C's sim uses the printed pad's friction. Design and price the silicone pad before the hardware phase." | R4's durometer deviation is accepted for the first print (`lower_pad.stl` and `upper_pad.stl` as they are). Gate C's sim runs with the printed TPU 95A pads' friction. **Reading:** that is the friction of the pad geoms against the cloth. No fetched source gives the friction of TPU or silicone on cotton (decision 031, C3), so the Gate C item uses a cited, labelled prior, UNVERIFIED until the bench measures µ on the calibration shirt. The silicone pad is designed and priced at fetched prices before the hardware phase. That includes the lower finger, whose pad sits in a dovetail and for which decision 031 drew no silicone geometry ([`01-build.md`](../hardware/01-build.md), section 1). Nothing is bought. | The Gate C sim item (the friction); a design item for the silicone pad (not yet assigned) |
| 15 and 17 | Q4: above 4.8 mm between the pads, the grip flexure stops and the servo loop sets the force, up to 141 N; the lower z-blades buckle at 16.2 N with the force at the tips. A bundle-dependent close, a lower torque limit, or a stiffer flexure? Q6: keep the 1.0 mm lower z-blades (0.92 of their Euler load at 15 N at the tips) and test on the bench, take 1.2 mm (6 of 34 C2 presses stop short of 3 mm), or redesign? | "Keep the 1.0 mm blades and lower the gripper servo's torque limit so tip force tops out near 10 N. That puts the blade near 0.6 of buckling and also caps thick bundles. Only if Gate C's sim grasps hold at that force; otherwise report back." | The lower z-blades stay 1.0 mm (`lower_finger.stl` unchanged). The gripper servo's torque limit is lowered so that the grip force tops out near 10 N. This is **conditional**: only if Gate C's sim grasps hold at that force. If they do not, the item reports back to Connor and the limit is not set. Arithmetic on decision 031's numbers, not a measurement, for the Gate C item to set and test:<br>• on the 12.5 mm pinion, 10 N is about 0.125 N·m at the servo before friction: 0.042 of the STS3215's 2.942 N·m stall and 0.071 of the variant's 1.765 N·m cap.<br>• The more compressed lower blade's load scales with the force: about 0.62 of its Euler load at 10 N with the force at the tips (10 / 16.2 N; decision 031 gives 0.92 at 15 N), and about 0.51 at the pad's centroid (10 / 19.7 N). This matches his "near 0.6".<br>• The grip flexure gives 1.68 N/mm × (4 mm + bundle), so 10 N is reached at a bundle of about 1.95 mm. Two layers of the 0.919 mm training cloth (1.84 mm) close at about 9.8 N. From three layers up, the servo holds at its limit instead of the flexure's force: the hem corners' four layers would get about 10 N instead of 12.9 N.<br>The empty grip, 6.7 N, is unchanged, and C4's 5–15 N range still holds. How the real servo's limit is set (a per-servo register, or a per-joint cap in the bridge) is UNVERIFIED. A lower limit is stricter than the bridge's 0.6 cap, which RULES allow. | The Gate C sim item. Two points his words do not settle are listed under "Gate C's open points" below |
| 16 | Q5: gate Gate C's 500 grasps with spec 6's miss and slip randomization off (it caps capture at one minus the miss rate), reporting them with it on? | "Agreed: gate with the randomization off and report both." | Nothing: this is the written protocol (decision 031, Gate C protocol, "How a grasp is simulated"; [experiments](../paper/experiments.md), Gate C). The choice, made in his place on 4 Dec, is now his. | The Gate C sim item, as written |

**Gate C's open points (answers 14–17; not settled by his words, so not read here).** The Gate C sim item settles both before any Gate C run, the second with Connor:

- **(i) How Gate C's sim grasps "hold at that force".** Decision 031's protocol catches vertices by the jaw's geometry (the attachment model, decision 028), "not by friction between the pads and the cloth", and leaves "the physical grip (pad friction, slip under load)" to the bench. As written, a simulated grasp holds whatever the pads' friction and the grip force are. Answers 14 and 15/17 bring both into Gate C's sim. The item writes, before its first run, how the simulated grasp depends on them. One option is an attachment that lets go when the load it carries exceeds the pads' friction times the grip force on both faces. The item records that as a change to the Gate C protocol under these answers, dated. Separately, the protocol's approach assumes that the finger geoms collide with the cloth, while the full-arm executor's arms never collide with it (decision 045, option 1.2; recorded as a conflict, not decided, in decision 045's addendum, point 6); the item reconciles the two before its run.
- **(ii) Gate C's servo-load row and the lowered limit.** The row fails a step at which the gripper "sits at its force cap". With the limit lowered for about 10 N, the gripper holds any bundle over about 1.95 mm at its limit by design ("also caps thick bundles"). Read as written, every such hold, every hem-corner grasp among them, would fail the row. One reading: for the gripper, (b)'s cap is the variant's 1.765 N·m cap, not the lowered limit; a hold at the lowered limit is reported (its steps and bundle), not failed; (a) and (c) stay. **This is a question for Connor**, not adopted here. The Gate C item asks before it scores the servo-load row with the lowered limit.
  - *Answered by Connor at about 12:40 on 7 Dec 2026 (his answer B, from the orchestrator's verbatim copy; recorded here on 8 Dec 2026 in PR #41's review, since no record had it):* "(a). For the gripper, the force cap is the servo's own (1.765 N·m). Holds at the lowered limit don't fail the row; report how many steps and at what bundle thickness." His "(a)" picks an option of the orchestrator's question, whose text is not in the repo (not the row's criterion (a)); his words spell it out, and they match the reading above for the row's (b): the gripper's cap is the variant's 1.765 N·m, and a hold at the lowered limit is reported (how many steps, at what bundle thickness), not failed. His words do not name the row's (a) or (c). Whether "don't fail the row" also covers a hold that (c) would fail (past the grip flexure's stop) is not read here: the Gate C item reads it, records it, and applies the answer to the servo-load row's protocol ([experiments](../paper/experiments.md), decision 031) before it scores the row. Nothing there is changed by this record.

### Answer 18: the camera platform's parts (decision 032)

**The question.** Decision [032](032-camera-platform.md)'s BOM (CAD 281.50 at the prices fetched on 4 Dec, five rows on sale until 10 Dec; CAD 311.40 at regular prices; the steel balls, clamps and glue unpriced) waits for his approval (spec 7).

**His answer.** "Don't buy anything, but I am willing to spend that additional money on the platform parts or build my own for a lesser price that matches the specs. So continue using it in sim"

**What it changes.**
- Nothing is bought now. The agent never buys, in any case.
- Connor may later buy decision 032's parts or build his own stand. **Reading:** "that additional money" is the difference after the sale ends, CAD 29.90 on the priced rows.
- His own stand is allowed if it costs less and meets the requirements. These are listed, each with its source, in [`01-build.md`](../hardware/01-build.md) section 3, "Building your own stand": the camera pose and its tolerance, clearance, sway (H1, H3), re-mount repeatability (H2), drift (H7), clamping or ballast, the cable, and no actuator.
- The designed stand stays the sim's model: decision 008's pose and reserved volume, and decision 032's stand boxes for the clearance checks.
- A substitute whose geometry differs from that model is measured, and the sim model refit, before any result rests on it: the clearance checks re-run on its boxes, the camera's coverage re-checked if anything of it is near the view, and the camera pose taken from E3's calibration as for any stand.

**Noticed here (arithmetic on two records, not a run; it bears on any stand).**
- Decision 032 cleared its stand against the stock jaws' guaranteed envelope (606.4 mm from each pan axis, 696.6 mm high). The closest are the front base gussets, at least 665.5 mm from the left pan axis (636.4 mm plus 29.1 mm).
- Decision 045 computed the cloth arm's envelope with the same method: 0.661 m and 0.752 m.
- Against that envelope plus decision 008's 30 mm margin (691 mm), those gussets are about 25.5 mm inside the margin, though 4.5 mm outside the bound itself. Decision 008's footprint column was sized for the stock jaws with 3.8 / 4.3 mm to spare (decision 032), so about 0.640 m from the pan axes: inside the cloth arm's radius bound.
- The clearance re-run with the cloth jaws has been open since decision 031 ([`01-build.md`](../hardware/01-build.md), section 3; the kit's index). It decides; this note does not.

### Answer 19: the work surface (decision 034)

**The question.** E1's real plane bar (≤ 2 mm RMS on the empty table) depends on the table's texture. In decision [034](034-depth-pipeline.md)'s sim pre-checks (run `20261204-095418-E-depth-eval`), nearly plain tables are SGBM's weak case: 5 of 9 meet the plane bar over the fold region, the worst at 12.72 mm, against 18 of 22 wood-like grain tables and 18 of 19 speckle tables.

**His answer (the follow-up).** "I believe it's plain. The table is a smooth wood"

**What it changes.** Nothing in the design phase.
- It is recorded in Measure ([`02-measure.md`](../hardware/02-measure.md), step 5) next to the `empty-surface` capture. E1's real empty-table captures decide.
- If they miss E1's bars, there are two options, decided with Connor then:
  - spec 9's fallback, the ZED SDK on the NVIDIA Linux laptop;
  - a textured cover on the table whose appearance lies inside the randomization's table range (decision 034: speckle at contrast 0.15–0.6, or wood-like grain at 0.1–0.4). Step 4's friction angle would then be measured on the cover.
- The depth pipeline stays frozen (decision 034; RULES). How the real table looks to the camera is his belief, not a capture: UNVERIFIED.

### Answer 20: spec section 4's pipeline diagram

**The question.** Spec section 4's diagram was lost when the spec was exported; the spec shows a placeholder, "[embedded content: pipeline · sim training to the two-arm real loop]".

**His answer.** "The original is attached (pipeline-diagram.svg). Update its two stale labels." The file arrived with the follow-up ("Done, the diagram is there").

**What it changes.**
- SPEC section 4 shows the file he supplied as the original, unchanged: [`docs/pipeline-diagram.svg`](../pipeline-diagram.svg), 14,368 bytes, sha256 `c034d39f…53049c5` (in full in the header above). A dated note marks it restored on 7 Dec 2026.
- The paper's section 3 cites an updated copy, [`docs/paper/pipeline-diagram.svg`](../paper/pipeline-diagram.svg). It differs from the original in two text nodes only:
  - "flex or XPBD shirt" → **"MuJoCo flex shirt"** (Training cloth, Phase B). The training cloth is MuJoCo flex `emp256_m0.5_2k_mu_mem256` (decisions 036 and 037), and the XPBD work stopped (decision 030).
  - "privileged keypoints" → **"privileged cloth mesh"** (Expert + DAgger, Phase D). The expert reads the whole cloth mesh (decision 042, option 6, accepted in answer 3).
- **Reading:** he did not name the two labels. The orchestrator read them as these two, and this record checked every other label against the records on `main`; they agree. One label may become stale: "Simulo: policy and executor". Open PR #36 (decision 046, not on `main`) runs the policy and decision 045's executor in Python, with a native twin and robot-sim's fleet code for the mirror. If it merges, that box describes spec 8 and 9's plan rather than the built loop. It is not changed here: decision 046 is not on `main`, and he named two labels. *(8 Dec 2026: this bullet was written before PR #36 merged on 7 Dec as `515981d`; decision 046 is on `main` now. The next bullet has the check made since.)*
- *Checked 7–8 Dec 2026 (branch `records/dec7-followups`, PR #41): "Simulo: policy and executor" stays as supplied.* The orchestrator's brief for that item asked whether the label is stale against spec 8, reading the executor as Python in bimanual-fold, and to fix it if so. Against the spec it is not stale, because the spec plans the executor in Simulo as well as headless:
  - spec 5.6: "It must run headless and in Simulo: one implementation, or two with a parity test" (decision 023's TypeScript kinematics twin with its parity gate, and decision 024's planning request in Simulo, are that groundwork);
  - spec 9: Simulo drives both arms "with no change to the policy or the executor"; E4: "The executor is unchanged: the sim arms follow commands as a twin"; and section 4: "Simulo is the hub".

  What differs is today's code. Decision 045's full-arm executor runs only in Python, headless and in decision 046's real loop on mock arms, with a native twin. Decision 046 rejects Simulo's worker as the twin only "for now" (its option 2.2), and its reversal list says the loop would then run in Simulo itself, "as spec 9 E4 describes". So "executor in Python" describes the code as it stands, not the spec's plan, and the diagram shows the plan (the paper's caption: "The real-robot half is the plan").
  - *Corrected 8 Dec 2026 in PR #41's review:* the PR's first version changed the paper copy's label to "Policy in Simulo, executor in Python", reading the executor as Python only and saying no record put it in Simulo. That was wrong against the records above. The copy is restored to its bytes at `3e51be7` (14,368 bytes, sha256 `c7714d44d27319b26d4e77131ed5f61eb38351e60745b640bb7fe56e69cc4538`), so it again differs from the original in his two text nodes only; nothing of the change reached `main`.
  - **Left to Connor:** whether the paper's Figure 1 should instead show where today's code runs. Not asked here: the label is his, and it agrees with the spec.
- Both files render: macOS Quick Look (`qlmanage -t`) gives 1520-px PNGs with every label inside its box; the PNGs are not committed.
- The original carries an embedded C2PA metadata block, which the copy keeps byte for byte. That block's content hash therefore describes the original file, not the edited copy, and a C2PA-aware viewer may show the copy as modified (said in the copy's `media/manifest.csv` row).
- **Who made the file is not recorded here.** The same C2PA block names the claim generator "Anthropic Files" and says "Claude provided this file at the request of a user and may have created or modified the file contents" (origin confidence "unknown"). So these records say Connor *supplied* the diagram and called it the original; they do not say who drew it. *(Corrected 7 Dec in review: the first version of this PR said "drawn by Connor" in the manifest and "as he drew them" in the spec.)*
- Both have rows in `media/manifest.csv`.

## Options

Each question's options are in the record it comes from (cited per answer above); his choice is quoted with each. Where he answered "Yes" the change is the one the question described.

## Evidence

The records cited per answer, read on `main` at `95c50d8` and re-read at `5869b87` after PR #37 merged (decision 045's self-collision addendum; it changes none of the answers' records), and robot-sim PR #59's body for its questions (read only). No run was made, and no recorded number changes. The arithmetic under answers 15/17 and 18 is labelled as such. It uses decisions 031, 032 and 045's numbers and is for the implementing items to check.

## Decision

Connor's answers 2–20 of 7 Dec 2026 are recorded as above, and the dated spec amendments are in `docs/SPEC.md`'s Amendments block:
- S3's pinch exception;
- the expert's whole-mesh reading and the hidden-pick report;
- the bridge's dead-man report and the two-arm panel's 450 ms refusal;
- the gripper's C5 basis, slide, pads and torque limit;
- Gate C's grasps gated with the randomization off;
- section 4's restored diagram.

The readings made in his place are marked **Reading**. Two points go to him: Gate C's open point (ii), and the reading of "the third case" (the two-arm item confirms it before it builds the latch). *Both settled later on 7 Dec 2026 (dated 8 Dec in PR #41): the orchestrator ruled at PR #38's merge that the reading of "the third case" stands, and robot-sim PR #65 built the latch without asking Connor again (decision 039.18 (d)); Connor answered Gate C's open point (ii) at about 12:40 (his answer B, quoted under the open points above).* Gate C's open point (i) is the Gate C item's to set and record before its first run. Decisions 031, 039, 042 and 045 point here.

## What comes next (not built here)

| Item | Answers | What | Status |
| --- | --- | --- | --- |
| Executor (`training/executor`) | 2, 13 | The pinch rule as measured above: the plan check by segment and the runtime events and measurements, test-first. Lift-off bounded by the carry's first 5 mm of horizontal motion (the plan check and the runtime test). Every jaw-moving segment held to the no-load speed, under test. The exercise re-run. Needed before any S3 or gate report (decision 045's self-collision check, its other bar, landed with the addendum). | not started *(built 7 Dec: [decision 048](048-executor-pinch-rule.md), with Connor's answer A on the 5 mm)* |
| Gate C's sim checks (`hardware/gripper`, Phase C) | 14, 15/17, 16 | The printed pad's friction (a labelled prior). The lowered torque limit. Open points (i) and (ii) settled first, (ii) with Connor. *((ii) answered by Connor on 7 Dec, his answer B, under the open points; the item applies it to the row's protocol.)* The 500 grasps gated with the randomization off and reported with it on; the tilted pinch; the servo-load row. **If the grasps do not hold at about 10 N: stop and report to Connor**, and the limit is not set. | not started |
| Expert v2 (`training/expert`) | 3 (and decision 043) | The hidden-pick rate (test and report); decision 043's stretch flag, exclusion and 1% stop; a full-arm planner within each arm's reach (decision 045). | not started |
| robot-sim: two-arm item | 4, 6, 8, 11 (latch) | As in the table above; a protocol version bump for answer 6. Answer 11's reading confirmed with Connor before the latch is built. | not started *(done 7 Dec: robot-sim [PR #65](https://github.com/Gaelium/robot-sim/pull/65), merge `bb6124e`, decision 039.18. Protocol v4 with the client's minimum kept at 3. Answer 11's reading stood by the orchestrator's ruling at PR #38's merge, not asked again. Open from its review: question (G) in decision 039)* |
| robot-sim: single-arm item | 5, 7, 9, 10, 11 (display) | As in the table above; each a single-robot behaviour change Connor approved. | not started *(done 7 Dec: robot-sim [PR #66](https://github.com/Gaelium/robot-sim/pull/66), merge `170a21a`, decision 039.19, with PR #65's review follow-ups. Open: question (H) in decision 039, and PR #66's review follow-ups)* |
| Silicone pad | 14 | Designed for both fingers, with fetched prices, before the hardware phase; nothing bought. | not started |
| The slide in Simulo (robot-sim) | 13 | As under answer 13. *Added 7 Dec 2026 (PR #39's merge note): it should also report the executed slide speed against the cap. In the native exercise the command is held to 58.9 mm/s, and the executed speed peaks at 82.7 mm/s in the close and 74.7 mm/s in the carry (decision 048, which reads answer 13 as limiting the command).* | not assigned |
| Hardware phase | 12, 18, 19 | Weigh the printed jaw; any substitute stand measured against "Building your own stand"; the empty-surface captures decide E1 on his table. | waits for the hardware phase |

## What would reverse it

- **Connor**, on any answer or on any reading marked here. In particular:
  - "the third case" of answer 11, if he meant option (b);
  - which geoms are "the tips";
  - where "carrying" starts (lift-off before the carry's first 5 mm of horizontal motion);
  - that opening is held to the same speed as closing (answer 13);
  - the reading of "refuse to start".
- **Gate C's sim grasps not holding at about 10 N** (his own condition): the limit is not set, and the item reports back to him.
- **E1's real captures on his table missing E1's bars:** the ZED SDK fallback or a textured cover, chosen with him.
- **A substitute stand** whose measured geometry differs from the sim model: the sim model is refit and the clearance checks re-run before any result rests on it.
- **The cloth jaws' clearance re-run** (open since decision 031) failing for decision 032's stand: the stand moves, as decision 032 says.
