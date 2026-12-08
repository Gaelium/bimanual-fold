# 039 — Two arms in the real-robot stack (E2): one bridge per arm, a fault on either stops both; the E-STOP fixes of robot-sim PRs #62 and #64; Connor's 7 Dec answers built (PRs #65 and #66)

- **Date:** 2026-12-05 (robot-sim PR #59 merged); follow-ups 2026-12-06 (PRs #62 and #64); recorded here 2026-12-07; follow-ups 3 and 4 2026-12-07 (PRs #65 and #66), recorded here the same day
- **Phase:** E (spec 9, E2: the two-arm real-robot stack)
- **Status:** **Accepted in robot-sim, where it is recorded first:** the body of robot-sim PR #59 ("Decision 039: E2 transport and fault propagation", items 039.1–039.16), the bodies of PRs #62 and #64, and `packages/robot-sim-bridge/docs/two-arms.md`. This file is bimanual-fold's record of it; it decides nothing new. Two questions for Connor were open (Q-E1, Q-E2). **Answered 7 Dec 2026, with PR #59's questions 1 and 3–7:** [decision 047](047-connor-answers-7dec.md), answers 4–11. Nothing changes in robot-sim by that record: a two-arm item, then a single-arm item, build the answers test-first. **Built the same day:** the two-arm item is robot-sim PR #65 (039.18, follow-up 3) and the single-arm item PR #66 (039.19, follow-up 4), both merged into `feat/bimanual-fold`. The questions open now are listed under "Open questions for Connor".
- **Made in Connor's place:** yes, for every robot-sim decision in 039.1–039.17, **except** the single-arm E-STOP fix of PR #62, which Connor approved on 5 Dec 2026: "2. Yes. Fix the E-STOP bug with the new test and record the behavior change." (his answer to PR #59's Question 2, quoted in PR #62's body; decision [037](037-connor-answers-fold-rate.md), answer 2). Decision 039.15 (an idle arm's failed bus is documented, not a group fault) is marked made in his place in PR #59 itself. **039.18 and 039.19** build Connor's own answers of 7 Dec (decision 047: answers 4, 6, 8 and 11's latch in PR #65; answers 5, 7, 9, 10 and 11's display fix in PR #66). PR #66's changes to single-robot behaviour are approved by those answers. The readings each PR made within his answers, and the orchestrator's rulings on PR #65's questions, are made in his place; each is listed in its section below.
- **Commits / runs** (robot-sim `feat/bimanual-fold`, each PR merged with a merge commit):
  - [robot-sim PR #59](https://github.com/Gaelium/robot-sim/pull/59), E2 two arms: merge commit `563ed53`, head `0d27555`.
  - [robot-sim PR #62](https://github.com/Gaelium/robot-sim/pull/62), the single-arm E-STOP fix: merge commit `a506356`, head `d1f8609`.
  - [robot-sim PR #64](https://github.com/Gaelium/robot-sim/pull/64), 039.17, a stop during a group go-to-start's pose read: merge commit `e35827b`, head `877b61a` (code at `5f399d0`; `877b61a` changes one docs paragraph: three sentences on the 700 ms drill re-run, added to a paragraph of `packages/robot-sim-bridge/docs/two-arms.md`, lines 380–386 at `877b61a`. *Corrected 7 Dec 2026 after PR #34's post-approval review; this line said "one docs sentence".*)
  - [robot-sim PR #65](https://github.com/Gaelium/robot-sim/pull/65), 039.18, the two-arm item of decision 047: merge commit `bb6124e`, head `e394407` (code at `5da2cf1`; `c3f9502` and `e394407` change only `packages/robot-sim-bridge/docs/two-arms.md`).
  - [robot-sim PR #66](https://github.com/Gaelium/robot-sim/pull/66), 039.19, the single-arm item of decision 047 and PR #65's review follow-ups: merge commit `170a21a`, head `9c19b8a` (one review round, at `6fab311`).
  - Two-arm drill runs at the 700 ms default (Simulo's stores, fleet and bridge transport against two `python -m bridge --mock` processes): `20261205-220457-E2-two-arm-drill-700` at robot-sim `4be9ada` (PR #59's review round 7) and `20261206-184028-E2-two-arm-drill-700` at robot-sim `5f399d0` (PR #64). They are recorded in those PRs' bodies and in `two-arms.md`, not in this repo's `experiments/registry.jsonl`: the first was never registered here, so neither is (no registry line, no run tag). The same holds for the drills of PRs #65 and #66 (039.18, 039.19).
  - `robot_sim.lock.json` is not moved by this record. Every result in this repo pins its own robot-sim commit.

## Context

Spec 9's E2: two arms in Simulo's real-robot stack, each with its own bridge and bus, and a fault on either arm (thermal, overload, the dead-man, a disconnect) torques off both within 700 ms. Before PR #59 the real-robot stack drove one arm. The work is robot-sim's (spec 3: the two-arm real-robot stack is a general Simulo capability), so its decisions are recorded in robot-sim's PR bodies and module docs. bimanual-fold cites decision 039 (`docs/hardware/README.md`, decision 037) but had no file or index row for it until this record.

## Options, evidence and decision

This record follows robot-sim's layout, not the template's headings (added 7 Dec 2026, after this PR's review):
- **039.1–039.16:** each item's options, decision and reasons are in robot-sim PR #59's body, section "Decision 039: E2 transport and fault propagation"; its evidence is that body's "Tests" section. The summary below repeats the decisions, not the evidence.
- **PR #62's single-arm fix:** its options and decisions are PR #62's section "Decisions (mine, within Connor's approved fix; recorded here)", and its evidence its "Tests" section, summarised below.
- **039.17:** its options, evidence and decision are inline in its section below.
- **039.18 and 039.19** (added 7 Dec 2026): their options, the decisions made within Connor's answers, and their evidence are robot-sim PR #65's and PR #66's bodies ("Decisions made in my place" / "Decisions", "Tests"); the sections below summarise them.

## Summary of 039 (robot-sim PR #59)

The full list, with options and what would reverse each, is in PR #59's body. In short:
- **Transport (039.1).** Two bridge processes, one per arm (`--ws-port 8765` and `8766`). The wire protocol is unchanged. Two arms on Direct USB (WebSerial) are refused, because their watchdogs would live in the browser tab.
- **Fault propagation (039.2).** With the page alive, the faulted arm's bridge cuts its own torque and the page relays an `estop` to every other arm (`ArmGroup`, which latches the first fault). With the page stalled, every target stream stops, so each healthy arm stops on its own bridge's dead-man.
- **The 450 ms flag (039.3).** Each bridge of a two-arm rig runs `--watchdog-ms 450`, stricter than the 700 ms default, so a stalled page still stops both arms within the bound. Simulo cannot check the flag without a protocol change; the panel warns. The bridge's safety defaults (torque cap 0.6, dead-man 700 ms, slew limits) are unchanged.
- **In a group (039.4–039.16):** a failed or unanswered target write is a fault; a stream watch keeps every gap between targets under 300 ms; no `set_torque(true)` goes out after a stop; the latch holds until each tripped arm is connected again or disconnected; an arm tab's Stop mirroring torques that arm off; an arm is powered only under the stream watch; one go-to-start at a time per arm; a rejected Torque on is followed by an `estop`; the watch drains after a stop until its torque-off or `estop` is answered.
- **Single-robot behaviour** was left as it was by PR #59. The single-arm E-STOP race its review found (its Question 2) was fixed by PR #62, below.

## 039's follow-up 1: the single-arm E-STOP fix (robot-sim PR #62), a single-robot behaviour change Connor approved

PR #59's review found a pre-existing single-robot race (its Question 2): an E-STOP pressed while go-to-start's first write was out was followed by `set_torque(true)`, and the mirror then started. The bridge accepts `set_torque(true)` after a page `estop`, and the mirror re-arms its dead-man, so the arm ran powered after the E-STOP. The fix changes single-robot behaviour, which spec 3's working rules hold fixed ("Single-robot behaviour does not change"), so it waited for Connor. He approved it on 5 Dec 2026 (his words above).

- **The change.** A single robot's go-to-start counts stops (an E-STOP, a Torque off or a Stop) from before its pose read, and a start that a stop overtook returns before the far-from-sim prompt, the seed write and `set_torque(true)`. Torque on checks for a stop after its hold-the-pose write and again after `set_torque(true)`; an E-STOP or a Torque off that landed while `set_torque(true)` was out is followed by one more `estop`, and the panel shows torque off with "Torque not enabled: the arm was stopped while it was being enabled." A Stop (Stop mirroring) gets its own counter: one pressed before `set_torque(true)` went out keeps the arm off; one pressed after it leaves torque on, as a Stop while mirroring does, and the bridge's dead-man trips about 700 ms after the seed write (PR #62's decision 1). The exact bus sequences before (`563ed53`) and after are a 17-row table in PR #62's body.
- **Side effects, in the safe direction** (PR #62's decision 4): a bridge trip or a disconnect during go-to-start also ends it before `set_torque(true)`.
- **Tests.** 23 new store tests: 18 reproduce the race and its variants and fail on `563ed53`'s store; 5 guard behaviour that does not change. Full suite at `d1f8609`: 207 files, 2379 passed, 6 expected-fail, 0 skipped (PR #59's 2356 + 23). These are PR #62's own test outputs.
- **Known and not changed** (PR #62 and PR #64's addendum): a safety trip, or a *Disconnect*, while `set_torque(true)` is out leaves the panel showing torque on while the arm is off (a display error in the safe direction); a single robot's second Mirror to real during go-to-start (PR #59's Question 6). *7 Dec 2026: both changed by robot-sim PR #66 (039.19), under Connor's answers 11 (the display) and 10 (refused in the store).*

## 039's follow-up 2: 039.17 (robot-sim PR #64), a stop during a group go-to-start's pose read stops it

Found by the review of robot-sim PR #62 (a probe on `realRobotFleet.test.ts`'s fake client). An arm of a group checked for a stop only before go-to-start's pose read (the group latch) and counted stops only from after it. An E-STOP (an arm's own or E-STOP all) does not latch, by 039's design. So an E-STOP, a Torque off or a Stop pressed while that read was out was followed by the seed write, `set_torque(true)` and the mirror. The probe logged `read estop write write torque:on write …`, ending mirroring with torque on and no fleet fault. Mirror all's own far-from-sim read had the same window on every arm.

- **Decision.** An arm of a group counts stops from before its pose read, as a single robot has since robot-sim PR #62. A stop on that arm while the read is out ends its go-to-start right after the read: no far-move prompt, no write, no `set_torque(true)`, no mirror. The stops are its own or another arm's E-STOP, E-STOP all, a fault's group halt, Torque off, Stop all, a Stop of its mirror, a trip and Disconnect. Mirror all compares every arm's stop count across its far-from-sim read and ends there, quietly, before any prompt or start, if one changed. The store's new `stopCount()` serves that comparison. Single-robot behaviour is unchanged: the post-read check's expression is the same when the store has no group hooks.
- **Options.** (a) Count from before the read (chosen). (b) Latch E-STOP all, so the existing pre-read latch check sees it (rejected: it reverses 039's "no latch, torque may be re-enabled" and its tests, and does not cover Torque off or a Stop). For Mirror all's read: the store's stop count (chosen), or a fleet-side counter, which would miss an arm tab's own Torque off and Disconnect.
- **Kept.** A per-arm stop (Torque off, Disconnect) during Mirror all after its OK ends that arm's start only. The other arm finishes its go-to-start and is then torqued off by Mirror all's all-or-nothing rule. That is unchanged from 039 for a per-arm stop later in go-to-start (item 4 of 039.17 in PR #64's body). An existing test pins it: "Torque off on one arm while both reads are out (Mirror all): that arm gets nothing after it; Mirror all then stops the other, as for a Torque off later in go-to-start" (`src/store/realRobotFleet.test.ts`, line 1364 at `e35827b`). That test was itself added by PR #64, one of its 22 new fleet tests, so it has been an existing test only since #64 merged; it pins the behaviour 039 already had. Reversing item 4 would change that test's expectation, so it is a stop-and-ask item for Connor (RULES: never edit an existing test's expectations), not a change any item makes on its own. Question Q-E1 below asks it. *7 Dec 2026: no longer current. Connor answered Q-E1 (decision 047, answer 4), and robot-sim PR #65 replaced this item: a per-arm stop during Mirror all's starts now stops every other arm's start, and that test's expectation changed as 047 read answer 4 (039.18 (b)).*
- **Evidence.** 22 new fleet tests, all failing at robot-sim `7ef1a21`; 5 of them (Mirror all's own read) still fail with the store change alone. 6 new single-robot tests pin PR #62's behaviour, including three that fail if PR #62's read check moves below the far-from-sim gate: on a scratch mutant of `7ef1a21`'s store with that check moved, 3 failed and 68 passed (PR #64's body gives the same count). The before/after bus sequences are in robot-sim `packages/robot-sim-bridge/docs/two-arms.md` ("A stop during go-to-start's pose read") and in the PR body. Full suite at `5f399d0`: 210 files, 2437 passed, 6 expected-fail, 0 skipped (base 2409 + 28). The two-arm drill was re-run at the 700 ms default:
  - run `20261206-184028-E2-two-arm-drill-700`, robot-sim `5f399d0` (AC power, no sleep in its window): 242 of 242 passed, with `DRILL_ASSERT=0`, which skips only the timing bounds (the 700 ms default exceeds them with the page stalled, by design); each case still asserts that the other arm is off and which arm latched with what kind. Every measured fault latched the same kind on the same arm and stopped the other arm.
  - against PR #59's run `20261205-220457-E2-two-arm-drill-700`, robot-sim `4be9ada` (review round 7, AC power): the worst case of each fault, arm state and page state moved by −25 to +25 ms.

  None of the drill's cases presses a stop during a pose read, so the drill shows only that nothing else moved; the store and fleet tests show the new behaviour.
- **What would reverse it.** Connor wanting a per-arm stop during Mirror all's far-from-sim read to stop only that arm (the check would then compare only group-wide stops). Or Connor wanting any stop during Mirror all's go-to-start to stop every arm's start at once (a larger change to Mirror all; Q-E1). *7 Dec 2026: the second happened. Connor's answer 4 to Q-E1 (decision 047), built by robot-sim PR #65 (039.18 (b)); the pose-read check above is unchanged by it.*
- **Made in Connor's place:** the Mirror all far-from-sim read part and the per-arm-stop reading. Connor approved the single-arm fix on 5 Dec; this group fix is the reviewer's finding, assigned as a follow-up to 039.

## 039's follow-up 3: 039.18 (robot-sim PR #65), Connor's two-arm answers of 7 Dec: the dead-man report and protocol v4, a per-arm stop during Mirror all, a lost connection's latch, the narrower latch, and a reading with a missing joint

*Added 7 Dec 2026.* Robot-sim PR #65 (branch `bf/two-arm-safety`) is decision 047's two-arm item: Connor's answers 4, 6, 8 and 11 (the latch). Every behaviour change applies only to a group. A single robot keeps its store, panel and bridge behaviour, and the bridge's defaults (0.6 / 700 ms / slew) are unchanged. Its rules, with before/after bus sequences, are in robot-sim `packages/robot-sim-bridge/docs/two-arms.md`; its choices are in its body ("Decisions made in my place").

- **(a) Answer 6: the dead-man report, and protocol v4.**
  - Each bridge reports its `--watchdog-ms` as `watchdogMs` in the `bridge` block of its `auth` and `connect` answers. The field is additive.
  - The bridge's protocol goes from v3 to v4, under spec 9 (E2)'s "Protocol changes bump the protocol version" (the orchestrator's ruling on PR #65's round-1 question 2).
  - The client's minimum stays 3 (`MIN_BRIDGE_PROTOCOL_VERSION`), so a single arm with a v3 bridge pairs and behaves as before. `protocol.md` now says every protocol change bumps the version, and that only a safety-relevant misreading raises the minimum.
  - Two assertions in `bridge/tests/test_pairing.py` changed from `== 3` to `== 4`.
  - bimanual-fold's calibration capture client (`real/calibration/capture.py`, `PROTOCOL_VERSION = 3`, refusing only a lower version) accepts a v4 bridge. PR #65 read it; this record read it again (lines 57 and 96–98). Nothing here changes.
  - In a group, every action that would power an arm is refused while a connected arm's bridge reports more than 450 ms, or reports nothing (a v3 bridge). Those actions are Mirror all, an arm's Mirror to real and its Torque on. The refusal names the arm, its setting and the restart command on its own port. Nothing reaches either bus, and nothing faults. An arm that is not connected is checked once it connects.
- **(b) Answer 4: a per-arm stop during Mirror all's go-to-start.** A per-arm stop is an arm's Torque off, its tab's Stop mirroring (`stopArm`) or its Disconnect.
  - One made while Mirror all's starts are out now stops every other arm's start at once, with a torque-off as from Stop all. No other arm is then written to or powered, and an arm already powered is torqued off at once.
  - Unchanged: a per-arm stop once Mirror all has returned, and one during an arm's own Mirror to real; each stops its own arm only.
  - This replaces 039.17's item 4 (above, "Kept"). The existing test that pinned it, "Torque off on one arm while both reads are out (Mirror all)…" (line 1364 at `e35827b`), changed as decision 047 read answer 4. The right arm's log is now `read torque:off torque:off`; it was `read write write torque:on write torque:off`.
- **(c) Answer 8: releasing a lost connection's latch.** An arm whose bridge connection was lost may still be powered, since a killed bridge cuts nothing. If it is then disconnected, the group stays latched.
  - The all-arms banner names the arm and shows a button, "Its power switch is off" (`acknowledgePowerOff`). Only that button releases the latch, and only once no other arm is tripped. Until then every arm's Torque on, Mirror to real and Mirror all are refused, and the refusal names the button.
  - A Connect after that Disconnect does not release the latch. In the panel every reconnect starts with Disconnect, so a release after a lost connection always asks.
  - Each arm whose connection was lost needs its own confirmation, including an arm lost after another arm had latched the group. Re-opening the project keeps the latch the same way.
  - Unchanged: a lost arm reconnected without Disconnect (039.8; the panel does not offer this) releases the latch with no confirmation. Disconnect after any other fault also releases it with no confirmation. That includes a hung bridge and answer 11's case (d), both of which may leave an arm powered. PR #65 records both as not covered: question (G) below.
  - The confirmation is the operator's word; nothing checks the switch.
  - Changed test (the orchestrator's ruling on PR #65's round-1 question 1): "releases the latch when the operator disconnects the faulted arm after a failed reconnect…". Its last expectation was no fault after Disconnect. Now the fault stays until the acknowledgement.
- **(d) Answer 11, the third case of PR #59's Question 7: the narrower latch.**
  - In a group, consider an arm whose `set_torque(true)` went out and was rejected, and whose follow-up `estop` also failed. That arm is now marked tripped and latches a group fault of kind `command`, so every other arm stops. This covers Torque on and go-to-start's enable.
  - Still no fault in three cases: a rejected hold write (`set_torque(true)` never sent), a rejected Torque on whose `estop` is answered (039.14), and an idle arm's failed bus (039.15).
  - Changed test: round 6's "says the arm may still be powered when that estop is rejected too…". Its fault was null and is now `command` on that arm.
  - Decision 047 said the two-arm item would confirm this reading of "the third case" with Connor before building it. It did not ask him. The orchestrator ruled at PR #38's merge (7 Dec): Connor's words repeat, verbatim, the default the list gave for question 11 ("Stop the other arm in the third case only"), whose third case is this one, so the item builds the narrower latch without asking again. Option (b), any failed or unanswered poll as a group fault, would still reverse it (decision 047).
- **(e) A reading with a missing joint.** robot-sim's Feetech driver skips a servo whose read fails, and the page fills that joint with NaN.
  - An arm of a group never starts, holds, ramps or mirrors from such a reading. It refuses, sends nothing and raises no fault.
  - Torque on now names the missing joint.
  - Single-arm paths were left unchanged; PR #65's probe showed them. A single arm's Torque on sent `set_torque(true)` without a hold write, so its dead-man stayed disarmed. Connor's answer 7 covers the fix, which the single-arm item made (039.19). A mirroring arm, single or in a group, that is read without a joint goes on mirroring the sim pose: question (H) below.
- **Only the three tests named in (b), (c) and (d), and the two version assertions in (a), changed their expectations.** No other existing test, tolerance or fixture changed. Answers 4 and 11 approve one named test change each (decision 047's readings). The answer-8 test and the version assertions changed by the orchestrator's rulings on PR #65's round-1 questions, made in Connor's place, under 047's rule that any other expectation change is a stop-and-ask.
- **Made in Connor's place (PR #65's decisions 1–8; reversals in its body):**
  - "Refuse to start" covers every powering action, and a bridge that reports nothing counts as refused.
  - A client with no way to report (test doubles only; production always builds a `RealRobotClient`, which reports null when the bridge sends nothing) is not checked.
  - A per-arm stop is Torque off, `stopArm` or Disconnect. It stops the other arms with a torque-off, not an `estop`, so there is no latch.
  - The third case is any enable whose `set_torque(true)` went out, go-to-start's included. Its fault kind is `command`.
  - A missing joint is refused, not a fault.
  - Answer 8's scope is a lost connection only.
  - A Connect after the Disconnect does not release the latch.
  - Every lost arm needs its own confirmation.
  - Protocol v4 keeps the client's minimum at 3.
- **Evidence (PR #65's own outputs, read from its body).**
  - New tests: 57 TypeScript, 5 Python and 1 drill case. Test first:
    - round 1 against `e35827b`: 29 failed and 329 passed in the 19 touched TypeScript files, and the new pytest file failed 5 of 5;
    - round 2 against `68407b7`: 11 failed and 145 passed. The bridge's pytest gave 3 failed and 34 passed, one of the 3 a pre-existing failure.
  - Full `pnpm test:run` at `c3f9502` (code `2abbcc9` and `5da2cf1`): 211 files; 2494 passed, 6 expected fail, 0 skipped. The base `e35827b` had 210 files, 2437 passed and 6 expected fail; the 57 new tests make the difference.
  - Bridge pytest: 145 passed, 1 failed. The failure, `test_pairing.py::test_a_refused_origin_is_named_on_the_console`, is pre-existing: it fails the same way with `e35827b`'s `server.py`.
  - `pnpm typecheck` and `pnpm lint`: exit 0.
  - Drill at 450 ms, two v4 mock bridges reporting 450: run `20261207-152407-E2-two-arm-drill-450`, 243 of 243 passed, 1157 s, AC power. The stalled-page cases the guarantee covers peaked at 592.3 ms; 0 of 132 were over 700 ms. Round 1 at v3 was `20261207-132030-E2-two-arm-drill-450`, also 243 of 243.
  - Drill at 700 ms: run `20261207-155322-E2-two-arm-drill-700` (`DRILL_ASSERT=0`). The group refuses to start, which is the required outcome. The dead-man case passed with no target write or `set_torque(true)` on either mock, and the other 242 cases each failed at their first powering step: the same set as round 1's `20261207-135523-E2-two-arm-drill-700`. Before, PR #64's 700 ms run passed all 242 cases with both arms powered.
- **Not verified (PR #65):**
  - No hardware. The Feetech behaviour of a missing joint, and the connect-time torque-off, come from reading `feetech.py`.
  - The panel's refusal and the power-switch button were checked with fake clients in jsdom, not in a browser.
  - A refusal message stays in an arm's tab after the latch is released, until the next message (pre-existing).
  - 2 missing-joint pins were not run on `e35827b`.

## 039's follow-up 4: 039.19 (robot-sim PR #66), Connor's single-arm answers of 7 Dec and PR #65's review follow-ups: a single-robot behaviour change Connor approved

*Added 7 Dec 2026.* Robot-sim PR #66 (branch `bf/single-arm-safety`, into `feat/bimanual-fold` at `bb6124e`) is decision 047's single-arm item. It builds answers 5, 7, 9, 10 and the second part of 11 in the single-robot store (`src/store/realRobotStore.ts`), test first. It also builds PR #65's review follow-ups on the group paths, within answer 8 (`src/store/realRobotFleet.ts`). The panel changes one line (`RealRobotPanel.tsx`).

**A single-robot behaviour change, approved by Connor.** Spec 3's working rules hold single-robot behaviour fixed, so this change needed him, as PR #62's did (follow-up 1). He approved each part on 7 Dec 2026 (decision 047; his words are quoted in PR #66's body):
- answer 5, "Yes." (Q-E2);
- answer 7, "Both: refuse Torque on until there's a live reading, then keep resending as groups do.";
- answer 9, "Yes.";
- answer 10, "Refuse in the store.";
- answer 11's second part, "The torque display issue: fix it, low priority."

These answers are his approval for those changes only (decision 047). No frozen number, bridge default, wire-protocol field or `src/types/simulation.ts` changed.

- **Single robot** (rules in robot-sim `docs/sim-to-real.md`, "Connor's single-arm answers of 7 Dec 2026"):
  - **Answer 5.** An E-STOP, or a bridge safety trip, clears a far-move prompt that is showing, so no click after it can start the move. Torque off is not an E-STOP and leaves the prompt.
  - **Answer 7.** Torque on is refused, with nothing sent, until there is a reading to hold, with the group's messages.
    - The reading must include every joint; the refusal names a missing or non-finite one.
    - It must have been taken since the arm last mirrored.
    - With a reading, Torque on writes it, enables torque, and holds the pose under the group's stream watch: a re-send at least every 300 ms (250 ms on fake timers with the default motion).
    - The hold ends on Torque off, an E-STOP, a trip, Disconnect, or Mirror to real (before its seed write).
    - While mirroring, Torque on writes the mirror's streamed pose.
    - Once the hold runs, Finish re-expresses the held pose, as 039.11 does for a group.
    - Before answer 7, with no reading, or a reading with a joint missing or not finite, Torque on sent `torque:on` with no write: the arm was powered with its dead-man never armed, and the panel showed torque on (PR #66's table).
    - Before answer 7, with a live reading, it sent `write torque:on` and then nothing, so on a real bridge the 700 ms dead-man tripped about 0.7 s later (PR #66's table: a code reading of the bridge's `server.py`). With a reading from before the last mirror it wrote that stale pose.
  - **Answer 9.** The calibration wizard's Finish is refused while the arm mirrors or is in go-to-start.
  - **Answer 10.** A second Mirror to real, or Proceed, during go-to-start is refused in the store, as 039.13 does for a group.
  - **Answer 11, its second part.** A trip or Disconnect while `set_torque(true)` is out now leaves torque shown off. This is display only; the bus is unchanged. It replaces the "Known and not changed" display issue of follow-up 1.
- **Readings PR #66 made within those answers** (its "Decisions", made in Connor's place):
  - The single hold starts once `set_torque(true)` is answered (a group's starts before its hold write). This keeps PR #62's enable sequence and stop tests unchanged.
  - The single hold has no group to report to: a rejected re-send is not reported.
  - A Torque on during a mirror keeps the mirror's stream; no hold is started.
  - **Torque on during a single robot's go-to-start is refused, with nothing sent**, as a stale reading under answer 7's freshness rule (PR decision 4). Before, it wrote the reading from before the start, a snap back mid-ramp. Since the review round it has its own message: "… Mirror to real is starting on this arm (go-to-start in progress), and it turns torque on itself."
  - The live angles follow a new calibration at once on Finish, as in a group.
  - Answer 9's window starts after the far-move gate.
  - Answer 11 is display only: no extra `estop`, since the arm is already off.
  - Acknowledging an arm that owes the confirmation and is lost again is accepted. It clears the owed mark, and the new loss still holds the latch (PR decision 8).
  - The single Torque button gets the group arm's title text (PR decision 9).
  - **Finish is refused while a single robot's Torque on still awaits its hold write or `set_torque(true)`** (PR decision 10, the review's required change). At `6fab311` the hold that followed re-sent the pose taken before Finish under the new calibration: joint a's goal went from 2244 ticks to 1852 on every re-send, 392 ticks or about 0.60 rad, a jump. The refusal lifts once the enable is answered or a stop, trip, Disconnect or Mirror to real ends it. An arm of a group is not affected, because its watch starts before its hold write.
  - **A second start during go-to-start is refused before its pose read as well as after** (PR decision 11, the review's suggestion 1), so a far sim pose raises no prompt mid-ramp. This applies to a single robot and **to an arm of a group**, which shares `startMirror`. It is a small change on a group path: before, such a start read the arm and could raise the far-move prompt; no second go-to-start could run.
- **Group** (rules in robot-sim `two-arms.md`):
  - **Answer 5 in a group.** E-STOP all, any arm's E-STOP and a latching fault clear Mirror all's prompt and each arm tab's prompt. Stop all leaves them.
  - **PR #65's review follow-ups, within answer 8:**
    - An owed "Its power switch is off" now survives a second lost connection. Only `acknowledgePowerOff` clears it, or a dissolved group. Before, the reviewer's probe P1 released the latch with no confirmation through a store-level `connect()` that the panel does not offer.
    - The refusal for an arm that owes the confirmation also names an arm still tripped.
    - A dissolved group forgetting an owed confirmation, as it forgets every latch, is now listed in `two-arms.md` under "What it does not cover".
    - A comment ties the watchdog check's exemption to the client factory's type.
    - `bridgeCommand` uses the 450 ms constant.
    - The transport's non-finite case is a real one (`1e999`).
- **Existing tests changed (disclosed in the PR; no expectation changed):**
  - "estop disables torque" and "reflects a bridge safety estop" each gained one `refreshState()` before Torque on, so that their Torque on powers the arm under answer 7. The second had passed vacuously since answer 7.
  - The transport case 'not finite' was relabelled 'null'.
  - The import block gained four names.
- **Evidence (PR #66's own outputs, read from its body and its review-round comment):**
  - 48 new tests: 35 store, 10 fleet, 2 panel and 1 transport.
    - 39 fail on the base `bb6124e`.
    - The other 9 pin unchanged behaviour, guard the new hold, or test the transport's real non-finite case.
    - Of the review round's six new tests, five fail at `6fab311`; the sixth pins that a stop lifts the Finish refusal.
  - Full `pnpm test:run` at `9c19b8a`: 211 files; 2542 passed, 6 expected fail (2548), 0 skipped. The base was 2494 passed and 6 expected fail, so the difference is the 48 new tests.
  - `pnpm typecheck` and `pnpm lint` pass.
  - Drill at 450 ms at `9c19b8a`: run `20261207-203832-E2-single-arm-safety-r2-drill-450`, 243 of 243 passed, 1157 s, AC power, no sleep. It supersedes `20261207-171401-E2-single-arm-safety-drill-450`, round 0 at `6fab311`.
    - A held arm's longest gap between targets was 301.4 ms, in one of 130 held cases: 1.4 ms over the nominal 300 ms, under the 450 ms dead-man. The others were at most 261.2 ms.
    - The slowest other-arm stop with the page stalled was 584.0 ms.
    - The drill drives groups only, so it exercises the group paths this PR touched, not the single hold.
- **Not verified (PR #66):**
  - No hardware, and no real bridge for the single hold: no single-arm drill exists.
  - The 250 ms cadence is from fake timers.
  - The WebSerial order of a trip and a per-servo `set_torque` (answer 11).
  - A single robot's lost connection while held: a single robot has no lost-connection handler, so the hold's re-sends go on into the closed transport until Disconnect.
  - The panel was not opened in a browser; e2e was not run.
  - Pre-existing and unchanged: a single robot's `connect()` while already connected leaves torque shown on for the new connection, and an old hold's timer runs idle until the next stop. The panel hides Connect while connected.

## Open questions for Connor

None of these blocks any item.

**Answered.** Q-E1 and Q-E2 were open on the morning of 7 Dec 2026. Later that day Connor answered both ("4. Yes. 5. Yes."), and PR #59's questions 1 and 3–7: [decision 047](047-connor-answers-7dec.md), answers 4–11, says what each changes and the readings made in his place. *Built the same day: Q-E1 by robot-sim PR #65 (039.18 (b)), Q-E2 by PR #66 (039.19, answer 5, single and two-arm panels).* Their text is kept as asked:

- **Q-E1 (answered: decision 047, answer 4, "Yes"; built, 039.18 (b)).** With two arms, should a per-arm stop (Torque off, Stop mirroring or Disconnect) during Mirror all's go-to-start also stop the other arm before it powers on? Today the other arm gets torque on and ramps, then the all-or-nothing rule torques both off (039.17, item 4). The same stop during Mirror all's far-from-sim read starts nothing. Changing it changes the expectation of the existing test named under "Kept" above.
- **Q-E2 (answered: decision 047, answer 5, "Yes"; built, 039.19).** An E-STOP does not clear a far-move "Proceed" prompt that is already showing, so one click after an E-STOP can start the move. It predates #62 and #64. By code reading at `e35827b`: the single store's `estop()` leaves `pendingMirrorConfirm` set and the fleet's `estopAllArms()` leaves `pendingConfirm` set (only a latched fault clears the fleet's). The click after an E-STOP was not run. Fixing it changes single-robot behaviour, so it needs Connor.

PR #59's own questions 1 and 3–7 (the 450 ms flag, the single-robot Torque on, the latch after a killed bridge, single-robot calibration while mirroring, the single-robot double start, and whether a pulled USB cable is the spec's "disconnect") are in its body; this repo's records show no answer to them yet. Question 2 was answered (PR #62). *7 Dec 2026: answered, decision 047, answers 6–11; built by robot-sim PRs #65 (answers 6, 8 and 11's latch) and #66 (answers 7, 9, 10 and 11's display).*

**Open as of 7 Dec 2026, after PRs #65 and #66:**

- **(G) The power-switch acknowledgement after other faults that may leave an arm powered** (PR #65's review, suggestion 2; asked of Connor on 7 Dec 2026, no answer recorded yet). Answer 8's "Its power switch is off" is required only after a lost connection (039.18 (c)). Two other cases can also leave an arm powered: answer 11's latch (a rejected `set_torque(true)` whose `estop` failed too; its own message says "the arm may still be powered; use its power switch"), and a hung bridge, whose Disconnect leaves its `estop` unanswered. Each still releases the latch on Disconnect, or on a reconnect, with no acknowledgement. Should the acknowledgement be required there too? PR #65 names the reversal: extend `lostConnection` to those faults, test first.
- **(H) A missing joint while an arm mirrors** (PR #65's probe; PR #66's "Question for Connor", report only). Suppose a single arm, or an arm of a group, mirrors and is then read without a joint (a servo that did not answer). It goes on streaming the sim pose, with finite writes and no error; the store's live angle for that joint is NaN and the panel shows "—". Should that stop the mirror, or warn? Nothing has changed it.
- **PR #66's review follow-ups** (for a later robot-sim item; none changes a recorded result):
  - A single hold's re-sends rejected as "safety tripped" with the bridge's safety event lost. In the review's probe (scratch, at `9c19b8a`) the hold kept re-sending, the panel showed torque on and no error. Before PR #66 there was no hold, and the panel showed the same.
  - A single robot's lost connection while held has no test. A single robot has no lost-connection handler, so the re-sends go on into the closed transport until Disconnect (PR #66, "Not verified").
  - A single robot's `connect()` while already connected leaves an old hold's timer running idle until the next stop, and torque shown on for the new connection. This is pre-existing; the panel hides Connect while connected.

## Not verified

- Nothing here ran in this repo: no robot-sim test, drill or probe was re-run for this record. Every count above is the robot-sim PRs' own output, read from their bodies and from the item's draft of 039.17. *Follow-ups 3 and 4 (7 Dec 2026):* the same. The counts are read from PR #65's and PR #66's bodies and PR #66's review-round comment, and from the items' drafts. Each figure was checked against those PR texts. The review-follow-up descriptions under "Open" come from the reviewers' probes, kept in the agent's scratch, not from a run here.
- No real hardware was touched by any of the five PRs. The drills drive mock bridges, and the stores were tested with fake clients. No single-arm drill exists, so PR #66's single hold ran against fake clients only.
- Q-E2's click path is from code reading only.

## What would reverse it

- **Connor's answers** to Q-E1, Q-E2 or PR #59's open questions, each of which names the change it would need (a test written first, and for a single-robot change his approval, as for PR #62). *7 Dec 2026: all answered and built (039.18, 039.19).*
- **Connor's answer to (G) or (H)** (above): extending answer 8's acknowledgement to answer 11's latch and a hung bridge's Disconnect, or stopping (or warning) a mirror read without a joint. Either is a robot-sim item, test first; (H) on a single arm is a single-robot change that needs his approval.
- **Answer 11's reading.** If Connor meant option (b) (any failed or unanswered poll as a group fault), 039.18 (d)'s narrower latch is replaced (decision 047).
- **Real hardware.** Everything here ran against mock bridges and fake clients. In the hardware phase (spec 11), a fault on real bridges and servos that does not stop the other arm within 700 ms would reopen 039.2 and 039.3.
