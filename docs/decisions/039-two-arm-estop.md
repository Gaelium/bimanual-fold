# 039 — Two arms in the real-robot stack (E2): one bridge per arm, a fault on either stops both; the E-STOP fixes of robot-sim PRs #62 and #64

- **Date:** 2026-12-05 (robot-sim PR #59 merged); follow-ups 2026-12-06 (PRs #62 and #64); recorded here 2026-12-07
- **Phase:** E (spec 9, E2: the two-arm real-robot stack)
- **Status:** **Accepted in robot-sim, where it is recorded first:** the body of robot-sim PR #59 ("Decision 039: E2 transport and fault propagation", items 039.1–039.16), the bodies of PRs #62 and #64, and `packages/robot-sim-bridge/docs/two-arms.md`. This file is bimanual-fold's record of it; it decides nothing new. Two questions for Connor are open (below).
- **Made in Connor's place:** yes, for every robot-sim decision in 039.1–039.17, **except** the single-arm E-STOP fix of PR #62, which Connor approved on 5 Dec 2026: "2. Yes. Fix the E-STOP bug with the new test and record the behavior change." (his answer to PR #59's Question 2, quoted in PR #62's body; decision [037](037-connor-answers-fold-rate.md), answer 2). Decision 039.15 (an idle arm's failed bus is documented, not a group fault) is marked made in his place in PR #59 itself.
- **Commits / runs** (robot-sim `feat/bimanual-fold`, each PR merged with a merge commit):
  - [robot-sim PR #59](https://github.com/Gaelium/robot-sim/pull/59), E2 two arms: merge commit `563ed53`, head `0d27555`.
  - [robot-sim PR #62](https://github.com/Gaelium/robot-sim/pull/62), the single-arm E-STOP fix: merge commit `a506356`, head `d1f8609`.
  - [robot-sim PR #64](https://github.com/Gaelium/robot-sim/pull/64), 039.17, a stop during a group go-to-start's pose read: merge commit `e35827b`, head `877b61a` (code at `5f399d0`; `877b61a` changes one docs paragraph: three sentences on the 700 ms drill re-run, added to a paragraph of `packages/robot-sim-bridge/docs/two-arms.md`, lines 380–386 at `877b61a`. *Corrected 7 Dec 2026 after PR #34's post-approval review; this line said "one docs sentence".*)
  - Two-arm drill runs at the 700 ms default (Simulo's stores, fleet and bridge transport against two `python -m bridge --mock` processes): `20261205-220457-E2-two-arm-drill-700` at robot-sim `4be9ada` (PR #59's review round 7) and `20261206-184028-E2-two-arm-drill-700` at robot-sim `5f399d0` (PR #64). They are recorded in those PRs' bodies and in `two-arms.md`, not in this repo's `experiments/registry.jsonl`: the first was never registered here, so neither is (no registry line, no run tag).
  - `robot_sim.lock.json` is not moved by this record. Every result in this repo pins its own robot-sim commit.

## Context

Spec 9's E2: two arms in Simulo's real-robot stack, each with its own bridge and bus, and a fault on either arm (thermal, overload, the dead-man, a disconnect) torques off both within 700 ms. Before PR #59 the real-robot stack drove one arm. The work is robot-sim's (spec 3: the two-arm real-robot stack is a general Simulo capability), so its decisions are recorded in robot-sim's PR bodies and module docs. bimanual-fold cites decision 039 (`docs/hardware/README.md`, decision 037) but had no file or index row for it until this record.

## Options, evidence and decision

This record follows robot-sim's layout, not the template's headings (added 7 Dec 2026, after this PR's review):
- **039.1–039.16:** each item's options, decision and reasons are in robot-sim PR #59's body, section "Decision 039: E2 transport and fault propagation"; its evidence is that body's "Tests" section. The summary below repeats the decisions, not the evidence.
- **PR #62's single-arm fix:** its options and decisions are PR #62's section "Decisions (mine, within Connor's approved fix; recorded here)", and its evidence its "Tests" section, summarised below.
- **039.17:** its options, evidence and decision are inline in its section below.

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
- **Known and not changed** (PR #62 and PR #64's addendum): a safety trip, or a *Disconnect*, while `set_torque(true)` is out leaves the panel showing torque on while the arm is off (a display error in the safe direction); a single robot's second Mirror to real during go-to-start (PR #59's Question 6).

## 039's follow-up 2: 039.17 (robot-sim PR #64), a stop during a group go-to-start's pose read stops it

Found by the review of robot-sim PR #62 (a probe on `realRobotFleet.test.ts`'s fake client). An arm of a group checked for a stop only before go-to-start's pose read (the group latch) and counted stops only from after it. An E-STOP (an arm's own or E-STOP all) does not latch, by 039's design. So an E-STOP, a Torque off or a Stop pressed while that read was out was followed by the seed write, `set_torque(true)` and the mirror. The probe logged `read estop write write torque:on write …`, ending mirroring with torque on and no fleet fault. Mirror all's own far-from-sim read had the same window on every arm.

- **Decision.** An arm of a group counts stops from before its pose read, as a single robot has since robot-sim PR #62. A stop on that arm while the read is out ends its go-to-start right after the read: no far-move prompt, no write, no `set_torque(true)`, no mirror. The stops are its own or another arm's E-STOP, E-STOP all, a fault's group halt, Torque off, Stop all, a Stop of its mirror, a trip and Disconnect. Mirror all compares every arm's stop count across its far-from-sim read and ends there, quietly, before any prompt or start, if one changed. The store's new `stopCount()` serves that comparison. Single-robot behaviour is unchanged: the post-read check's expression is the same when the store has no group hooks.
- **Options.** (a) Count from before the read (chosen). (b) Latch E-STOP all, so the existing pre-read latch check sees it (rejected: it reverses 039's "no latch, torque may be re-enabled" and its tests, and does not cover Torque off or a Stop). For Mirror all's read: the store's stop count (chosen), or a fleet-side counter, which would miss an arm tab's own Torque off and Disconnect.
- **Kept.** A per-arm stop (Torque off, Disconnect) during Mirror all after its OK ends that arm's start only. The other arm finishes its go-to-start and is then torqued off by Mirror all's all-or-nothing rule. That is unchanged from 039 for a per-arm stop later in go-to-start (item 4 of 039.17 in PR #64's body). An existing test pins it: "Torque off on one arm while both reads are out (Mirror all): that arm gets nothing after it; Mirror all then stops the other, as for a Torque off later in go-to-start" (`src/store/realRobotFleet.test.ts`, line 1364 at `e35827b`). That test was itself added by PR #64, one of its 22 new fleet tests, so it has been an existing test only since #64 merged; it pins the behaviour 039 already had. Reversing item 4 would change that test's expectation, so it is a stop-and-ask item for Connor (RULES: never edit an existing test's expectations), not a change any item makes on its own. Question Q-E1 below asks it.
- **Evidence.** 22 new fleet tests, all failing at robot-sim `7ef1a21`; 5 of them (Mirror all's own read) still fail with the store change alone. 6 new single-robot tests pin PR #62's behaviour, including three that fail if PR #62's read check moves below the far-from-sim gate: on a scratch mutant of `7ef1a21`'s store with that check moved, 3 failed and 68 passed (PR #64's body gives the same count). The before/after bus sequences are in robot-sim `packages/robot-sim-bridge/docs/two-arms.md` ("A stop during go-to-start's pose read") and in the PR body. Full suite at `5f399d0`: 210 files, 2437 passed, 6 expected-fail, 0 skipped (base 2409 + 28). The two-arm drill was re-run at the 700 ms default:
  - run `20261206-184028-E2-two-arm-drill-700`, robot-sim `5f399d0` (AC power, no sleep in its window): 242 of 242 passed, with `DRILL_ASSERT=0`, which skips only the timing bounds (the 700 ms default exceeds them with the page stalled, by design); each case still asserts that the other arm is off and which arm latched with what kind. Every measured fault latched the same kind on the same arm and stopped the other arm.
  - against PR #59's run `20261205-220457-E2-two-arm-drill-700`, robot-sim `4be9ada` (review round 7, AC power): the worst case of each fault, arm state and page state moved by −25 to +25 ms.

  None of the drill's cases presses a stop during a pose read, so the drill shows only that nothing else moved; the store and fleet tests show the new behaviour.
- **What would reverse it.** Connor wanting a per-arm stop during Mirror all's far-from-sim read to stop only that arm (the check would then compare only group-wide stops). Or Connor wanting any stop during Mirror all's go-to-start to stop every arm's start at once (a larger change to Mirror all; Q-E1).
- **Made in Connor's place:** the Mirror all far-from-sim read part and the per-arm-stop reading. Connor approved the single-arm fix on 5 Dec; this group fix is the reviewer's finding, assigned as a follow-up to 039.

## Open questions for Connor

Neither blocks any item. Both are **open** as of 7 Dec 2026.

- **Q-E1 (open).** With two arms, should a per-arm stop (Torque off, Stop mirroring or Disconnect) during Mirror all's go-to-start also stop the other arm before it powers on? Today the other arm gets torque on and ramps, then the all-or-nothing rule torques both off (039.17, item 4). The same stop during Mirror all's far-from-sim read starts nothing. Changing it changes the expectation of the existing test named under "Kept" above.
- **Q-E2 (open).** An E-STOP does not clear a far-move "Proceed" prompt that is already showing, so one click after an E-STOP can start the move. It predates #62 and #64. By code reading at `e35827b`: the single store's `estop()` leaves `pendingMirrorConfirm` set and the fleet's `estopAllArms()` leaves `pendingConfirm` set (only a latched fault clears the fleet's). The click after an E-STOP was not run. Fixing it changes single-robot behaviour, so it needs Connor.

PR #59's own questions 1 and 3–7 (the 450 ms flag, the single-robot Torque on, the latch after a killed bridge, single-robot calibration while mirroring, the single-robot double start, and whether a pulled USB cable is the spec's "disconnect") are in its body; this repo's records show no answer to them yet. Question 2 was answered (PR #62).

## Not verified

- Nothing here ran in this repo: no robot-sim test, drill or probe was re-run for this record. Every count above is the robot-sim PRs' own output, read from their bodies and from the item's draft of 039.17.
- No real hardware was touched by any of the three PRs; the drills drive mock bridges, and the stores were tested with fake clients.
- Q-E2's click path is from code reading only.

## What would reverse it

- **Connor's answers** to Q-E1, Q-E2 or PR #59's open questions, each of which names the change it would need (a test written first, and for a single-robot change his approval, as for PR #62).
- **Real hardware.** Everything here ran against mock bridges and fake clients. In the hardware phase (spec 11), a fault on real bridges and servos that does not stop the other arm within 700 ms would reopen 039.2 and 039.3.
