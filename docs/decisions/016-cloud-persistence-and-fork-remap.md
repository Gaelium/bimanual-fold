# 016 — Cloud persistence left unchanged; fork and copy remap controller robot ids only for two or more robots

- **Date:** 2026-12-01 (robot-sim PR #48); recorded 2026-12-02; fork part revised 2026-12-02 (robot-sim PR #50)
- **Phase:** A (spec 5.2)
- **Status:** Cloud persistence left unchanged: Accepted. **Connor (Q2): ignore the cloud path for now; rigs stay local** (2 Dec 2026, [decision 020](020-connor-answers-gate-a.md); section "Question for Connor, and his answer"). Fork and copy remap: **Accepted** (made in Connor's place). Since robot-sim PR #50, a one-robot (or zero-robot) client-side fork or hybrid copy stores exactly what `0044766` stored, and the remap applies only to projects with two or more robots. The probe in Evidence shows what that costs in the cloud; that cost is part of the cloud question.
- **Made in Connor's place:** yes. The rules forbid changing single-robot behaviour, and the cloud fix would change it, so the cloud path was left alone. PR #48's remap changed one stored field for one-robot forks; PR #50 limited it to two or more robots, so single-robot behaviour is `0044766`'s again.
- **Commits / runs:** robot-sim [PR #48](https://github.com/Gaelium/robot-sim/pull/48), merge `6fe7e8591e719fc3ee17a782ecb5ab7f8f96d0a7`; [PR #50](https://github.com/Gaelium/robot-sim/pull/50), merge `6b328d6138a533a87f761349c425353544545a0e` (tests first in `d724180`, fix in `2a88b12`). No registry run.

## Context

Spec 5.2 asks that save and reload round-trip two robots. Simulo stores projects locally (IndexedDB) and, for signed-in users, in its cloud backend (Cloudflare D1, through `CloudProjectRepository`). Forks and copies give every robot a new id.

## Options

For cloud persistence:
1. **Fix the cloud path** so it carries every per-robot field. This needs a D1 migration and changes single-robot cloud behaviour.
2. **Leave it unchanged and record the loss.**

For controller robot ids on fork and copy:
1. **Keep today's behaviour.** The forked controller keeps the source robot's id, which then points at no robot in the fork.
2. **Remap each controller to its robot's new id, for every robot count.** This was requested by the item's brief ("fork/copy remapping by id"), and PR #48 did it.
3. **Remap only when the source has two or more robots (chosen, PR #50).** One robot keeps option 1 exactly; a two-arm fork keeps each controller on its own arm, which the multi-robot save path needs (Evidence).

## Evidence

- **The cloud path already loses per-robot config, for one robot too (pre-existing).** `CloudProjectRepository`'s `getProject`, `fetchShare` and `updateProject` carry only id, name, URDF, pose and fixed base: no `sensorConfig`, `actuatorConfig` or `servoProfile`. Controllers lose `kind`, `policyOnnx` and `policyTarget`, and `cameraPoseOverrides` are not sent. The D1 `project_robots` table has no columns for them. For a two-arm project, each arm would lose its actuator config and servo profile in a cloud round trip.
- **What the controller robot id does with one robot (as at `0044766`).** The worker ignores controller robot ids, and with one robot the editor's target robot id is used only to name the saved controller. No test at `0044766` pins the old value (PR #50's new tests now pin it for one robot). Side effect of a remap: on the next save the editor writes the forked controller with id = the new robot id.
- **For two or more robots it decides which controllers a save keeps, which is why option 3 keeps the remap there.** On `feat/bimanual-fold` (`src/store/projectStore.ts`, added by PR #48: `otherControllers` in `fa378d5`, `editorPolicyRobotId` in `2f550f2`), `openProject` puts the controllers the editor does not hold into `otherControllers` and sets `editorPolicyRobotId` only when a robot with the policy controller's `robotId` exists; `saveProject` keeps an other-controller only when its `robotId` is a saved robot. `projectStore.multiRobot.test.ts` ("keeps the controllers of every saved robot, not only the editor's") pins this: a controller whose robot is not saved is dropped. So a two-robot fork whose controllers kept the source robot ids would drop the other arm's controller on its first save, and its policy would be saved under the editor's target robot instead of its own (read from the code; not run).
- **The old behaviour does collide in the cloud (probe, PR #50).** D1's `controllers.id` is a global `PRIMARY KEY` (`migrations/0001_init.sql`). PR #50's probe replayed a one-robot cloud fork through the worker's `PUT /api/projects/:id` in workerd against the local D1 simulator, with the ids the client builds:
  - an example project saved once by the editor has a code controller whose row id is its robot's id;
  - with `0044766`'s fork recipe, the fork's first editor save reuses that id and gets **500** (`D1_ERROR: UNIQUE constraint failed: controllers.id`). The worker's `DELETE FROM controllers WHERE project_id = ?` ran before the failing `INSERT`, outside a transaction, so the fork's controller row is gone afterwards;
  - with PR #48's remap the same save returns 200.
  - wider: two fresh projects whose editor has no target robot both save their code controller as id `'default'`, even for different users, and the second save gets the same 500, at `0044766` and on the branch, with or without the remap;
  - caveats: the probe is uncommitted, ran on the local D1 simulator (not production D1) and called the worker directly with the payloads the client builds; no signed-in browser session was run, and a two-robot cloud fork was not probed. It is not a registry run.
- **PR #50 restores `0044766` for one robot.** In both functions every `0044766` statement is still there in the same order; the only changes are `const` → `let` on the controllers binding and a block guarded by `robots.length >= 2` (checked with `git diff 0044766 6b328d6` on `HybridProjectRepository.ts`). Twelve new tests in two new files. For `forkProject`: two one-robot tests (the controllers' robot ids are kept; the whole stored record equals `0044766`'s recipe field by field, under a stubbed `randomUUID` and clock), one zero-robot test, a two- and a three-robot remap test, and a two-robot record test. For `copyToLocal`: the same two one-robot tests and a two-robot remap test, each on both copy paths (duplicate and share fork). 7 failed and 5 passed on the unfixed head, and 12 pass after the fix. Mutating the guard to `>= 1` fails exactly the 6 one-robot tests, all new; `>= 3` fails exactly 6 two-robot tests, 4 new and 2 from PR #48 (the zero- and three-robot tests pass under both mutants). Full `pnpm test:run`: 139 files, 1828 passed, 6 expected-fail, 0 skipped, with the S4 gate values unchanged ([ledger](../robot-sim-baseline.md)).
- The server-side fork (`worker/index.ts` `forkPublicProject`) still copies controllers with the source robot ids; it was not changed.

## Decision

Cloud persistence is unchanged (option 2), because fixing it needs a D1 migration and changes single-robot cloud behaviour. Until Connor decides otherwise, **two-arm rigs are kept as local projects and exported packages**: a cloud project or cloud share drops each arm's actuator config and servo profile.

The client-side fork and the hybrid copy remap each controller to its robot's new id **only when the source has two or more robots** (option 3, robot-sim PR #50 on top of PR #48). One-robot forks and copies store exactly what `0044766` stored, so RULES.md's "single-robot behaviour does not change" holds without asking. The cost is `0044766`'s own: a one-robot cloud fork of a project whose code controller row id equals its robot id fails its first editor save and loses its controller row (probe above). Fixing that would change single-robot cloud behaviour, so it is left to Connor with the cloud question below.

## Question for Connor, and his answer

Should the cloud path carry per-robot sensor, actuator and profile config (a D1 migration, which changes single-robot cloud behaviour)? Related, from PR #50's probe: should cloud controller ids stop colliding? The options PR #50 lists are (a) keep `0044766`'s behaviour, as merged; (b) remap one-robot forks too, as a deliberate fix with its own decision record; (c) change the controller id scheme (globally unique ids from the editor, or a `(project_id, id)` key, which needs a D1 migration), which covers both the fork case and the `'default'` case. (b) and (c) change single-robot cloud behaviour.

**Connor's answer** (2 Dec 2026, Q2 in the [2 Dec journal](../journal/2026-12-02.md); [decision 020](020-connor-answers-gate-a.md)): "q2: ignore the cloud path for now". The cloud path stays as it is: no per-robot config in the cloud and no D1 migration. For the controller ids, (a) stays as merged and (c), which needs a D1 migration, is not taken. That (b) is not taken either is the agent's reading: (b) changes the client-side fork, and its effect shows in the cloud (decision 020, section 7). Two-arm rigs stay local projects and exported packages.

## What would reverse it

- Connor answering the cloud question with (b) or (c), or asking for per-robot config in the cloud.
- Connor ruling that a remap for one robot is not a single-robot behaviour change. The `>= 2` guard would then go (two lines), and PR #50's one-robot tests would be rewritten to state the new behaviour.
- The probe's collision failing to reproduce on production D1 or through a signed-in browser session. The cloud cost of `0044766`'s fork would then be smaller than recorded.
