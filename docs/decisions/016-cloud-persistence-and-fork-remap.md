# 016 — Cloud persistence left unchanged; fork and copy remap controller robot ids (flagged for Connor)

- **Date:** 2026-12-01 (robot-sim PR #48); recorded 2026-12-02
- **Phase:** A (spec 5.2)
- **Status:** Cloud persistence left unchanged: Accepted. Fork and copy remap: **Open (stop-and-ask, awaiting Connor)**. It is merged on robot-sim `feat/bimanual-fold`, but RULES.md makes a change to single-robot behaviour a stop-and-ask condition, and the remap changes one stored field for single-robot forks (question 1). Both questions are in the last section.
- **Made in Connor's place:** yes. The rules forbid changing single-robot behaviour, and the cloud fix would change it, so the cloud path was left alone. The fork remap changes one stored field for single-robot forks and is flagged rather than settled.
- **Commits / runs:** robot-sim [PR #48](https://github.com/Gaelium/robot-sim/pull/48), merge `6fe7e8591e719fc3ee17a782ecb5ab7f8f96d0a7`. No registry run.

## Context

Spec 5.2 asks that save and reload round-trip two robots. Simulo stores projects locally (IndexedDB) and, for signed-in users, in its cloud backend (Cloudflare D1, through `CloudProjectRepository`). Forks and copies give every robot a new id.

## Options

For cloud persistence:
1. **Fix the cloud path** so it carries every per-robot field. This needs a D1 migration and changes single-robot cloud behaviour.
2. **Leave it unchanged and record the loss.**

For controller robot ids on fork and copy:
1. **Keep today's behaviour.** The forked controller keeps the source robot's id, which then points at no robot in the fork.
2. **Remap each controller to its robot's new id.** This was requested by the item's brief ("fork/copy remapping by id").

## Evidence

- **The cloud path already loses per-robot config, for one robot too (pre-existing).** `CloudProjectRepository`'s `getProject`, `fetchShare` and `updateProject` carry only id, name, URDF, pose and fixed base: no `sensorConfig`, `actuatorConfig` or `servoProfile`. Controllers lose `kind`, `policyOnnx` and `policyTarget`, and `cameraPoseOverrides` are not sent. The D1 `project_robots` table has no columns for them. For a two-arm project, each arm would lose its actuator config and servo profile in a cloud round trip.
- **The fork remap has no runtime effect.** The worker ignores controller robot ids, and the editor's target robot id is used only to name the saved controller. No existing test pins the old value. Side effect: on the next save the editor writes the forked controller with id = the new robot id.
- **Possibly a fix, UNVERIFIED.** D1's `controllers.id` is a global `PRIMARY KEY` (`migrations/0001_init.sql`). If the cloud write path inserts by that id, the old behaviour could collide with the source project's controller row. The cloud write path was not traced.
- The server-side fork (`worker/index.ts` `forkPublicProject`) still copies controllers with the source robot ids; it was not changed.

## Decision

Cloud persistence is unchanged (option 2), because fixing it needs a D1 migration and changes single-robot cloud behaviour. Until Connor decides otherwise, **two-arm rigs are kept as local projects and exported packages**: a cloud project or cloud share drops each arm's actuator config and servo profile. The client-side fork and the hybrid copy remap each controller to its robot's new id (option 2 for forks). This is merged on `feat/bimanual-fold` but not settled: it changes one stored field for single-robot forks, which RULES.md makes a stop-and-ask condition, so it stays open until Connor answers question 1. Reverting it is two lines in `forkProject` and `HybridProjectRepository.copyToLocal`.

## Questions for Connor

1. Does the fork remap count as a single-robot behaviour change? If so, it should be reverted on `feat/bimanual-fold` before that branch reaches `main`.
2. Should the cloud path carry per-robot sensor, actuator and profile config (a D1 migration, which changes single-robot cloud behaviour)?

## What would reverse it

- Connor answering either question differently.
- Tracing the cloud write path and finding that the old fork behaviour collides on `controllers.id`. The remap would then be a fix in its own right.
