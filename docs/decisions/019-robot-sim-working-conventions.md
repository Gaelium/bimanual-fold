# 019 — robot-sim working conventions: commit identity and local test runs against a recorded baseline

- **Date:** 2026-12-01 (applied in robot-sim PRs #46, #48 and #49); recorded 2026-12-02
- **Phase:** A (every later robot-sim item)
- **Status:** Accepted
- **Made in Connor's place:** yes. Spec section 3 sets the branch flow; these are the mechanics.
- **Commits / runs:** robot-sim [PR #46](https://github.com/Gaelium/robot-sim/pull/46), [PR #48](https://github.com/Gaelium/robot-sim/pull/48), [PR #49](https://github.com/Gaelium/robot-sim/pull/49); baseline ledger [`docs/robot-sim-baseline.md`](../robot-sim-baseline.md)

## Context

Spec section 3: each robot-sim item goes on `bf/<item>` in its own worktree, with a PR into `feat/bimanual-fold` that a fresh reviewer reads before it merges. Single-robot behaviour and every frozen number must stay unchanged. Two facts shaped how that is done:
- robot-sim's local git config holds a personal e-mail address;
- robot-sim's CI does not run on PRs into `feat/bimanual-fold`.

## Options

Commit identity:
1. Change robot-sim's git config.
2. Leave the config alone and pass the GitHub noreply identity on each commit (`git -c user.name=… -c user.email=…`).

Proof that nothing regressed:
1. Rely on CI. Not available for these PRs.
2. Run every suite locally on each PR and compare with a recorded baseline at `0044766`.

## Evidence

- Decision [001](001-scaffolding-conventions.md) already sets the noreply identity for this repo, and the agent must not change git configuration. With option 2 no personal address enters either repo's history.
- Each of PRs #46, #48 and #49 ran `pnpm typecheck`, `pnpm lint`, the full `pnpm test:run`, `pnpm test:worker`, the training and bridge pytest suites, and the chromium Playwright project, and compared every count and printed gate number with the baseline. The counts after each merge are in the ledger.
- GPU tests skip or flake when two heavy runs share the machine. Every heavy run was serialised through a machine-wide lock outside the repos, and each run checked that the GPU cloth tests ran rather than skipped (0 skipped).
- robot-sim items merge into `feat/bimanual-fold` with merge commits, so each item's commits, which the PR bodies cite, stay reachable. bimanual-fold items squash-merge, and the commits behind their registry runs keep tags `run/<run_id>` on GitHub so they stay reachable (stated for the B2 runs in decision [006](006-ik-and-collision-algorithm.md); the B1 tags are annotated, the B2 and B3 tags lightweight).

## Decision

robot-sim commits pass the GitHub noreply identity with `git -c`, and robot-sim's git config is not changed (option 2). Every robot-sim PR runs the full local suites under the machine-wide lock and reports its counts against [`docs/robot-sim-baseline.md`](../robot-sim-baseline.md), which also lists every frozen number, every known pre-existing failure and the branch's own known limitations. A count that falls, or a printed gate number that changes, is a regression until explained.

## What would reverse it

- CI enabled for PRs into `feat/bimanual-fold`. The ledger would then still serve as the reference, but CI would replace the local runs as the check.
- Connor setting a different identity for robot-sim commits.
