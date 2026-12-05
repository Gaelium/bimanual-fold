# Session 4: Refit and recheck (spec 11, step 4): skeleton

Spec 11: "Refit and recheck (the agent, with Connor nearby): refit the cloth, camera and servo models from the
measurements, re-run every sim gate with the refit ranges, and retrain in sim if one fails." RULES: "The one planned
change is the hardware-phase refit, which replaces priors with measurements, gets a decision record, and re-runs every
sim gate." Real data never trains the policy (spec 2).

**This page is a skeleton.** It names what the refit reads, what it changes and what it waits on. Its steps are not
written: they depend on Phase D's policy and gates and on refit code that does not exist yet. Nothing here is a step
to run.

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

No arm moves in this session: the work is simulation on the M5 Pro.

## What it reads

| From | Files | Session |
| --- | --- | --- |
| Measure | `measure.json` (masses, flat dimensions, overhangs, hang, friction angles), the hang and release videos, the ZED Mini captures, the camera's `.conf` | [02-measure.md](02-measure.md) |
| Calibrate | the wizard's profiles, `grid-<side>.json`, `shared.json`, `camera.json`, `servo-<side>.json`, the bench sheets and the grasp logs | [03-calibrate.md](03-calibrate.md), [calibration.md](calibration.md) |

## What it refits, and against which bar

| Model | What changes | Source of the rule | Bar or check |
| --- | --- | --- | --- |
| Shirt size | pinned to the measured shirts | spec 6 | none set |
| Cloth material | stretch, bend, damping and friction fitted to the measurements; ranges the fit ±30% unless the measured spread says otherwise | spec 6; `models/cloth/material_priors.json` `fit_targets` (decision 026) | Gate B's real-fit row: sim within 1.5 cm RMS of the measured hang sag and within 20% of the bending length |
| Folded-shirt heights | real heights per layer count against the sim's; Phase D randomizes a height scale and offset | decision 036 (Connor, 4 Dec: the depth render left Gate B) | none set |
| Camera | the pose from `camera.json`; camera pose error randomized at twice the calibration residual | spec 8 (Randomization), spec 9 E3 | E3's residual ≤ 3 mm (Calibrate) |
| Depth pipeline | nothing: frozen (decision 034). E1's real-capture bars are checked on Measure's captures; spec 9's fallback is the ZED SDK on the NVIDIA Linux laptop | spec 9 E1, RULES | plane ≤ 2 mm RMS, 10 mm step within ±2 mm |
| Servos | gain, speed cap and deadband per joint from `servo_fit`; per-joint speed cap and deadband need a robot-sim change (decision 035) | spec 9 E3 | tracking error within 20% |
| Grasp miss and slip | the rates measured by the 20-grasp tests replace spec 6's wide randomization | spec 6 | none set |

Frozen through the refit (RULES): thresholds, held-out seeds, the depth pipeline and the success metric. The refit
gets its own decision record.

## Then

Re-run every sim gate with the refit ranges (spec 11): S1, S2 and S3, with T2 reported (spec 1), on the held-out sets
frozen in `experiments/heldout_seeds.json` (RULES: the refit is the one planned change, and it re-runs every sim
gate). If one fails, retrain in sim (spec 11).
Which other gate rows count as "every sim gate" here (Gate B's stability, layering and parity rows; Gate C's sim rows)
is not settled in this kit.

## What fills this page, and what it waits on

- Phase D: the shipped policy, the expert and their gate runs (S1, S2, S3), which the recheck repeats.
- Refit code for the cloth (simulating the overhang, the two-point hang with Measure's hold, and the incline on the
  garment model), for the camera's randomization and for the servo actuators; none is written.
- A scorer for E1's bars on real captures (`real/depth/e1_sim.py` scores rendered scenes only).
- The training cloth: Gate B's accepted cloth is flex `emp256_m0.5_2k` (decision 036, Connor, 4 Dec). Whether it
  changes is a question pending with Connor (bimanual-fold PR #26, the flex fold-rate study); this kit decides nothing
  about it.
- Robot-sim: per-joint speed cap and deadband in Simulo's actuator config (decision 035); the slide gripper (decision
  031, question 2).
