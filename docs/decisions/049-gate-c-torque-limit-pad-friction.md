# 049 — Gate C on the training cloth: the gripper's torque limit for 10 N at the tips (written, conditional), and no cited friction for the printed pad (stopped before any gated run)

- **Date:** 2026-12-07
- **Phase:** C (spec 7, Gate C; decision 031's "Gate C protocol" and "How a grasp is simulated"; decision 047, answers 14 and 15/17)
- **Status:** **Stopped before any gated run. A question to Connor (section 6).**
  - The torque limit is written on branch `training/gate-c-cloth`, under test. Connor made it conditional: "Only if Gate C's sim grasps hold at that force; otherwise report back." Those grasps have not run, so the condition is untested.
  - Merging the branch now would set the limit before its condition is tested. Decision 047 says that if the grasps do not hold, "the limit is not set".
  - The pad's friction has no cited value (section 3), and the brief says: "If no source gives it, stop and ask with what you found; do not invent a value."
  - Nothing in Gate C has been measured.
- **Made in Connor's place:**
  - "near 10 N" is taken as 10.0 N exactly;
  - how the limit is put into the profile and the model (section 2);
  - the drafts in section 5, which are not yet binding;
  - the Gate C scene variant, option (a) of decision 045's addendum point 6 (finger geoms, and only they, collide with the cloth). The orchestrator chose it in Connor's place. It is not built yet.
- **Commits:** `afad83c` (tests first) and `1b675fa` (the limit), on `training/gate-c-cloth` from `main` at `3e51be7`; the records and the without-limit reading past the stop follow in the next commits.
- **Runs:** none. No training or evaluation run was made, so there is no registry line. The Simulo check in section 4 loads the model and moves the jaw. It is not a run.

## Context

Connor's answers of 7 Dec 2026 (decision 047), quoted:

- Answer 14: "Accept 95A for the first print, as long as Gate C's sim uses the printed pad's friction."
- Answers 15 and 17: "Keep the 1.0 mm blades and lower the gripper servo's torque limit so tip force tops out near 10 N. That puts the blade near 0.6 of buckling and also caps thick bundles. Only if Gate C's sim grasps hold at that force; otherwise report back."

This item was to do six things:

1. build Gate C's scene variant;
2. set the pads' friction from a cited source (a prior, UNVERIFIED until the hardware phase), with PETG against fabric for the other finger parts;
3. set the torque limit test-first;
4. run the gated sim grasps and the tilted pinch at that limit, with the miss and slip randomization off, and the same 500 grasps with it on (reported, not gated);
5. leave the servo-load row pending (it needs expert v2);
6. check that Simulo loads `models/rig-cloth` with the slide gripper.

The gated runs need the pad's friction, so they did not run (section 3). The other steps are recorded below.

## 1. The limit and what it does

All values below are arithmetic on decision 031's force path, not measurements. The servo turns a 20-tooth module-1.25 pinion (12.5 mm pitch radius). The force on the rack, the carriage, the grip x-flexure and the pads is therefore the servo torque divided by 12.5 mm.

| Quantity | Value | Source |
| --- | --- | --- |
| Tip force limit | 10.0 N | Connor's "near 10 N" |
| Servo torque limit | 0.125 N·m: 0.0425 of the STS3215's 2.942 N·m stall, 0.0708 of the variant's 1.765 N·m cap | `hardware.gripper.model.gripper_torque_limit_n_m` |
| Lower z-blade, the more compressed one, as a share of its Euler load | 0.615 with the force at the tips (the worst line; 0.92 at C4's 15 N); 0.582 at the pad's top; 0.508 at its centroid | `checks.z_blades_under_grip` |
| Upper z-flexure's worst blade | 0.264 of its Euler load | same |
| Sway loads, both blade pairs | 0.342 and 0.357 | same |

C4 at the limit, on the training cloth's 0.919 mm layer (`checks.grip_limit(10.0)`):

| Layers | Bundle (mm) | Pad force (N) | Without the limit (N) | Grip flexure (mm) | Horn short of its command (mm) |
| --- | --- | --- | --- | --- | --- |
| 0 | 0 | 6.717 | 6.717 | 4.000 | 0 |
| 1 | 0.919 | 8.260 | 8.260 | 4.919 | 0 |
| 2 | 1.838 | 9.804 | 9.804 | 5.838 | 0 |
| 3 | 2.757 | **10.0** (at the limit) | 11.347 | 5.955 | 0.802 |
| 4 | 3.676 | **10.0** (at the limit) | 12.890 | 5.955 | 1.721 |
| 5 | 4.595 | **10.0** (at the limit) | 14.434 | 5.955 | 2.640 |
| — | 4.8, 6.0, 10.0 | **10.0** (at the limit) | none: the flexure is on its 8.8 mm stop and the servo loop sets the force, up to 141.2 N | 5.955 | 2.845, 4.045, 8.045 |

- **C4's 5–15 N range still holds.** Empty, the grip gives 6.717 N; at the hem corners' four layers it gives 10.0 N, against 12.89 N without the limit.
- **Where the limit binds.** It binds from a bundle of 1.955 mm, at a flexure deflection of 5.955 mm.
- **Bundles over 4.8 mm.** Before the limit they reached the flexure's stop, and the servo could push up to 141 N, enough to buckle the lower blades at 16.2 N. Now they get 10 N, the flexure stays 2.8 mm short of its stop, and the horn stalls short of its command.
- **Friction is left out.** The pinion and rack are taken as lossless (UNVERIFIED). Friction in the gear mesh and the slide would lower the force at the tips below 10 N.
- **The real servo.** How its limit is set, by a per-servo register or by a per-joint cap in the bridge, is UNVERIFIED (decision 047). The bridge's 0.6 cap is not touched.

## 2. How the limit enters the profile and the model

`tests/test_gripper_model.py` pins the gripper actuator's own force range at ±141.2 N, the variant's 0.6-of-stall cap. The rules forbid editing an existing test's expectations, so the limit goes in as a **second cap**:

- **The profile.** Each cloth profile (`models/profiles/am-arm200-{left,right}-cloth.profile.json`) gets a new per-joint key on the gripper, `"actuatorfrcrange": [-10.0, 10.0]` (N on the slide). The arm joints and the stock profiles carry no such key.
- **The model.** The key becomes the gripper joint's `actuatorfrclimited` / `actuatorfrcrange` in MuJoCo, through `tools.actuator_study.actuated_spec` and `hardware.gripper.model.write_rig_variant`. That regenerated `models/rig-cloth/rig.xml`. `rig.json` is unchanged.
- **Every way the arm is built clamps the slide force at ±10 N:**
  - `rig.xml`;
  - the composed manifest that the executor's `arm_spec` uses;
  - the single-arm variant of decision 031's checks.

  A demand of 5 N passes unchanged; 12.9 N and 30 N give 10 N (`tests/test_gripper_torque_limit.py`).
- **The executor's scene carries the clamp too.** It builds its arms from the same manifest, so the full-arm executor's jaw is now capped at 10 N. In that scene the jaw meets no cloth and no finger of its own arm, and it closes at 59 mm/s, so its slide force is expected to stay below 10 N: in section 4's Simulo ramp the largest lag, 1.03 mm, is 1.7 N at kp 1679 N/m. No executor run was made with the clamp (UNVERIFIED). Decision 045's recorded runs predate it.
- **A consequence for measurement.** MuJoCo applies a joint's `actuatorfrcrange` to the total actuator force on the joint (`qfrc_actuator`). It leaves `d.actuator_force` alone. Checked: a demand of 20 N reads `actuator_force` 20.0 and `qfrc_actuator` 10.0.
  - `hardware.gripper.servo_load.ServoLoad` reads `actuator_force`. For the gripper at the limit, it therefore reads the position loop's demand, not the 10 N that acts.
  - Gate C's hold criterion (section 5) must read `qfrc_actuator`, and so must the gripper's servo-load row. That belongs with open point (ii) (section 6) and is not changed here.

## 3. The pads' friction: no cited value (the stop)

The brief asks for a cited coefficient for printed TPU near 95A against cotton or a knit, and for PETG against fabric. **Neither was found.** `hardware/gripper/cad/params.py` already records `PAD_MU_COTTON = None`: decision 031 found no fetched measurement of TPU on cotton.

The closest values found are two patents. Both concern thin polyurethane dressing films, not printed TPU. The quotes come through the fetch tool's extraction of each page.

- **US 5,012,801 A**, "Low friction film dressing" (Johnson & Johnson Consumer Products), https://patents.google.com/patent/US5012801A/en, fetched 2026-12-07.
  - Method: "Coefficient of friction as reported herein was determined according to the procedure of ASTM D-1894-87 ... using a 2-inch square foam-backed sled weighing 194 g., and covered with unbleached muslin on the sliding surface."
  - Result: a 1.3 mil smooth Bioclusive polyurethane film, µ = 1.09 in its Table I. The text says such films "have a smooth film coefficient of friction greater than about 1.0". Static or kinetic is not stated.
- **US 5,512,041 A**, "Wound dressing for promoting moist wound healing" (Scott Health Care), https://patents.google.com/patent/US5512041A/en, fetched 2026-12-07.
  - Method: ASTM D 1894, modified to use a 100% cotton sheet in place of stainless steel; the sled moves across it at 15 cm per minute.
  - Result: "a film 54 has been selected having a coefficient of static friction of about 0.48" and "a coefficient of kinetic friction of about 0.41". Film 54 is a polyurethane film, Semex KN1321-75 (the patent's preferred thickness 1.0 mil).

These two disagree by a factor of 2.3, and neither is a printed, textured 95A part.

The search also found the following. None has a cotton or knit counter-surface.
- Printed TPU 93A/82A against C45 steel, 0.17–0.33 (Mater. Plast. 60(3), 2023, doi 10.37358/MP.23.3.5675).
- A TPU 95A 3D-printed textile against surrogate skin, 0.34–0.46 (Textile Res. J., 2025, doi 10.1177/00405175251380876; full text not read).
- TPU yarns in a nonwoven-belt patent, 0.789 and 1.092 (counter-surface unclear).

For PETG against any fabric: nothing found.

## 4. Simulo at the lock loads the slide gripper

The check ran against robot-sim at `7ef1a21`, the pin of decisions 044 and 045. It was read-only: a scratch vitest outside the robot-sim tree imported robot-sim's own sources and its MuJoCo 3.6.1 WASM build.

**Load path.** The test took the rig example's own path:
1. `parseRigManifest` on `models/rig-cloth/rig.json`;
2. `rigProjectParts` at the `park` keyframe with the empty preset;
3. `composeRobots` with both cloth arms and their cloth profiles;
4. the manifest's 2 ms step and gravity, then `applySceneHomes`.

**What it found:**
- 14 actuators.
- Each `<side>_gripper` is a slide joint (type 2), range 0–0.052 m, kp 1679.3 N/m, force range ±141.2 N, armature 0.1, friction loss 0.1, as decision 031 set them.
- The slide moves under its profile. Held at park, the jaws were ramped at 59 mm/s to the 0.052 m command, held 0.5 s, and ramped open. Both jaws held at 0.05198 m, reopened to −0.000005 m, and lagged the command by at most 1.03 mm.
- **Simulo ignores the new limit.** robot-sim's profile parser (`packages/robot-sim-bridge/src/realrobot/profileDefaults.ts`) keeps only `kp`, `forcerange` and `range` per joint, so the composed joint has `actfrclimited` 0. In Simulo the cloth gripper is capped at 141.2 N, not 10 N.
- **A robot-sim change is needed, as a separate item:** carry a per-joint `actuatorfrcrange` from the profile into the composed joint (the parser and `packages/mujoco-web-loader/src/physics/actuatorInjection.ts`), with its own test.

**Not checked** (decision 047, answer 13's row): the hardware panel, the wizard's zero capture and the bridge's tick conversion for the slide. Until they are checked, no Simulo result uses the cloth arms.

## 5. Drafts for Gate C's protocol note (not binding; to be finished and committed before the first gated run)

- **Scene, option (a).** Decision 045's full-arm scene, built through its `spec_edit` hook plus one more edit. The executor's own scene is unchanged.
  - **Bits and priority.** Decision 031's finger geoms (the sprung copies) gain conaffinity bit 2, to meet the cloth's vertex spheres, and contype bit 2, to meet its flex triangles. They get priority 2, so their friction sets the contact's. No other arm geom changes.
  - **The arm's collider list.** It must then select by `contype & ARM_CONTYPE`, not equality.
  - **Pad colliders of their own.** Today's colliders do not separate pad from PETG:
    - `lower_wedge_grip` covers z_F 80.5–104 mm, the bare 10 mm tip included, while the lower pad is z 79–94;
    - the upper pad (z 86.5–101.5, 0.5 mm proud) lies on `upper_tip_block`, whose face is 0.5 mm behind the pad's.

    The variant therefore adds pad geoms at the pads' extents, with the pad µ. The other finger geoms keep the PETG µ.
- **Gathering against the pads.** Decision 028's gathering pulls caught vertices onto the grip plane, which is the pad face in this scene, and the 1.5 mm vertex spheres would then sit inside the pad geom. The draft gathers to the grip plane plus the sphere radius.
- **Open point (i), how a simulated grasp "holds at that force"** (decision 047). The draft: an attachment lets go when the tangential load it carries exceeds 2·µ_pad·F_grip. Here F_grip is the slide's `qfrc_actuator` (section 2) and the factor 2 is the two pad faces. The rule is checked from the end of the close through the lift and the 2 s hold. The protocol's other rules are unchanged (the jaw volume `jaw_volume_f("new")`, the capture within 1 cm, the bars).
- **Sets, as frozen on 4 Dec:**
  - the 500 grasps on seeds 0–499, with the top-layer-only subset;
  - the tilted pinch from seed 500 up, at least 40 per 5° bin, on the bottom layer, from the 272 poses of `20261204-165917-C-gripper-sim-checks` and the 34 of `20261204-180630-C-gripper-hem-pair`;
  - the 500 again with the miss and slip ranges (0, 0.3) on, reported, not gated.

  No seed was used here.

## 6. The question for Connor

1. **The pads' friction.** No source gives printed TPU near 95A against cotton or a knit (section 3). What should Gate C's sim use for the pads?
   - µ 1.09, a smooth PU film against unbleached muslin (US 5,012,801);
   - µ 0.48 static / 0.41 kinetic, a PU film against a cotton sheet (US 5,512,041);
   - a value or range he names;
   - a bench measurement before Gate C. This would reorder spec 7: the bench comes after the print.

   Whichever is chosen is labelled a prior and stays UNVERIFIED until the hardware phase.
2. **PETG against fabric.** No source was found. Should it take the same prior as the pads, a value he names, or is only the pad's friction to be modelled, with the PETG parts frictionless or at the cloth's own µ?
3. **The limit as written.** 10.0 N at the tips, 0.125 N·m at the servo, as a second per-joint cap (`actuatorfrcrange`), with the 141.2 N force range and the bridge's 0.6 cap kept. Is that the form he wants? It stays unmerged until Gate C's grasps hold at it.
4. **Open point (ii)** (decision 047, unchanged). The servo-load row's (b) "at its force cap" and (c) "ctrl − q > 8.8 mm" would fail every hold of a bundle over 1.955 mm at the lowered limit, and every one over 4.8 mm. The monitor reads the actuator's demand, not the clamped force (section 2). Is a hold at the limit to be reported rather than failed?

## What would reverse this

- **If the gated grasps miss either bar at 10 N** (≥ 95 % capture, or ≥ 95 % in every tilted-pinch bin):
  - the limit is removed from the profiles and the model, as Connor's condition requires;
  - the item reports back to him;
  - the force is not raised and the protocol is not changed.
- **If a robot-sim change makes Simulo honour the key,** the Simulo row of section 4 is re-checked.
