> **Amendments.** The spec text below is kept verbatim; amendments are listed here and recorded in decision records.
>
> - **2 Dec 2026, Connor:** the Tier-1 zone is ±2 cm and yaw ±7.5° around the nominal pose, in place of section 1's ±8 cm and ±20°, for every Tier-1 use (placement, training randomization, held-out evaluation, the real trials' start poses). Gate A's reachability check (section 5) reads "top-down grasp" as top-down plus pinches tilted down to 45° (the placement study's `from_above` grasps), and "the hem fold reachable by both arms" as both arms at once. See [decision 020](decisions/020-connor-answers-gate-a.md).
> - **3 Dec 2026, Connor:** Gate B (section 6) is read as follows, for every bake-off candidate.
>   - Headless throughput may be measured on more than 10 processes, under the memory guard (the 10-process cap of 2 Dec stays for every other job).
>   - "After each fold, < 1% of vertices inside another layer" is read on the mean over the episodes, with the per-episode counts reported.
>   - A shirt that leaves the table is not an explosion and not a stability failure; it is reported separately as an off-table outcome. NaN, explosion, solver halt and a stretch at rest of 1.3× or more stay failures. Drops stay as they are. *(Noted 7 Dec 2026: the sentence on what stays a failure is decision 029's reading of his answer "No", not his words.)*
>   - "A depth render of the folded shirt shows the expected layer count" is read as the orchestrator set it in his place: the layer count is read from the order of the heights, not from height over a resting layer's pitch.
>   - XPBD's fold driver and episode server come before flex in Simulo.
>
>   See [decision 029](decisions/029-cloth-bake-off-gate-b.md).
> - **4 Dec 2026, Connor:** Gate C's sim-grasp check also requires that the jaws catch flat cloth on a tilted pinch: at every pick pitch the Tier-1 fold needs, with the fingertip on the table, the jaw's grasp zone reaches a single cloth layer lying on the table. An added check; no bar moves. See [decision 031](decisions/031-cloth-gripper.md).
> - **4 Dec 2026, Connor:** the training cloth is MuJoCo flex `emp256_m0.5_2k` (section 6's bake-off ends; XPBD work stops). Gate B's "Headless throughput" bar (section 6), "≥ 500 floating-gripper Tier-1 episodes per hour across all cores", is replaced by a data budget: Phase D's planned episodes must fit in 48 hours of Mac compute, measured. See [decision 036](decisions/036-connor-answers-gate-b.md).
> - **4 Dec 2026, Connor:** Gate B's "Browser" bar (section 6), the two-arm fold scene at ≥ 0.5× real time in Chrome, is dropped from Gate B. Flex runs in Simulo's worker, S1 runs there headless in parallel, the demo plays logged episodes at 1×, and the real-time factor is reported. See [decision 036](decisions/036-connor-answers-gate-b.md).
> - **4 Dec 2026, Connor:** the depth render (section 6's Layering row, "a depth render of the folded shirt shows the expected layer count") is dropped from Gate B. Heights per layer count are still reported, Phase D randomizes a height scale and offset in its observations, and the hardware phase compares them with real folded-shirt captures. The vertex bar of the same row stays. See [decision 036](decisions/036-connor-answers-gate-b.md).
> - **4 Dec 2026, Connor:** Gate B's "Parity" bar (section 6) stays: flex is built into Simulo's worker (vertex streaming, the bending repairs, the collision patches) and parity is measured there. The expert's ≥ 90% gate (section 8) stands. *The agent's reading of his decision, not his words (decision 036, "What does not move"): no other bar moves.* See [decision 036](decisions/036-connor-answers-gate-b.md).
> - **5 Dec 2026, Connor:** the training cloth (section 6) is MuJoCo flex `emp256_m0.5_2k_mu_mem256`: the Gate B cloth `emp256_m0.5_2k` with cloth–cloth contacts at contact dimension 3, so decision 026's μ 0.404 acts, elliptic cones, and a 256 MB MuJoCo arena. Gate B is re-run on it as amended on 4 Dec (decision 036), and its parity result comes from this cloth, on the `gateB_parity` seeds. Phase D's script work toward the expert's ≥ 90% gate is done on it. See [decision 037](decisions/037-connor-answers-fold-rate.md).
> - **5 Dec 2026, Connor:** Gate B's layering bar (section 6) reads: under 1% of vertices inside another layer after each side fold, as written, and "a 2% mean" after the hem fold (read as a mean under 2%, the agent's reading in decision 037), each on the mean over the fold episodes, with the per-episode counts reported. See [decision 037](decisions/037-connor-answers-fold-rate.md).
> - **7 Dec 2026, Connor:** Gate B's stability result on the training cloth `emp256_m0.5_2k_mu_mem256` (section 6) stays FAIL on record (1,997 of 2,000; 3 fold episodes rest at 1.306–1.322× against < 1.3×) and is waived for that cloth only; any other cloth still has to pass the bar as written, and the bar does not change. Phase D (section 8) flags every expert and DAgger episode with any edge over 1.3× at rest (he wrote "over 1.3x"; *read at Gate B's own boundary, at or over 1.3×: the agent's reading, decision 043, not his words; marked 7 Dec 2026*), leaves flagged episodes out of training, and stops and asks if more than 1% are flagged. See [decision 043](decisions/043-gate-b-training-cloth-waiver.md).
> - **7 Dec 2026, Connor:** S3 (section 1) gains a pinch exception besides the scoop's: "the tips may touch, up to 3 mm deep, from touchdown to lift-off at the pick spot, staying within 5 mm (horizontal) of where they touched down. No contact while carrying." It is his answer 2: option (b) of decision 045's question, "but including the wait". The scoop's exception and the rest of S3 stay as written. *The agent's readings, not his words (decision 047): no contact at the place spot either; "the tips" are the gripper's sprung fingertip geoms; touchdown and lift-off are events per arm and step, and "carrying" starts once the carry has moved the jaw's grasp point 5 mm horizontally, so lift-off must come before that; the 3 mm is decision 031's C2 press reading; the 5 mm is each fingertip contact point's horizontal distance from where it was at touchdown.* See [decision 047](decisions/047-connor-answers-7dec.md).
> - **7 Dec 2026 (about 12:40), Connor:** the pinch exception's 5 mm, his answer A: "The 5 mm rule is about dragging the jaw, not the jaw's own stroke. The fixed finger stays within 5 mm of touchdown; the moving finger may travel along the closing direction and drift no more than 5 mm in any other direction; both tips stay within 3 mm depth." It replaces the last reading above for the moving finger. *The agent's readings, not his words (decision 048): the fixed finger is the lower one, the moving finger the upper one on the slide; its drift is read in the table plane, less the component along the slide's axis at that step.* See [decision 048](decisions/048-executor-pinch-rule.md).
> - **7 Dec 2026, Connor:** spec 8's expert reads the whole cloth mesh, not only the labelled keypoint vertices (decision 042, option 6: "Accept."). Its runs also "report how often the expert picks a point the camera can't see (under another layer); the student can't learn those." *Reported, not gated, and read from decision 008's camera: the agent's readings (decision 047).* Which of spec 8's two policies is trained is not changed. See [decision 047](decisions/047-connor-answers-7dec.md).
> - **7 Dec 2026, Connor:** spec 9 (E2): "Have the bridge report its dead-man setting, and have the two-arm panel refuse to start above 450 ms." This is a wire-protocol change he approved, so E2's "Protocol changes bump the protocol version" applies. The bridge's 700 ms default (section 3) and a single arm's behaviour are unchanged by it. *Built 7 Dec 2026 (robot-sim PR #65, decision 039.18): the bridge's protocol is v4 and the client's minimum stays 3, so a single arm still pairs with a v3 bridge; a two-arm group refuses a bridge that reports nothing.* His other answers on the real-robot stack (decision 039's questions and robot-sim PR #59's) are listed in [decision 047](decisions/047-connor-answers-7dec.md).
> - **7 Dec 2026, Connor:** spec 7's gripper (decision 031's six questions):
>   - C5: "Printed basis; accept the overrun, since the wrist only goes from 0.111 to 0.116 of stall. Weigh the printed jaw on the bench." On that basis this gripper is over C5's 20% (+65% on decision 031's print estimate), and he accepts the overrun for it. C5's text and its wrist bar are unchanged.
>   - The slide gripper: "Use the slide in Phase C, Phase D and Simulo. Keep 0.1 kg and limit closing to the servo's no-load speed."
>   - The pads (R4's durometer): "Accept 95A for the first print, as long as Gate C's sim uses the printed pad's friction. Design and price the silicone pad before the hardware phase."
>   - The lower z-blades and thick bundles: "Keep the 1.0 mm blades and lower the gripper servo's torque limit so tip force tops out near 10 N. That puts the blade near 0.6 of buckling and also caps thick bundles. Only if Gate C's sim grasps hold at that force; otherwise report back." C4's 5–15 N range is unchanged.
>   - Gate C's sim grasps: "Agreed: gate with the randomization off and report both." This is Gate C's protocol as written on 4 Dec ([decision 031](decisions/031-cloth-gripper.md), Gate C protocol; [experiments](paper/experiments.md), Gate C). No bar moves.
>
>   See [decision 047](decisions/047-connor-answers-7dec.md).
> - **7 Dec 2026, Connor:** section 4's diagram, lost when the spec was exported, is the file he supplied as the original, unchanged ("The original is attached (pipeline-diagram.svg)"): [`pipeline-diagram.svg`](pipeline-diagram.svg). The paper uses a copy with its "two stale labels" updated ([`paper/pipeline-diagram.svg`](paper/pipeline-diagram.svg)). *Later on 7 Dec 2026 a third label of the copy, "Simulo: policy and executor", was updated to "Policy in Simulo, executor in Python": made in his place, not his words (decision 047, answer 20).* See [decision 047](decisions/047-connor-answers-7dec.md), answer 20.

# Bimanual T-shirt folding: ultracode spec

Dec 1, 2026 · @Connor

This spec takes two AM-ARM200 arms from single-arm Simulo to a T-shirt folding policy trained only in simulation and run on the real arms with one ZED Mini. It is written for Claude Code ultracode across two repos: `bimanual-fold` holds the rig, training, hardware code and records, and `robot-sim` takes Simulo changes on a dedicated branch the agent never merges into `main`. Most plumbing already exists (task packages and runners from T1, the reach sim-to-real loop from T2, the bridge, Simulo's depth cameras, `END-EFFECTOR-REQUIREMENTS.md`), so the run extends it rather than starting over.

All design and simulation work comes first; everything that needs the physical arms waits for one hardware phase at the end (section 11). To hand it over, export this doc as Markdown and paste it after the design-phase prompt in section 13.

## 1. Goal and finish line

Done means a policy trained only on simulated data folds a T-shirt in 80% of held-out Simulo episodes and in at least 7 of 10 trials on the real arms.

**Task**

- **Start state (Tier 1, required):** one T-shirt of the measured size lies flattened on the table, front up, in the orientation the placement study picks (default: collar away from the arms). Position varies ±8 cm and yaw ±20° around the nominal pose, with natural wrinkles and at most one sleeve or corner tucked under.
- **Target fold, three steps:** left side and sleeve to the centre line, right side and sleeve to the centre line, then hem up to the collar. The result is a rectangle about one third of the flat width and half the flat length.
- **Tier 2 (reported, stretch):** the shirt is dropped from 20–30 cm into a random crumpled state. The policy may flatten it with pick-and-place moves before folding.
- **Sim success:** the folded footprint matches the target rectangle with IoU ≥ 0.70 in the shirt's starting frame, covers ≤ 40% of the flat footprint, no vertex hangs off the table, and the policy finishes within 12 steps.
- **Real success:** the same footprint test, computed from the final ZED Mini observation, plus a top-down photo. The independent verifier (section 10) confirms every verdict.

**Gates**

| Gate | Where | Pass bar |
| --- | --- | --- |
| S1 Tier-1 fold | Simulo, 50 held-out seeds, full randomization | ≥ 80% success |
| S2 Tier-1 fold | Headless native, 500 held-out seeds | ≥ 80%, and within 10 points of S1 |
| S3 Safety | Every sim evaluation episode | No arm–arm contact; no arm–table contact except the lower fingertip during a scoop; servo torque ≤ 60% of stall; no joint-limit hits |
| R1 Real fold | Real arms, calibration shirt, 10 trials | ≥ 7/10, and no e-stop caused by the system |
| R2 Real fold, unseen shirt | Real arms, second shirt of similar size, 10 trials | Reported |
| T2 Crumpled start | Simulo, 50 held-out seeds | Reported (stretch: ≥ 50%) |

Held-out seeds are fixed in a committed file before any training and are never trained on. S1, S2, S3 and R1 decide whether the project is done; R2 and T2 are reported. Phase gates (A to E) sit in their own sections.

## 2. Fixed constraints

The arms stay stock except for new grippers, the camera can sit anywhere that needs no added actuator, and the agent buys nothing.

- **Arms:** two AM-ARM200, 6+1 DoF, 52 cm reach, 1 kg payload. STS3095 servos drive shoulder pan, shoulder lift and elbow; 12 V STS3215 (1:345) servos drive wrist flex, wrist yaw, wrist roll and the gripper. Each arm has its own Waveshare bus controller and 12 V supply ([AM-ARM](https://github.com/liyiteng/AM-ARM), `public/models/am-arm200/profile.json` in `robot-sim`).
- **Hardware on hand:** one arm is built. Connor builds the second in the hardware phase, so everything before it runs in sim and against mock hardware.
- **Allowed changes:** new gripper jaws on the existing gripper servo (ID 7, same bus), and a camera mount anywhere: on a gripper, or on a separate fixed platform built from printed parts or off-the-shelf hardware. Nothing may move the camera except an arm it rides on; no added actuators. Links, servos, wiring, controller boards and bases do not change.
- **Work surface:** the arms and the shirt share one flat surface, a floor or a table; "table" in this spec means that surface. Base positions are free and chosen in Phase A, and Connor reproduces them with a printed paper template.
- **Camera:** one ZED Mini: stereo RGB, 63 mm baseline, depth from 0.1 m, 62.9 g, 124.5 × 30.5 × 26.5 mm ([datasheet](https://www.mouser.lt/datasheet/2/1520/StereoLabs_ZED_Mini_Datasheet-3401337.pdf)). Its RGB images may be used; it is the same camera.
- **Depth on the Mac first:** Stereolabs does not support macOS ([forum](https://community.stereolabs.com/t/zed-camera-on-mac/10619)), but the camera works as a UVC device that streams unrectified side-by-side images ([Stereolabs](https://support.stereolabs.com/hc/en-us/articles/360011949914)). Default: our own stereo matching on the Mac. Fallback: Connor's NVIDIA Linux laptop runs the ZED SDK and streams depth to the Mac.
- **Gripper sensors:** up to $200 in total for both grippers, only if Phase C shows they raise success. Connor buys them; the agent recommends parts with vendor links.
- **Fabrication and parts:** FDM prints (PLA or PETG, TPU pads) and common M2/M3 fasteners. Other gripper parts total ≤ $25. The camera platform may use printed parts and off-the-shelf hardware. Every bought part goes in a BOM with a fetched price, and Connor approves before buying.
- **Compute:** the M5 Pro MacBook for all simulation and training. The NVIDIA Linux laptop is only the camera fallback. No cloud spending.
- **No purchases:** never order, add to a cart, create vendor accounts or request quotes. Vendor pages are for prices and datasheets only.
- **Training data:** simulation only. Real data may calibrate the cameras, arms, servos, cloth material and depth pipeline, but never trains the policy.

## 3. Repos, branches and working rules

Rig designs, project code, training, hardware code and records go in [`bimanual-fold`](https://github.com/Gaelium/bimanual-fold); Simulo changes go in `robot-sim` on the dedicated branch `feat/bimanual-fold`. Connor merges that branch into `main`; the agent never does.

**Branches and layout**

- **`bimanual-fold` (primary; empty today and public).** Each work item gets its own branch and a PR into `main`; a fresh reviewer subagent reads it, then the agent merges it. Commit no secrets, keys, pairing codes or personal data.
- **`robot-sim`.** Work in a separate worktree. Each item goes on `bf/<item>` with a PR into `feat/bimanual-fold`, read by a fresh reviewer subagent (`cloth-reviewer` for cloth changes) before it merges there. One draft PR from `feat/bimanual-fold` into `main` stays open for Connor with a running summary.
- **Pinning.** `bimanual-fold` records the `robot-sim` commit behind every result, so results reproduce before Connor merges.
- **What goes where.** `robot-sim` gets general Simulo capabilities only: several robots per project, the training cloth backend, step-level image policies, the two-arm real-robot stack, a real-camera observation source and the ZED Mini camera model. Everything specific to this rig goes in `bimanual-fold`.
- **Bridge.** Edit it in `robot-sim/packages/robot-sim-bridge/` only. The public `robot-sim-bridge` and `ogc-cloth` repos are generated from `robot-sim`; never edit them or run the snapshot scripts.
- **`bimanual-fold` layout:** `hardware/` (gripper, camera platform, BOMs), `models/` (rig URDF/MJCF, servo profiles, task package), `training/` (expert, data, training, evaluation), `real/` (camera service, calibration, trial runner), `docs/` (spec, rules, journal, decisions, hardware procedures, reports, `paper/`, `video/`), `figures/`, `experiments/registry.jsonl`, `media/`.

**Working rules** (save as `docs/RULES.md` in `bimanual-fold` and point its `CLAUDE.md` to it; `robot-sim` work also follows that repo's own `CLAUDE.md`)

- **This spec is the approved plan.** It satisfies the `robot-sim` rule to plan first and wait for approval. Write a decision record for each real choice and keep going.
- **Repo rules still hold:** the code and testing standards in `robot-sim`'s `CLAUDE.md`, the invariants in `src/cloth/CLAUDE.md` for any OGC change, pnpm only, pinned versions, no new dependency without a stated reason.
- **Single-robot behaviour does not change.** Every existing `robot-sim` test passes unchanged and every frozen `*.mujoco.test.ts` number stays.
- **Test before fix.** A failing test exists before any fix or tuning change.
- **Never weaken a gate.** Thresholds, held-out seeds, randomization ranges, the depth pipeline and the success metric are frozen once set. The one planned change is the hardware-phase refit, which replaces priors with measurements, gets a decision record, and re-runs every sim gate. Never special-case evaluation seeds.
- **No privileged state at test time.** The deployed policy and executor see only what the real robot has: the ZED Mini capture, joint readings and gripper feedback. Simulator ground truth is for the expert, labels and metrics.
- **No invented numbers.** Specs, masses and prices come from fetched pages or measurements, cited. Priors used before a measurement exists are cited and labelled as priors. Unknowns are marked UNVERIFIED.
- **Hardware last.** Nothing waits on hardware mid-run. Build real-robot software against mock hardware and replayed camera frames.
- **Real hardware only with Connor present.** Never command the real arms outside a hardware session Connor has started. Keep the bridge's torque cap (0.6), 700 ms dead-man and slew limits at their defaults or stricter.
- **Record for the video and the paper as you go** (section 10). Nothing is reconstructed afterwards.
- **Say what was not verified.** Every session ends with a journal entry: what was done, what passed, what was not checked.

**Stop and ask** when:

- a gate still fails after its phase's fallback (report the numbers and what was tried);
- anything needs money: parts beyond the stated budgets, cloud compute, paid services;
- a change would alter single-robot behaviour or a frozen test number;
- native and Simulo success differ by more than 10 points;
- this spec conflicts with the code or `CLAUDE.md` in a way it does not settle.

Physical steps are never stops mid-run; they all wait for the hardware phase. When everything that can be done without hardware is done, stop with the hardware kit ready (section 11).

## 4. Pipeline at a glance

![Pipeline: the sim trains one policy; the same policy and executor drive the real arms](pipeline-diagram.svg)

*Restored 7 Dec 2026: the diagram Connor supplied as the original, unchanged ([`pipeline-diagram.svg`](pipeline-diagram.svg)), in place of the placeholder "&#91;embedded content: pipeline · sim training to the two-arm real loop\]" left when the spec was exported. Its labels are as supplied; the paper's copy updates two of them ([decision 047](decisions/047-connor-answers-7dec.md), answer 20), and since later on 7 Dec a third, "Simulo: policy and executor", to "Policy in Simulo, executor in Python" (decision 047, answer 20: made in Connor's place).*

Simulo is the hub: in sim mode it reads the simulated camera, in real mode the camera service, and the same commands drive the sim twin and, through the mirror, both real arms.

## 5. Phase A: Two arms in one scene

Simulo loads only `robots[0]` today (`src/store/projectStore.ts`, `src/pages/SharePage.tsx`), so Phase A makes a project hold several robots, each with its own model, base pose, servo profile and calibration.

1. **Right arm.** Use a right-arm AM-ARM200 model from the upstream AM-ARM repo if one exists; otherwise mirror the left URDF. Names become `right_*`, and mirrored meshes, axes and signs are checked joint by joint. Add a right-arm servo profile (IDs 1–7 on its own bus) in `bimanual-fold/models/`.
2. **N robots per project.** The worker composes every robot in `project.robots` into one MuJoCo model with unique name prefixes. Stores, renderer, inspector, controller API, `PolicyRunner`, sensors and exporters address robots by id. Save, reload, `.robot-sim.zip` and the training package round-trip two robots.
3. **Rig and example.** The rig model (both arms, grippers, camera platform, work surface) and the task package live in `bimanual-fold/models/`. The `robot-sim` branch loads them and adds a "Bimanual T-shirt fold" example with park poses and, once Phase B lands, the cloth.
4. **Placement study.** Choose base positions on the flat surface by reachability over the fold keypoints of the target shirt sizes in the Tier-1 placement zone. Output a placement drawing and a 1:1 printable template.
5. **Camera placement.** Default: the ZED Mini on a fixed platform above the work surface, seeing the whole placement zone while both arms are parked. Choose its pose in sim for coverage, occlusion by the arms, depth accuracy at the working distance, and clearance from both arms' paths. A gripper mount stays allowed if the study shows it is better.
6. **IK and executor groundwork.** Per-arm IK for top-down and scoop grasps at a commanded yaw, joint limits, and an arm–arm collision check. It must run headless and in Simulo: one implementation, or two with a parity test.

**Gate A**

- Every existing test and frozen number is unchanged.
- A scripted two-arm motion gives identical joint trajectories after save, reload, export and re-import; native replay matches WASM within the existing T1 identity tolerance.
- An e2e test shows both arms tracking scripted trajectories in Simulo, and the collision check rejects a planned arm–arm collision.
- The reachability report shows every Tier-1 keypoint reachable by at least one arm with a top-down grasp, the hem fold reachable by both arms, and the camera covering the placement zone with both arms parked.

## 6. Phase B: Cloth you can train on

Training needs a simpler, faster cloth backend: the OGC demo shirt (about 2,200 vertices) runs at roughly 0.33× real time in Chrome and still halts in documented scenes (`docs/cloth-audit.md`). Its panels are also only about 18 × 22 cm (`src/cloth/shirtPreset.ts`), far from a real shirt.

**Approach**

- **Leave OGC alone.** It stays as the high-fidelity viewer and its tests stay green. The training cloth is a separate backend behind a shared cloth interface.
- **Bake-off, in this order; take the first that passes Gate B:**
  1. **MuJoCo flex.** A 2-D `flexcomp` shell, with the `flexvert` equality and implicit flex integration added in MuJoCo 3.5 ([changelog](https://mujoco.readthedocs.io/en/3.5.0/_sources/changelog.rst.txt)). Simulo's WASM package wraps MuJoCo 3.7.0 and Python pins 3.7.0, so one MJCF serves the browser and native training. Two-way arm coupling and rendering come free, and MuJoCo Warp supports flex apart from two settings if a GPU is ever approved ([MJWarp](https://mujoco.readthedocs.io/en/3.7.0/_sources/mjwarp/index.rst.txt)). The worker must stream flex vertices to the renderer.
  2. **XPBD in WGSL.** Stretch and bend constraints with particle self-collision on a hash grid, reusing `clothBridge.ts` and the Dawn headless path in `training/cloth-headless/`.
- **Grasping by attachment.** On close, vertices inside the real jaw volume (from Phase C) attach to the jaw; geometry decides which layers are caught; release detaches. Randomize miss and slip rates widely until the hardware-phase grasp test measures them.
- **Garment generator.** A parametric T-shirt: front and back panels sewn at shoulders and sides, sleeves, collar opening, 1,000–2,000 vertices. It labels keypoint vertices (shoulders, sleeve tips, armpits, hem corners, collar). Randomize size ±10% around the target shirt size, proportions and material; the hardware phase pins the size to Connor's measured shirts.
- **Material priors, then a real fit.** Until the hardware phase, use cited published values for cotton-jersey T-shirts with wide randomization. In the hardware phase, fit stretch, bend, damping and friction to Connor's measurements (section 11), then set ranges to the fit ±30% unless the measured spread says otherwise.
- **Two modes.** Floating grippers (kinematic jaws following the executor's Cartesian paths, no arms) for fast data generation; full arms for every gate.

**Gate B** (M5 Pro)

| Check | Pass bar |
| --- | --- |
| Stability | 2,000 randomized episodes (drops, pick-and-place, all three folds) with no NaN, explosion or solver halt; worst edge stretch < 1.3× at rest |
| Layering | After each fold, < 1% of vertices inside another layer; a depth render of the folded shirt shows the expected layer count |
| Headless throughput | ≥ 500 floating-gripper Tier-1 episodes per hour across all cores |
| Browser | The two-arm fold scene runs at ≥ 0.5× real time in Chrome |
| Parity | Same seeds and actions: Simulo and headless outcomes agree on ≥ 90% of 50 episodes |
| Real fit (hardware phase) | Sim matches the measured hang sag within 1.5 cm RMS and the bending length within 20% |

**Fallback:** if neither candidate passes, stop and ask with the measured numbers. Do not lower a bar.

## 7. Phase C: Cloth gripper and sensors

Each arm gets a new parallel-jaw gripper designed in [build123d](https://github.com/gumyr/build123d), driven by the same STS3215 (ID 7). It must meet R1–R8 in `END-EFFECTOR-REQUIREMENTS.md` plus the cloth requirements below. The 12 V STS3215 reports position, load, temperature and voltage to the bridge, and gives 30 kg·cm stall and 10 kg·cm rated torque ([DFRobot](https://www.dfrobot.com/product-2962.html)).

**Cloth requirements**

- **C1 Slide-and-pinch tip.** The lower finger ends in a wedge ≤ 1.5 mm thick at the tip, 10–15° included angle. It slides under one layer of a T-shirt lying on the table without snagging, and the upper finger pinches down onto it.
- **C2 Give into the table.** Pressing the tip 3 mm below nominal table height must not stall the gripper or wrist servos. Use a printed flexure, a spring or a compliant pad.
- **C3 Pads.** TPU or silicone, µ ≥ 1.2 against cotton, closing fully to 0 mm through pad compression.
- **C4 Grip force** 5–15 N at the pads under the bridge's torque cap.
- **C5 Weight.** No more than today's jaws plus 20%. Wrist servos stay under 60% of stall in every simulated fold.
- **C6 Printable.** FDM, no supports on functional faces, M2/M3 fasteners; print orientation and settings in the README.
- **C7 Camera mount** (only if Phase A picks a gripper mount). Holds the ZED Mini by its two M2 holes and relieves strain on the USB-C cable.
- **C8 Sim model.** Primitive collisions (≤ 8 per link), visual meshes and inertia exported from the CAD, per section 3 of `END-EFFECTOR-REQUIREMENTS.md`.

Deliverables in `bimanual-fold/hardware/gripper/`: build123d sources, STEP and STL exports, a render of each part, a BOM CSV, assembly steps illustrated from the CAD, and URDF updates for both arms. Print only a design that has passed the sim checks in Gate C.

**Camera platform** (`bimanual-fold/hardware/camera-platform/`): a fixed stand at the pose Phase A chose, designed in build123d from printed parts and off-the-shelf hardware, with no actuators. It must not sway when the arms move, must keep clear of both arms' paths, and must re-mount the camera repeatably so its calibration survives. Its BOM, with fetched prices, goes to Connor for approval.

**Sensor decision**

- **Free baseline:** a grasp check from the STS3215's position and load after closing, separating empty, one layer and several layers.
- **Candidates within $200 for both grippers:** an optical presence sensor across the jaw gap (IR proximity or a small time-of-flight sensor), or a magnetic tactile pad in the ReSkin/[AnySkin](https://arxiv.org/html/2409.08276v2) style. A ReSkin fingertip has been used to count grasped cloth layers and steer the grasp ([Tirumala et al., 2022](https://arxiv.org/abs/2207.11196v1)).
- **Rule:** simulate each option's signal (presence, layer count, noise from datasheets and papers) and give the executor a check-and-retry. Compare Tier-1 success over 500 paired seeds. Recommend a sensor only if it beats the free baseline by ≥ 5 points with a 95% interval above zero, costs ≤ $200 in total at fetched prices, and reads over USB on the Mac.
- If one is recommended, the agent writes the reader firmware, the sim model and the hardware-phase test, and hands Connor links and prices at the end of the design phase so he can buy before the hardware phase.

**Gate C**

| Check | Pass bar |
| --- | --- |
| Sim grasps | 500 randomized grasps at edges, corners and folds: ≥ 95% capture; top layer only, when targeted, ≥ 85% |
| Servo load | Wrist and gripper ≤ 60% of stall across Tier-1 episodes |
| Bench (hardware phase) | 20 real pinch grasps on the calibration shirt: ≥ 18 succeed, no jams or overload trips |
| Sensor | Decision record with the paired comparison and a cost table |

## 8. Phase D: Folding policy

The policy is trained only in simulation by distilling a privileged expert into a vision policy that sees what the real robot sees. This follows FoldNet, where keypoint-driven synthetic demonstrations plus a keypoint-guided DAgger raised real closed-loop folding from 50% to 75% ([FoldNet](https://arxiv.org/html/2505.09109v1)).

**Observation**

- One ZED Mini capture per step from the fixed camera, with both arms parked out of view, plus joint states and gripper feedback.
- Policy input: a top-down grid aligned to the table, ≤ 6 mm per cell, covering the placement zone, with two channels: cloth mask and height above the table.
- Real: mask from the left RGB image (background subtraction against an empty-table capture; a segmentation model only if needed), height from stereo depth, both reprojected with the calibrated camera pose.
- Sim: Simulo already renders depth (`src/cameras`). Extend it, and the headless renderer, with the ZED Mini's intrinsics and a stereo-pair mode, then run the same depth pipeline as the real camera (Phase E1); the mask comes from the render. RGB channels are added only if they beat mask plus height in sim and on real captures.
- Why not depth alone: a flat shirt is a millimetre or two thick, near the depth noise floor. SimNet makes the same point about T-shirt folding with commercial depth sensors ([SimNet](https://arxiv.org/pdf/2106.16118)).

**Action and executor**

- One step is a bimanual pick-and-place primitive. For each arm: act or wait, pick point, grasp yaw, grasp mode (scoop along the table or pinch from above), place point and lift height. A "done" output ends the episode; the limit is 12 steps.
- The executor turns a step into IK trajectories with collision checks, runs them, releases, parks the arms and re-observes. The gripper check-and-retry from Phase C lives here.

**Expert and data**

- **Expert:** a scripted planner that reads keypoint vertices from the simulator, plans the three folds (plus un-tuck moves, and flattening moves for Tier 2), and re-plans after every step. It must reach ≥ 90% Tier-1 success in full-arm sim before any student training; it bounds the student.
- **Randomization:** shirt size and proportions, material (fit ±30%), table friction, start pose and wrinkles, camera pose error (cited priors until the hardware phase, then twice the calibration residual), depth and mask noise, servo tracking error, grasp miss and slip.
- **Data:** expert rollouts in floating-gripper mode first, then DAgger rounds (student acts, expert labels) until success stops improving. Save datasets in LeRobotDataset format if it costs little.

**Policies (train both, compare in sim)**

1. **Keypoint detector + planner:** a network predicts keypoints and their visibility from the grid; the expert's planning code runs on the predicted keypoints.
2. **Direct pick-and-place:** fully convolutional heatmaps over the grid (pick and place per arm, yaw bins), trained by imitation plus DAgger.

Ship whichever scores higher on S2 and report both. Train with PyTorch on MPS, export to ONNX, and run it in Simulo's worker. `PolicyRunner` gains a step-level mode with an image observation layout.

**Simulo panel:** randomize a start, run the expert or the policy step by step, overlay the observation grid and predicted actions, show the success metric, and batch-run held-out seeds.

**Gate D:** S1, S2 and S3 from section 1, with T2 reported. Also report ablations: no randomization, no DAgger, mask only, height only.

## 9. Phase E: Sim-to-real

Phase E lets Simulo drive both real arms at once and swaps the simulated camera for the real ZED Mini, with no change to the policy or the executor. Its software is built and tested against mock hardware in the design phase; calibration and trials happen in the hardware phase.

**E1 Camera pipeline** (built in the design phase, checked on real captures in the hardware phase)

- Capture the raw side-by-side stereo stream over UVC on the Mac with [zed-open-capture](https://github.com/stereolabs/zed-open-capture) or OpenCV. Rectify with the unit's factory calibration for its serial number.
- Depth from OpenCV SGBM as the baseline. Use a learned stereo model only if it runs on the M5 Pro in under 1 s per frame and beats SGBM.
- Simulate the stereo pair, not just depth: render left and right images at the ZED Mini's baseline and intrinsics, with randomized textures and lighting, and run the same matcher. Sim and real then share the pipeline from the images on. A noise model fitted to rendered depth is the fallback if stereo rendering is too slow.
- Accuracy bar on real captures at the working distance: empty-table plane residual ≤ 2 mm RMS, and a 10 mm step measured within ±2 mm. If raw stereo on the Mac misses it, switch to the ZED SDK on the NVIDIA Linux laptop streaming depth to the Mac, and re-check the sim against that pipeline.
- Ship it as a local camera service in `bimanual-fold/real/` with the bridge's loopback, pairing and origin rules. Simulo gets a generic real-camera observation source on the `robot-sim` branch.

**E2 Two arms in the real-robot stack**

- `realRobotStore` holds a profile, client and calibration per robot id; the hardware panel and calibration wizard handle both arms.
- Transport: two bridge processes (one serial port and WebSocket port each) or one bridge with two ports. Either way, a fault on either arm (thermal, overload, dead-man, disconnect) torques off both within 700 ms. Protocol changes bump the protocol version.
- Build and test it against the bridge's mock driver (`bridge/drivers/mock.py`) with two mock arms and injected faults. The one built arm is not touched until the hardware phase.
- Two WebSerial ports in one tab only if cheap; the bridge is the supported path for runs.

**E3 Calibration** (hardware phase; procedures in `bimanual-fold/docs/hardware/`)

- **Each arm:** the existing zero calibration, then gripper-tip error at 9 points of a printed grid; fit joint offsets if any error exceeds 5 mm.
- **Between arms:** both grippers touch the same 4 printed points to give the base-to-base transform.
- **Camera:** extrinsics from a printed ChArUco board on the work surface, cross-checked by gripper touches; residual ≤ 3 mm on the table plane.
- **Servos:** log commanded against measured trajectories and fit the sim actuators (gain, speed cap, deadband) until tracking error matches within 20%.

**E4 Real loop**

- Simulo switches the observation source between the sim camera and the camera service. The executor is unchanged: the sim arms follow commands as a twin, the mirror streams to both real arms, and each primitive waits for real joint readback within tolerance. Grasp checks use real gripper feedback.
- **Trial protocol:** a script draws a start pose from the Tier-1 distribution and overlays it on the live camera image. Connor places and flattens the shirt, steps back and starts the trial, and does not touch it until it ends. The power switch is the e-stop.
- **Logs per trial:** raw stereo frames, observation grids, actions, joint logs, gripper feedback, the final photo and the verdict.

**Readiness gate (design phase):** the whole real loop runs end to end against two mock arms and a replayed stream of rendered stereo frames, and an injected fault on either arm stops both.

**Gate E:** R1 (≥ 7/10) with R2 reported; both arms connected, calibrated and mirrored from Simulo under the full safety stack; and `docs/sim-to-real-gap.md` comparing failure categories per step in real and sim.

**Fallback if R1 fails:** check calibration residuals and the depth model on the failed frames; refit the camera pipeline and widen randomization where real data falls outside it; retrain in sim; run R1 again. If it still fails, report it as failed with the failure categories. Real data never trains the policy.

## 10. Recording, verification and report

Every number in the final report traces to a logged run, an agent that built and trained nothing checks the final gate numbers, and the run leaves enough raw material for a video and a paper without re-running anything. All records live in `bimanual-fold`.

**Record as you go**

- **Journal:** `docs/journal/YYYY-MM-DD.md`, one entry per session: goal, hypothesis, what changed, results with numbers, surprises, dead ends, what was not verified, next step. Link commits, run IDs and clips.
- **Decision records:** `docs/decisions/NNN-title.md` for each real choice (cloth backend, camera placement, depth pipeline, gripper design, sensor, policy type): options, evidence, decision, what would reverse it.
- **Experiment registry:** `experiments/registry.jsonl`, append-only. One line per training or evaluation run: run ID, both repos' commits, config hash, seeds, wall time, metrics, paths to logs and media.
- **Failures are kept** and logged like successes. They are the best material for both the paper and the video.
- **Trajectory logs** for every evaluation episode: cloth vertices at step boundaries, joint states and actions, so any episode can be re-rendered from any angle.
- **Fixed benchmark:** 5 fixed seeds and 2 camera angles, rendered at every training checkpoint and after every design change. Stitched together, they make the learning timelapse.
- **Milestone captures:** first two-arm motion, first simulated fold, each first gate pass, the first real fold, each notable failure.
- **Media:** `media/manifest.csv` lists every file with date, run ID, commits, scene, camera and a one-line caption. Curated clips go in Git LFS; raw footage stays outside the repo in a folder the manifest names, so LFS stays within GitHub's free quota.

**Video**

- `docs/video/shotlist.md` maps story beats to clips in the manifest: the goal and constraints; one arm becoming two in Simulo; the cloth solver that could not train and the bake-off that replaced it; gripper iterations as CAD renders and turntables; the learning timelapse; the first simulated fold; the hardware build; calibration; the first real fold; a failure reel; the final trials.
- `docs/video/script-outline.md` and narration notes are updated at every milestone, while the details are fresh.
- Capture as you go: Simulo screen recordings (Playwright video or canvas capture), native MuJoCo renders, CAD turntables, observation-grid and action overlays, sim and real side by side for the same trial, and the ZED left camera during every real trial. Connor films the hardware phase on his phone.
- Each milestone's journal entry names its three best new clips and one figure.

**Paper**

- `docs/paper/` gets a skeleton on day one: abstract, introduction, related work, system, method, experiments, results, limitations. Each section is filled as its phase finishes.
- Related work comes from a real literature search kept in `docs/paper/refs.bib`; every claim cites a source.
- Experiments are defined before they run: metrics, seeds, ablations (no randomization, no DAgger, mask only, height only, sensor or none, stereo render or noise model) and sim against real.
- Every number in the paper cites a registry run ID, and every figure comes from a script in `figures/` run on raw logs.
- Dataset and model cards describe the simulated dataset and the shipped policy.

**Verification and report**

- A fresh subagent re-runs S1 and S2 from clean checkouts of both repos and re-scores R1 and R2 from the trial logs and photos. Its findings go in `docs/verification.md`.
- `docs/report.md` holds the gate table with numbers and run IDs, the cloth, camera, gripper, sensor and policy decisions, the sim-to-real gap, open items, and what was not verified. The design phase ends with a first version of it.
- One command re-runs the sim evaluations; one regenerates every figure from the registry.

## 11. Hardware phase, at the end

All physical work happens in one hardware phase after the design phase. The design phase ends when every sim gate and the Phase E readiness gate pass and the hardware kit is ready; the agent then stops. Nothing physical is queued earlier.

**Hardware kit** (`docs/hardware/`): print files and BOMs for both grippers and the camera platform, the sensor recommendation, the placement template, build notes for the second arm, and a procedure for each session below with checklists and expected values.

1. **Build:** Connor builds the second arm, prints and assembles both grippers and the camera platform, buys and fits sensors if recommended, sets the arms on the template and mounts the camera.
2. **Measure** (no arms moving): weigh and measure the calibration shirt and an unseen second shirt, in solid colours that contrast with the surface; cantilever bending length, a two-point hang and the friction angle; ZED Mini captures of the empty surface, the flat shirt, a folded shirt and a calibration board; the camera's serial number.
3. **Calibrate:** the per-arm calibration wizard, grid touches, shared-point touches, camera extrinsics, servo-response logging, and the 20-grasp test per gripper.
4. **Refit and recheck** (the agent, with Connor nearby): refit the cloth, camera and servo models from the measurements, re-run every sim gate with the refit ranges, and retrain in sim if one fails.
5. **Real trials:** 10 on the calibration shirt and 10 on the unseen shirt, per the trial protocol in Phase E.

**Every session:** the power switch within reach, a clear workspace, the agent's speed caps active, nothing moving until Connor starts it, and a phone recording for the video.

## 12. Decisions confirmed

Connor confirmed these on 1 Dec 2026; the run treats them as settled.

- **Camera:** a fixed platform by default, from printed parts or extra hardware; no actuators move it.
- **Surface:** the arms sit on any flat floor or table, placed wherever Phase A finds best.
- **Depth:** raw stereo on the Mac; the ZED SDK on the NVIDIA Linux laptop only if the Mac pipeline misses the accuracy bar.
- **Repos:** `bimanual-fold` for the rig, project code and records; `robot-sim` on a branch for Simulo changes.
- **Hardware:** one arm exists today, and every physical test waits for the hardware phase.
- **Task:** Tier 1 is required; the crumpled start is a stretch goal.
- **Thresholds:** 80% in sim, 7 of 10 on the real arms.
- **Shirts:** a kids' or adult S T-shirt whose flat size fits the reach study, in a solid colour that contrasts with the surface.
- **Compute:** the M5 Pro only, no paid cloud.
- **Records:** everything needed for a video and a paper is captured as it happens (section 10).
- **Cloth sessions:** no other cloth work runs in `robot-sim` during this run, since it edits `src/cloth`, `src/physics` and `src/types/simulation.ts`.
- **Media:** curated clips in Git LFS, raw footage outside the repo.

## 13. Kickoff prompt

There are two prompts: the design phase starts now, and the hardware phase starts once Connor has the parts. Paste each into Claude Code with ultracode on, followed by this doc exported as Markdown.

**Design phase**

```text
Run the design phase of the bimanual T-shirt folding project as one
ultracode run. The spec follows this prompt. It is the approved plan: it
satisfies the robot-sim CLAUDE.md rule to plan first and wait for approval.
Write a decision record for each real choice and keep going.

Repos:
- bimanual-fold (empty, public) is the primary repo: rig designs, models,
  training, real-robot code and all records. Give each work item a branch
  and a PR into main; a fresh reviewer subagent reads it, then merge it.
  Commit no secrets, keys, pairing codes or personal data.
- robot-sim takes only general Simulo changes, in a worktree on branch
  feat/bimanual-fold. Put each item on bf/<item> with a PR into
  feat/bimanual-fold, read by a fresh reviewer subagent (cloth-reviewer for
  cloth changes). Keep one draft PR into main for Connor. Never merge into
  main.
- bimanual-fold records the robot-sim commit behind every result.

Setup: in bimanual-fold, save the spec as docs/SPEC.md and section 3's
rules as docs/RULES.md, point CLAUDE.md to them, and create the journal,
decision records, registry, media manifest, paper and video scaffolding
(section 10) before any other work.

What does not change:
- Hardware: two AM-ARM200 arms and one ZED Mini. Only the grippers change;
  the camera sits on a fixed platform or a gripper, never on an added
  actuator. Gripper sensors only if Phase C shows a gain of at least 5
  points, at $200 or less in total.
- Never purchase anything, place orders, add items to a cart, create vendor
  accounts or request quotes. Never spend money on cloud compute, storage or
  any paid service.
- The policy trains only on simulated data. Real data only calibrates the
  cameras, arms, servos, cloth material and depth pipeline.
- No privileged simulator state at test time. Gates, held-out seeds,
  randomization ranges and the depth pipeline are frozen once set; the one
  planned change is the hardware-phase refit. Never special-case
  evaluation seeds.
- Single-robot behaviour and every frozen robot-sim test number stay
  unchanged.
- Nothing waits on hardware. Use cited priors where measurements come
  later, and build the real-robot software against mock hardware. Do not
  touch the one built arm.
- Record for the video and the paper as you go; nothing is reconstructed
  afterwards.

Order of work: setup and scaffolding; Phase A; Phase B; Phase C; Phase D;
Phase E software and its readiness gate; the hardware kit (section 11).
Then stop.

Stop and ask earlier only if a gate still fails after its fallback,
anything needs money, a change would alter single-robot behaviour or a
frozen number, native and Simulo success differ by more than 10 points, or
the spec conflicts with the code.

Finish with a summary: each gate with its numbers and run IDs; the cloth,
camera, depth, gripper, sensor and policy decisions; every decision you
made in Connor's place; open PRs; the hardware kit and shopping list; the
best clips so far; and what you could not verify. If a gate fails after
real effort, report it as failed. A truthful partial result is the goal,
not a passing one.
```

**Hardware phase**

```text
Start the hardware phase of the bimanual T-shirt folding project. The spec
follows this prompt, and the design-phase results are in bimanual-fold
(docs/report.md and the journal). Connor is at the bench.

Walk him through the hardware kit in docs/hardware/ one session at a time:
build, measure, calibrate (section 11). Never command the arms unless
Connor has started the session. Then refit the cloth, camera and servo
models, re-run every sim gate, and retrain in sim if one fails; the policy
still trains only on simulated data. Run the real trials with Connor
present, film them for the video, and log everything as section 10 says.

Have a subagent that built and trained nothing verify the final numbers.
Then update docs/report.md, the paper draft and the video shot list, and
finish with the same summary as the design phase. A truthful partial
result is the goal, not a passing one.
```

## Sources

Repo facts come from `robot-sim` `main` at `0044766` (28 Nov 2026): `docs/cloth-audit.md`, `END-EFFECTOR-REQUIREMENTS.md`, `TRAINING-ROADMAP.md`, `docs/sim-to-real.md`, `src/cloth/shirtPreset.ts`, `src/store/projectStore.ts` and `public/models/am-arm200/`.

- [AM-ARM repository (AM-ARM200)](https://github.com/liyiteng/AM-ARM)
- [ZED Mini datasheet](https://www.mouser.lt/datasheet/2/1520/StereoLabs_ZED_Mini_Datasheet-3401337.pdf)
- [ZED Mini technical drawing (M2 mounting holes)](https://support.stereolabs.com/hc/article_attachments/27901442262551)
- [Stereolabs forum: ZED camera on Mac](https://community.stereolabs.com/t/zed-camera-on-mac/10619)
- [Stereolabs: using the ZED as a UVC camera](https://support.stereolabs.com/hc/en-us/articles/360011949914)
- [zed-open-capture](https://github.com/stereolabs/zed-open-capture)
- [MuJoCo 3.5.0 changelog](https://mujoco.readthedocs.io/en/3.5.0/_sources/changelog.rst.txt)
- [MuJoCo Warp documentation (3.7.0)](https://mujoco.readthedocs.io/en/3.7.0/_sources/mjwarp/index.rst.txt)
- [DFRobot: 12 V ST3215 servo](https://www.dfrobot.com/product-2962.html)
- [build123d](https://github.com/gumyr/build123d)
- [FoldNet (2025)](https://arxiv.org/html/2505.09109v1)
- [FoldNet++ (2026)](https://arxiv.org/pdf/2609.12433)
- [SimNet (Kollar et al., 2021)](https://arxiv.org/pdf/2106.16118)
- [Learning to Singulate Layers of Cloth using Tactile Feedback (Tirumala et al., 2022)](https://arxiv.org/abs/2207.11196v1)
- [AnySkin (Bhirangi et al., 2024)](https://arxiv.org/html/2409.08276v2)
