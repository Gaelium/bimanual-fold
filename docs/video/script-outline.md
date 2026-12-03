# Script outline

Updated at every milestone while the details are fresh. Each milestone's journal entry names its three best new clips and one figure.

1. **Cold open.** A real fold, or the best failure if no fold yet.
2. **The challenge.** Two low-cost arms, one camera, no real training data.
3. **Two arms in a browser simulator.** (Phase A)
   - 2026-12-02: Simulo holds two AM-ARM200s in one MuJoCo scene, addressed by robot id; the reach policy moves one arm while the other holds (stills in `media/clips/`, shot list beat 2). The story: joining the models was easy, making the second arm move exactly like the first was not (its base weld was anchored at the world origin, 35 cm away). Still missing: a two-arm motion clip, and the placement result, which waits for Connor (Gate A reachability, PR #5).
   - 2026-12-02: the first two-arm motion, on the rig model (decision 021): both arms take the hem corners to the collar line and park again, filmed from the rig's ZED Mini camera and a 3/4 view (`media/clips/first-two-arm-motion-*.mp4`, shot list beat 2). The story: the fold the camera study called impossible as a straight joint swing clears by 11 cm once the corners go straight up first; and the simulated servos sag enough to put the jaws on the table, which the safety gate S3 would count as a failure, so the executor's table margin is the next problem. Still missing: the same motion in Simulo, which needs robot-sim to load the rig manifest.
   - 2026-12-03: Phase A closes with Gate A PASS (report). The Simulo clip: two arms plan together, a grasp into the other arm and a swing through it are refused before anything moves, then both arms move (`media/clips/simulo-two-arm-plan-viewport.webm`, stock arms); the rig itself stands in Simulo (`media/clips/simulo-rig-example-viewport.png`). The story: the browser and native engines agree to 1.7e-7 rad on the rig's motion, but the scene they agree on is missing the rig's contact rules, so agreement is not correctness. Still missing: the rig itself moving in Simulo.
4. **Cloth you can train on.** The fast solver and why the high-fidelity one could not train. (Phase B)
   - 2026-12-03: Phase B's Gate B runs on MuJoCo flex and does not pass (decision 029): 1,999 of 2,000 randomized episodes stable, layering under 1% on average, 421 episodes an hour against 500, and a depth render that cannot count the folded layers. Best clips: the fold (`media/clips/gate-b-fold-persp.mp4`), the shirt sliding off the table (`media/clips/gate-b-drop-off-table-top.mp4`), the depth render beside the two layer counts (`media/clips/gate-b-depth-layers.png`). The story: the cloth is finally stable and its layers stay apart, and it is still not fast enough or flat enough; the bake-off's second candidate has not folded a shirt yet. Still missing: any cloth in Simulo, and the decision.
5. **A gripper for cloth.** Slide-and-pinch design and sensor decision. (Phase C)
6. **Teaching the policy.** Expert, distillation, DAgger, timelapse. (Phase D)
7. **Crossing to reality.** Camera pipeline, calibration, mirroring. (Phase E + hardware)
8. **Results.** Gates, failures, what's next.
