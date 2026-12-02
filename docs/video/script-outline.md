# Script outline

Updated at every milestone while the details are fresh. Each milestone's journal entry names its three best new clips and one figure.

1. **Cold open.** A real fold, or the best failure if no fold yet.
2. **The challenge.** Two low-cost arms, one camera, no real training data.
3. **Two arms in a browser simulator.** (Phase A)
   - 2026-12-02: Simulo holds two AM-ARM200s in one MuJoCo scene, addressed by robot id; the reach policy moves one arm while the other holds (stills in `media/clips/`, shot list beat 2). The story: joining the models was easy, making the second arm move exactly like the first was not (its base weld was anchored at the world origin, 35 cm away). Still missing: a two-arm motion clip, and the placement result, which waits for Connor (Gate A reachability, PR #5).
4. **Cloth you can train on.** The fast solver and why the high-fidelity one could not train. (Phase B)
5. **A gripper for cloth.** Slide-and-pinch design and sensor decision. (Phase C)
6. **Teaching the policy.** Expert, distillation, DAgger, timelapse. (Phase D)
7. **Crossing to reality.** Camera pipeline, calibration, mirroring. (Phase E + hardware)
8. **Results.** Gates, failures, what's next.
