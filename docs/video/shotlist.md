# Shot list

Story beats (spec section 10) mapped to clips in `media/manifest.csv`. Fill the clip column with manifest file paths as they are captured; "—" means not captured yet.

| # | Beat | What to show | Clips (manifest paths) | Status |
| --- | --- | --- | --- | --- |
| 1 | Goal and constraints | Two stock arms, one ZED Mini, a T-shirt; "sim-only training" title card | — | not captured |
| 2 | One arm becomes two in Simulo | Single-arm scene → two-arm rig; first two-arm scripted motion; where the two arms stand (placement study renders) | `media/clips/simulo-two-arm-viewport.png`, `media/clips/simulo-two-arm-left-policy-reach.png` (Simulo stills from `e2e/two-arm-app.spec.ts`; arms small in frame); `media/clips/placement-park-persp.png`, `media/clips/placement-reach-with_scoop-top.png` (native renders of the provisional placement, not Simulo); `media/clips/final-placement-top.png` (the final placement with the nominal and extreme shirt outlines, decision 020's zone) | partly captured: stills only, no two-arm motion clip yet |
| 3 | The cloth solver that could not train | OGC shirt at ~0.33× real time and a halt (from `docs/cloth-audit.md` scenes) | — | not captured |
| 4 | The bake-off that replaced it | MuJoCo flex (and XPBD if run) side by side; stability and throughput numbers | — | not captured |
| 5 | Gripper iterations | CAD renders and turntables per iteration; sim grasp tests | — | not captured |
| 6 | Learning timelapse | Benchmark seeds × 2 cameras at every checkpoint, stitched | — | not captured |
| 7 | First simulated fold | Expert, then the policy, with observation-grid and action overlays | — | not captured |
| 8 | Hardware build | Connor's phone footage: second arm, grippers, camera platform | — | hardware phase |
| 9 | Calibration | Grid touches, ChArUco board, residuals on screen | — | hardware phase |
| 10 | First real fold | ZED left camera + phone, sim twin side by side | — | hardware phase |
| 11 | Failure reel | Sim and real failures, labelled by category | — | not captured |
| 12 | Final trials | R1 / R2 runs, verdict overlay | — | hardware phase |
