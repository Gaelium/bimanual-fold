# Shot list

Story beats (spec section 10) mapped to clips in `media/manifest.csv`. Fill the clip column with manifest file paths as they are captured; "—" means not captured yet.

| # | Beat | What to show | Clips (manifest paths) | Status |
| --- | --- | --- | --- | --- |
| 1 | Goal and constraints | Two stock arms, one ZED Mini, a T-shirt; "sim-only training" title card | — | not captured |
| 2 | One arm becomes two in Simulo | Single-arm scene → two-arm rig; first two-arm scripted motion; where the two arms stand (placement study renders) | `media/clips/simulo-two-arm-viewport.png`, `media/clips/simulo-two-arm-left-policy-reach.png` (Simulo stills from `e2e/two-arm-app.spec.ts`; arms small in frame); `media/clips/placement-park-persp.png`, `media/clips/placement-reach-with_scoop-top.png` (native renders of the provisional placement, not Simulo); `media/clips/final-placement-top.png` (the final placement with the nominal and extreme shirt outlines, decision 020's zone); `media/clips/camera-platform-persp.png`, `media/clips/camera-zed-left-rgb.png`, `media/clips/camera-zed-left-depth.png` (the camera on its platform, and what it sees with both arms parked; decision 008); `media/clips/first-two-arm-motion-persp.mp4`, `media/clips/first-two-arm-motion-zed-left.mp4`, stills `media/clips/first-two-arm-motion-persp-carry.png`, `media/clips/first-two-arm-motion-zed-left-carry.png` (first two-arm motion: both arms take the hem corners to the collar line and park again, on the rig model's servos, from a 3/4 view and from the rig's ZED Mini left camera; no cloth; native MuJoCo renders, not Simulo; run `20261202-204552-A-two-arm-motion`, decision 021) | partly captured: native two-arm motion clip; no Simulo motion clip yet |
| 3 | The cloth solver that could not train | OGC shirt at ~0.33× real time and a halt (from `docs/cloth-audit.md` scenes) | — | not captured |
| 4 | The bake-off that replaced it | MuJoCo flex (and XPBD if run) side by side; stability and throughput numbers | `media/clips/first-fold-persp.mp4` (MuJoCo flex, floating grippers; decision 028); figure `docs/studies/flex-feasibility/full.png` (layering and throughput numbers) | partly captured: flex only, XPBD not run |
| 5 | Gripper iterations | CAD renders and turntables per iteration; sim grasp tests | — | not captured |
| 6 | Learning timelapse | Benchmark seeds × 2 cameras at every checkpoint, stitched | — | not captured |
| 7 | First simulated fold | Expert, then the policy, with observation-grid and action overlays | `media/clips/first-fold-top.mp4`, `media/clips/first-fold-persp.mp4`, stills `media/clips/first-fold-top-final.png`, `media/clips/first-fold-persp-final.png` (scripted floating-gripper fold, the expert's precursor; native MuJoCo renders, not Simulo) | partly captured: scripted fold only; no expert, policy or overlays yet |
| 8 | Hardware build | Connor's phone footage: second arm, grippers, camera platform | — | hardware phase |
| 9 | Calibration | Grid touches, ChArUco board, residuals on screen | — | hardware phase |
| 10 | First real fold | ZED left camera + phone, sim twin side by side | — | hardware phase |
| 11 | Failure reel | Sim and real failures, labelled by category | — | not captured |
| 12 | Final trials | R1 / R2 runs, verdict overlay | — | hardware phase |
