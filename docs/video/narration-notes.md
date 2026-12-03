# Narration notes

Dated notes written at each milestone: what happened, what surprised us, one line worth saying on camera.

## 2026-12-01 — kickoff

- The project starts with a rule that shapes everything: the policy never sees a real training example. Real data only calibrates.

## 2026-12-01 — where do the arms go?

- Each arm reaches straight down only in a ring 12 to 34 cm from its base, while a youth XS T-shirt shifted ±8 cm and turned ±20° covers a metre of table. No placement lets two arms reach every fold point from above.
- Beside a shirt that lies still, one arm could carry a hem corner up to the collar. But the base must stay clear of everywhere the shirt might lie, and that leaves no such spot from above, and almost none with tilted grasps. (Corrected 2026-12-02: the first note said no arm can do it alone; reach alone does not rule it out.)
- The best layout is not the obvious one: the arms face each other across the shirt, one past the hem and one past the collar.
- Line for camera: "The first study did not choose a placement. It proved the task as written does not fit these arms, and asked which rule to change."

## 2026-12-02 — one arm becomes two in Simulo

- What happened: Simulo now loads several robots into one MuJoCo scene, addressed by robot id, through rendering, the inspector, controllers, policies, saving and export (robot-sim PRs #46, #48, #49; decisions 009–018). Two AM-ARM200s stand 70 cm apart in the browser. The reach policy runs on one arm while the other holds.
- What surprised us:
  - Joining the two models was the easy part. Making the second arm move exactly like the first took a bug hunt: its base weld was anchored at the world origin, 35 cm away, and that lever arm bent its motion by about 4 milliradians.
  - Turning an arm on the table changes how it moves in MuJoCo, through the friction cone's orientation and a base that rests exactly on the ground.
  - Before this work, saving a two-robot project silently kept only the first robot.
- Line for camera: "The second arm was not the hard part. Making it behave exactly like the first was: its base was being held from a point 35 centimetres away."

## 2026-12-02 — the arms move in

- What happened: Connor shrank the start zone to ±2 cm and ±7.5° and counted pinches tilted down to 45° as reaching from above (decision 020). The study ran again on that zone (run `20261202-112528-A-arm-placement`). The arms now stand 72 cm apart, one on each side of the shirt, tucked under the sleeves. Exact inverse kinematics reaches every fold point and the two-handed hem fold on all 375 sampled starts. The printable template lost its PROVISIONAL banner.
- What surprised us: the gate passes, but the side folds are the weak spot. Each arm can carry its own side's hem corner across, and its shoulder on most starts. Both side folds together are possible on 82.4% of the starts; the misses are mostly the largest shirt turned away from an arm.
- Line for camera: "Shrinking where the shirt may lie moved the arms 30 centimetres closer, and the hem fold went from impossible to every time."

## 2026-12-02 — the first simulated fold, and the cloth that passes through itself

- What happened: MuJoCo's own cloth (flex) now holds the sewn shirt on a table, and two floating grippers fold it in three steps: each side to the centre line, then the hem up to the collar with both grippers at once. Over 50 random starts the scripted fold lands on the target rectangle 39 times, and 14 processes ran about 1,000 such episodes an hour, twice what Phase B needs (about 830 on the 10 processes allowed since the crash; decision 028).
- What surprised us:
  - MuJoCo gives a whole cloth only 50 contacts against a table and 50 against itself. Putting a tiny sphere on every one of its 1,500 points made each point its own contact pair, and the shirt stopped falling through the table.
  - The grippers first carried the pinched cloth like a flat patch, not folded over, and dragged the shirt 7 cm out of place. Letting the jaws gather the cloth into the gap, as real jaws do, fixed it.
  - The spheres stop points, not edges. After the hem fold about a fifth of the shirt's points sit inside another layer, where Phase B allows one in a hundred. MuJoCo's cloth passes the speed test and fails the layering test; the next candidate is a cloth solver with its own self-collision.
- Line for camera: "Every point of this shirt carries a sphere three millimetres across. That is what keeps it on the table. It is not enough to keep it out of itself."

## 2026-12-02 — the cloth that took the computer down with it

- What happened: re-running every cloth setting on 50 shirts each, one setting (stretchy cloth at a 1 ms step) blew up, as it always does. The scorer then drew the blown-up shirt on a 1 mm grid as large as the shirt had become: up to 327 km on a side (the largest request, 86 PiB, failed outright; smaller ones did not). Twelve processes asked for about 338 GB between them, the Mac ran out of memory and had to be restarted (run `20261202-131929-B-flex-grid`, kept in the registry as aborted).
- What changed: the scorer's grid is now the table, whatever the cloth does; the layering check and the renderer got the same treatment; every heavy job runs under a guard that kills it before it can take the machine.
- Line for camera: "The simulation exploded, which we expected. The ruler we measured it with exploded too, which we did not."
- Coda: the repeat ran for hours on a laptop nobody had plugged in. At 1% battery the Mac went to sleep in the middle of the second half, and on waking the new memory guard mistook the sleep's swap file for a runaway process and stopped the run. It was plugged in and run again, and twice as fast.

## 2026-12-02 — where the camera goes

- What happened: the camera study swept every ZED Mini resolution, heights of 70–120 cm and four pitches. Only one resolution and angle worked, HD2K straight down, and only from 94, 95 or 96 cm. The camera hangs at 94 cm, on a boom from a post beyond both arms' reach (decision 008, run `20261202-161451-A-camera-placement`). Gate A's camera check passes: with both arms parked, depth reaches every 5 mm cell of the placement zone.
- What surprised us:
  - The arms' old park poses hid a single cell of the zone, at the wrist. The arms now park standing upright beside their bases.
  - Feeding perfect rendered images to the stereo matcher still misses the depth bar by a tenth of a millimetre: when the table sits half a pixel between two disparities, the matcher snaps to whole pixels.
  - Strapping the camera to a gripper instead, from the highest poses the arms can reach while looking down, gets depth on at most 22% of the fold area.
- Line for camera: "Out of 816 places to hang the camera, exactly three worked, all within two centimetres of each other."


## 2026-12-02 — the first two-arm motion

- What happened: the whole rig is now one model: both arms where the template puts them, the table, a stand-in for the camera post, and the ZED Mini itself, looking down from 94 cm (decision 021). Both arms leave park together, take the two hem corners of a shirt drawn on the table, carry them over to the collar line, let go, and park again. The plan checks every 10 mm of the way that the arms keep 1 cm apart, stay above the table and clear of the camera post; they never come closer to each other than 4 cm. Then the same motion runs on the model's servos and is filmed from the camera that will watch the real arms (run `20261202-204552-A-two-arm-motion`).
- What surprised us:
  - The camera study had found this two-handed fold impossible as a straight swing of the joints. Lifting the corners straight up first and carrying them over in straight lines clears it by 11 cm.
  - The plan keeps the jaws 5 mm above the table, but the simulated servos sag under the arms' weight by 5–8 mm, and while moving the gripper trails its target by up to 2.6 cm. So both jaws end up touching the table where they let go of the corners, and the left one also brushes it just after it picks its corner up; the right one stays clear at its pick. In a safety-gate episode that is a failure: only a scoop's lower fingertip may touch the table. Before any gate run the executor has to keep a bigger margin, or correct for the sag, and the real arm will tell us how much it sags.
  - The block that seems to float beside each wrist is the gripper's own servo: the arm's CAD files attach it to the wrong link.
- Line for camera: "Two arms, one shirt-shaped target, and they never touched each other. They did touch the table, which the safety gate forbids, and that is the next thing to fix."

## 2026-12-03 — one arm becomes two in Simulo (Phase A closes)

- What happened: Gate A passed, every bullet as a registered run against one pinned robot-sim commit. In Simulo two arms now plan their motions together, and the planner checks the exact path the arms will follow, merged in time, before anything moves. Asked to reach into the other arm, it refuses: every one of 25 arm poses for that grasp collides. Asked to swing through it, it refuses again, because the path passes 7.3 mm from the other arm where 10 mm is required. The rig from this repo opens in Simulo as an example: both arms at their places, standing in park, the camera post above (runs `20261203-011017-A-e2e-bimanual-plan`, `20261203-011104-A-e2e-bimanual-rig-example`).
- What surprised us:
  - The browser's physics and the native physics agree to 1.7 ten-millionths of a radian over 19 seconds of the rig's two-arm motion (run `20261203-010739-A-native-replay-rig`), even in a scene where the arms' own wrist parts grind against each other.
  - That grinding is the surprise: robot-sim's recorder builds the rig without the rule that an arm's own parts never collide, so the wrist roll lags its command by up to 5 radians. Bit-for-bit agreement says the two engines agree; it does not say the scene is right.
  - Checking straight lines between poses would check the wrong path: in joint space Simulo's arms do not move in straight lines, because every joint moves at the same speed and stops when it arrives. The check follows that bent path (decision 024).
- Line for camera: "The planner said no twice before the arms moved once. That is what the second arm costs: every motion has to know where the other one is."

## 2026-12-03 — the cloth solver that could not train, and the bake-off that replaced it (flex fails Gate B; the bake-off moves to XPBD)

- What happened: Simulo's own cloth looks right but runs at a third of real time in the browser, too slow to train on. So a second cloth had to be found: MuJoCo's flex first, XPBD second, whichever passes Gate B.
  - Flex ran Gate B's 2,000 randomized episodes on the laptop: 1,000 three-step folds, 500 random pick-and-places and 500 drops. Every shirt had a different size, start and fabric.
  - Every episode stayed numerically stable. One dropped shirt slid off the table, which Connor ruled is not a failure: it is counted on its own.
  - On average, fewer than 1% of the vertices ended up inside another layer after each fold (0.26%, 0.34%, 0.82%).
  - But it ran 424 episodes an hour on 14 of the laptop's 15 cores, barely more than the 421 it managed on 10, against a bar of 500. Its physics step alone runs at a quarter of real time in the browser's engine, against a bar of half (runs `20261203-141839-B-gate-throughput`, `20261203-164259-B-gate-browser`).
  - XPBD could not be tested at all: it has no fold yet.
  - Flex did not pass Gate B, so the bake-off moves on to XPBD. XPBD has to learn to fold first; its Gate B will run the same 2,000 shirts.
- What surprised us:
  - The shirt that left the table looked like an explosion to the safety check. The table has no floor under it, so the shirt fell until the check stopped it at three metres. To tell a fall from a real blow-up, the record now checks the speed against free fall from where it was let go: 7.95 m/s against a limit of 8.28 (`media/clips/gate-b-drop-off-table-top.mp4`).
  - The folded shirts are puffy. A shirt folded into eight layers should be about 2 cm tall in this simulation, but the folded shirts stand 1–3 cm higher, so a camera counting layers by height reads about 16 where there are 8. Even read only by order (taller should mean more layers), the heights overlap from one count to the next: only 46% of the pixels sit closest to their own count's height (run `20261203-164016-B-gate-depth`, figure `docs/studies/gate-b/depth-order.png`).
  - On average the layers stay apart, but nearly one hem fold in four (230 of 1,000) still leaves at least 1% of the vertices inside another layer. Connor's answer reads the bar on the average, so that check passes.
  - More cores did not help: with 14 processes running, the average episode took 1.4× as long.
- Line for camera: "Two thousand shirts: folded, dropped, dragged. One fell off the table and that's fine. The rest came out stable, too puffy to count, and too slow for the browser."


