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

- What happened: Connor shrank the start zone to ±2 cm and ±7.5° and counted pinches tilted down to 45° as reaching from above (decision 020). The study ran again on that zone (run `20261202-100023-A-arm-placement`). The arms now stand 72 cm apart, one on each side of the shirt, tucked under the sleeves. Exact inverse kinematics reaches every fold point and the two-handed hem fold on all 375 sampled starts. The printable template lost its PROVISIONAL banner.
- What surprised us: the gate passes, but the side folds are the weak spot. Each arm can carry its own side's hem corner across, and its shoulder on most starts. Both side folds together are possible on 82.4% of the starts; the misses are mostly the largest shirt turned away from an arm.
- Line for camera: "Shrinking where the shirt may lie moved the arms 30 centimetres closer, and the hem fold went from impossible to every time."
