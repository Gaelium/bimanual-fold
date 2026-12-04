# 033 — Gripper grasp-check sensor: candidates, signal models, cost and the paired-comparison protocol

- **Date:** 2026-12-04
- **Phase:** C
- **Status:** Proposed. No sensor is recommended. The paired comparison that decides is written below and has not run. It needs Phase D's executor and expert.
- **Made in Connor's place:** yes. This record makes these choices: the design placeholders (pad, window and magnet positions, until decision 031's gripper sets them), the gap-gauge variant M2, the MLX90393 setting, when a check's layer profile is taken, the classifier and retry details (including its tie-break), the tuning rule, the tie rules, and the reading of the seed set (see "Seed set" below).
- **Commits / runs:** PR #19; commit `cdac2cb` (models, tests, priors, cost table) and, after review, `907dc70` (grasp-state timing, MLX90393 range, kNN tie-break). Characterization run `20261204-103357-C-sensor-signal-models` (tag `run/20261204-103357-C-sensor-signal-models`), which supersedes `20261204-093537-C-sensor-signal-models`. The paired comparison has no run yet.

## Context

Spec section 7, the sensor decision, asks for these candidates within $200 for both grippers:

- an optical presence sensor across the jaw gap (IR proximity or a small time-of-flight sensor);
- a magnetic tactile pad in the ReSkin/AnySkin style.

The rule is: "simulate each option's signal (presence, layer count, noise from datasheets and papers) and give the executor a check-and-retry. Compare Tier-1 success over 500 paired seeds. Recommend a sensor only if it beats the free baseline by ≥ 5 points with a 95% interval above zero, costs ≤ $200 in total at fetched prices, and reads over USB on the Mac."

Gate C's sensor row asks for a decision record with the paired comparison and a cost table.

Decision 001 sets the statistics. It assigns the reserved `validation` set (500 seeds) to "the 500-seed paired sensor study", and nothing may be tuned on it.

The free baseline is the STS3215 gripper servo the arm already has. After a close it reports its position and load.

This record covers four things: the candidates, their simulated signals, the executor's check-and-retry interface, and the cost table. It also fixes the paired-comparison protocol before anything runs. The comparison itself needs two things that do not exist yet:

- Phase D's executor;
- the expert, whose ≥ 90% bar on `validation` stands.

## Options

Each option comes with its total for both grippers at prices fetched on 2026-12-04, from `hardware/sensors/cost-table.csv`. Shipping and tax were not fetched.

1. **B0: STS3215 position and load (free, $0.00).** After a force-limited close, the jaw opening read in encoder ticks tells how much cloth lies between the pads, and the held load adds a little. No parts. Its weak point is the repeatability of the jaw gap from one stalled close to the next. That number is UNVERIFIED; the prior is 0.03–0.3 mm.
2. **O1: VCNL4040 IR proximity ($52.20).** One sensor per gripper sits in the moving jaw, behind a window recessed 2.8 mm (the peak of the application note's distance curve). It faces a dark printed pad on the fixed jaw. Cloth over the window raises the 940 nm reflectance from the dark pad's toward the cloth stack's. The risk: cotton's NIR reflectance by colour and the transmission per layer were not found in any fetched source (UNVERIFIED).
3. **O2: VL6180X time of flight ($70.20)** and **O3: VL53L4CD time of flight ($72.20).** They use the same window. With the jaws closed, both the cloth and the dark pad lie at the window's distance, so the range carries almost nothing; the return signal rate carries the reflectance. The rate noise is UNVERIFIED (neither datasheet states it).
4. **M1: magnetic pad ($89.85).** At two sites per gripper (4 and 14 mm behind the tip), a 2 × 1 mm N42 magnet sits in the printed lower pad, with an MLX90393 below it. The magnetometer reads the pad's indentation.
5. **A: AnySkin kit (characterized, price UNVERIFIED).** The same reading through a 2 mm soft magnetized silicone skin. The vendor page refused automated fetches (HTTP 403/429). The AnySkin project's own pages publish no bill of materials or price: neither [its site](https://any-skin.github.io/) nor its [GitHub repository](https://github.com/raunaqbhirangi/anyskin) (file tree read through GitHub's public API, 2026-12-04) has one, and the site's "Buy AnySkin" link is the same shop. So the option cannot pass the $200 rule unless a price is fetched first.
6. **M2: magnetic gap gauge ($68.05; added by this record).** It uses M1's parts arranged differently. A magnet goes in the fixed jaw, and one MLX90393 sits opposite it in the moving jaw. The field falls as cloth holds the jaws apart, so M2 measures the jaw opening at the fingertip: the baseline's quantity, without the servo's stall repeatability or the transmission's backlash.

Every sensor option adds an Adafruit QT Py RP2040 at each wrist. The page says: "Native USB supported by every OS - can be used as USB serial console". It also adds a Qwiic cable and a USB-C cable to the Mac. The QT Py presents a USB CDC serial port (`cu.usbmodem*` on macOS, as the AnySkin README documents for its QT Py kit). A reader in `real/` would take its lines, with no change to the bridge's wire protocol. `hardware/sensors/README.md` lists, for each option:

- what it reports;
- range, resolution, noise and update rate;
- size and mounting;
- interface;
- USB path;
- cloth evidence.

Each of those numbers carries its link there.

## Evidence

### Fetched sources (2026-12-04)

Datasheets and application notes:

- [VCNL4040 datasheet](https://www.vishay.com/docs/84274/vcnl4040.pdf) (84274 Rev. 2.0) and [AN84307](https://www.vishay.com/docs/84307/designingvcnl4040.pdf). Used: the 0–200 mm range, the noise floor ("typically just one or two counts"), offsets of 0 to several thousand counts, 4.85 ms per reading at duty 1/40, the Fig. 14 counts against distance (100 mA, 1T, 18% gray card; digitized, about ±10%) and the 18% reference reflectance.
- [VL6180X datasheet](https://www.st.com/resource/en/datasheet/vl6180x.pdf) (DocID026171 Rev 7). Used: 0–100 mm, 1 mm output, noise up to 2.0 mm (the prior's 1.0 mm lower end is a labelled prior: the datasheet gives only the maximum), offset up to 13 mm (recalibratable), convergence up to 15 ms.
- [VL53L4CD datasheet](https://www.st.com/resource/en/datasheet/vl53l4cd.pdf) (DS13812 Rev 8). Used: ±7 mm / ±6 mm over 1–100 mm with 90% of readings within, up to 100 Hz. Section 6.4 says the band includes "offset errors and output noise" and "part-to-part dispersion", so read as a reading noise it is an upper bound.
- [MLX90393 datasheet](https://www.melexis.com/-/media/files/documents/datasheets/mlx90393-datasheet-melexis.pdf) (revision 012). Used:
  - the setting GAIN_SEL 7, RES 2 on Z: 0.968 µT/LSB (Table 17) and an output range of ±22000 LSB, ±21.3 mT (Table 21; TCMP_EN 0). RES 0 at the same gain (0.242 µT/LSB, ±2^15 LSB) ends at 7.9 mT, below the ~14 mT rest field of both magnetic designs;
  - saturation onset 50 mT;
  - Z noise of about 2.5 µT at 4 ms and 1.2 µT at 14 ms conversion (Fig. 3, GAIN_SEL 7), at most 62.6–219.2 readings/s for those settings (Tables 19 and 20).
- [DFRobot ST3215](https://www.dfrobot.com/product-2962.html). Used: 0.088° resolution, load and position feedback, 1 ms update.
- The bridge's Feetech driver at robot-sim `4d71bb4` (`_LOAD_FULL_SCALE = 1000.0`) and `models/servos.json`.

Papers:

- [Tirumala et al. 2022](https://arxiv.org/abs/2207.11196v1). A ReSkin fingertip; kNN with k = 10 counts layers of 3–5 mm cloth. Per-class accuracy 1.000 / 0.999 / 0.866 / 0.478 for 0–3 layers, balanced accuracy 0.84 ± 0.06. On one layer, the tactile feedback policy succeeded 10/10, 8/10 and 7/10, against 6/10 for the open-loop baseline. Grasps were collected within ±2 mm of a height.
- [ReSkin 2021](https://arxiv.org/pdf/2111.00071v1). Under $30, 2–3 mm thick, five MLX90393s, about 400 Hz over USB; the elastomer drifts with compression cycles.
- [AnySkin 2024](https://arxiv.org/html/2409.08276v2). Field spread across skin instances: normalized std 0.12 / 0.10.
- [Dhawan et al. 2024](https://arxiv.org/pdf/2409.09849v2). DenseTact sensors count cloth layers at 98.21% by rubbing. They write that a static grasp "would not be effective for smooth-textured or thin materials".

Materials and magnets:

- [Ramaiah et al., KES](https://static.fibre2fashion.com/articleresources/PdfFiles/60/5963.pdf). Fabric A, single jersey: LC 0.341, WC 0.378, T 0.919 mm.
- [NC State TPACC](https://textiles.ncsu.edu/tpacc/comfort-performance/kawabata-evaluation-system). KES thickness is measured at 0.5 gf/cm².
- [Gent's relation](https://en.wikipedia.org/wiki/Shore_durometer). Gives 1.142 / 1.690 / 2.456 MPa at 30A / 40A / 50A.
- [supermagnete](https://www.supermagnete.nl/eng/faq/How-do-you-calculate-the-magnetic-flux-density). The on-axis field of a cylinder magnet; N42 Br 1.29–1.32 T from its [physical data page](https://www.supermagnete.nl/eng/physical-magnet-data).

### Signal models (`training/sensors/`, numbers in `models/sensors/sensor_priors.json`)

**Grasp state.** Every option reads the same backend-independent state. It has three parts:

- a **layer profile**: the layers between the pads on an 8 × 4 grid over a 20 × 20 mm pad, strips along the approach axis with strip 0 at the tip;
- the **grasp kind** (top-down or scoop);
- the backend's **jaw opening**, or None when the backend does not resolve contact, as with the attachment grasp.

`layers.profile_from_mesh` computes the profile from any cloth mesh in the TCP frame. It counts only triangles that touch the grasp's caught vertices.

- Scoop: rays along the closing axis count the layers directly.
- Top-down: rays along the approach axis count the sheets in the jaw volume. Each sheet is gathered into a fold as deep as half the width it spans (a geometric model, UNVERIFIED), which puts two layers between the pads.

**When the profile is taken.** The profile is fixed once per grasp, from the mesh at the moment the attachment grasp chooses its caught set, before the close gathers it (`layers.snapshot_at_close`, for both kinds). The close check and the lift check then read that profile while the attachment still holds the patch, and an empty profile after a miss or a slip (`GraspSnapshot.at_check`). The reason is decision 028's attachment grasp: what it does to the mesh after it chooses the caught set is not a picture of cloth between pads. The close gathers the held vertices onto the closed-gap line, and the lift carries them while the rest of the sheet hangs. Read directly, the deformed mesh gives these classes:

| Grasp | Mesh spacing 5 / 10 / 15 mm | When the caught set is chosen | After the gather | After a 50 mm lift |
| --- | --- | --- | --- | --- |
| Top-down, one flat sheet | 49 / 12 / 6 caught | ONE (2 layers) | SEVERAL (10 / 6 / 6 layers) | EMPTY (no cell covered) |
| Scoop, one flat sheet | 14 / 3 / 2 caught (tilt 0.6 rad) | ONE (1 layer) | ONE | SEVERAL / SEVERAL / EMPTY (a hanging model) |

These are synthetic flat sheets with decision 028's independent-set gather, run through the grasp's own code (`tests/test_sensors_layers.py`). On the garment mesh (1,473 vertices, about 15 mm spacing) with the real flex scene, a top-down pinch between the shirt's two layers reads ONE (2 layers) when the caught set is chosen and 6 layers after the gather. Taking the profile after the gather would have labelled and read the artifact: every checked arm would retry (`RETRY_HIGHER`) or re-plan (`REOBSERVE` after the lift) correct top-down grasps. Decision 028's grasp holds or releases its patch as a unit, so carrying the profile is exact within its own model. Its independent-set thinning and connect-slot cap choose which caught vertices the solver pins, not which cloth lies between the pads, so the snapshot counts every vertex inside the jaw volume.

The check's classes are sheets: EMPTY, ONE or SEVERAL.

**Pinch.** The pads are a Winkler bed: k = E/h per unit area, with E from Gent's relation at 30–50A (R4) and h = 2–3 mm. Each cloth layer is a spacer of compressed thickness t_c:

- t_c = t × TM/T0 × c;
- t comes from decision 026's range (0.43–1.23 mm);
- TM/T0 = 1 − 2 WC/(LC Pm T0) = 0.5175 for KES fabric A, with Pm = 50 gf/cm² UNVERIFIED;
- c ~ U[0.5, 1] (UNVERIFIED, because the pinch's 12.5–37.5 kPa is above KES's 4.9 kPa).

So t_c is 0.11–0.63 mm per layer. The jaws stop where the pads carry the grip force, F ~ U[5, 15] N (C4). One consequence is tested in `test_magnetic_pad_cannot_count_layers_under_full_coverage`: with the cloth over the whole pad, the pads' indentation is F/(kA) for any number of layers. Only the jaw opening carries the count. A pad that senses only its own indentation learns about layers where the cloth covers part of it.

**Readings.** All readings are differences from a per-episode tare: an empty close of each gripper at episode start.

- **B0:** the change in jaw gap is measured as ticks × mm per tick. The transmission is a placeholder, 45 mm per 90–270° of servo rotation (0.015–0.044 mm per tick), until decision 031 sets it. It leaves out a direct-drive jaw like the stock one (see "What would reverse it"). The noise is the stall repeatability, 0.03–0.3 mm log-uniform (UNVERIFIED). The load change is the stack × 0–0.05 per mm (UNVERIFIED), with noise 0.002–0.02 and a 0.001 quantum (the bridge's ±1000 scale).
- **O1:** counts = offset + gain × Fig. 14(d) × R/0.18 + noise, where:
  - d is the window recess, plus any gap between the cloth and the upper pad;
  - R is the stack's reflectance over the dark pad, by the two-flux adding rule R_n = R1 + T1² R_{n−1}/(1 − R1 R_{n−1});
  - R1 ∈ [0.1, 0.8], T1 ∈ [0.05, 0.5] and R_dark ∈ [0.02, 0.1] are all UNVERIFIED;
  - the gain is 0.7–1.3 (UNVERIFIED);
  - the noise is 1–10 counts (AN84307).
- **O2 and O3:** range to the target, with datasheet noise (VL6180X 1–2 mm; VL53L4CD 7/1.645 = 4.26 mm), and a return rate proportional to R/d² with 3–15% noise (UNVERIFIED). The VL53L4CD figure is an upper bound: it includes offsets and part-to-part spread that the tare removes, yet the model draws it for the tare and the reading alike, which penalizes O3. The datasheet gives no noise-only figure to split it with.
- **M1 and A:** the pad's indentation at each site moves the magnet toward the sensor; magnet and sensor are 3 mm apart at rest. The field is the on-axis formula. On top of it come:
  - the skin-to-skin gain spread (±12%, AnySkin);
  - drift (UNVERIFIED);
  - MLX90393 noise of 1.2–2.5 µT;
  - quantization at 0.968 µT;
  - clipping at the configured ±21.3 mT range. The datasheet states no behaviour beyond the range, so the clipping is an assumption. The run counts readings at the rail (`rail_fraction`).

  The field at rest is 14.0 mT (at most 15.9 mT at the largest remanence and gain spread). The models refuse a magnet geometry whose rest field could leave the range (`models.check_magnet_geometry`). A pad indented more than about 0.49 mm reads at the rail; at nominal parameters only loads concentrated on part of the pad reach that.
- **M2:** the field across the gap, with magnet and sensor 3 mm apart when the pad faces just touch. An empty close presses the pads into each other by up to 0.20 mm, where the field is at most 18.7 mT, inside the range. The field falls about 11.3 mT per mm there (derived), so field noise is under a micrometre of gap. The seating noise of 0.003–0.03 mm (UNVERIFIED) dominates.

**Check-and-retry interface** (`training/sensors/check.py`):

- After every close the executor calls `GraspCheck.check(features, kind)`. It returns `CheckResult(cls, confidence, posterior)`: the class, the winning posterior, and the three posteriors. These come from a kNN (k = 25) on standardized tared features, one classifier per grasp kind, as in Tirumala et al.
- Neighbours are ordered by squared distance, computed from the feature differences, and ties go to the earlier calibration row in collection order (a stable sort). Quantized readings, such as encoder ticks, tie often; under an unstable partial sort the tie order moved a balanced accuracy by about 0.002.
- `decide(result, policy, retries_used)` returns an action:
  - a confident EMPTY gives `RETRY_LOWER` (2 mm deeper), or `REOBSERVE` when the retries are used up;
  - SEVERAL when ONE was expected gives `RETRY_HIGHER`;
  - ONE when SEVERAL was expected gives `RETRY_LOWER`;
  - anything else, or confidence below τ, gives `ACCEPT`.
- Retries are capped at 2.
- After every lift, `after_lift` turns a confident EMPTY (a slip) into `REOBSERVE`.

The check sees only readings and the executor's own tare, never simulator state.

### Characterization (run `20261204-103357-C-sensor-signal-models`; not the paired comparison)

The run measures per-grasp accuracy on synthetic grasp states. The insertion depth, the covered width and how deep the lower sheets reach are all UNVERIFIED priors; the paired comparison takes profiles from the simulated cloth instead. Setup:

- calibration: 600 grasps per class and kind;
- test: 1,000 fresh grasps per class and kind;
- seeds: training range only (330,000,000 + i and 331,000,000 + i);
- **prior:** every parameter drawn per episode; **nominal:** parameters at their nominal values, reading noise only.

It ran on AC power in 31.7 s, from a clean tree at `b8c19f0`. It corrects run `20261204-093537-C-sensor-signal-models` (at `cdac2cb`), which had the MLX90393 at RES 0 with a 50 mT clip and the unstable kNN tie order. Balanced accuracy (chance is 0.333):

| Option | Prior, top-down | Prior, scoop | Nominal, top-down | Nominal, scoop |
| --- | --- | --- | --- | --- |
| B0 servo | 0.722 | 0.576 | 0.838 | 0.607 |
| O1 VCNL4040 | 0.627 | 0.577 | 0.838 | 0.766 |
| O2 VL6180X | 0.613 | 0.570 | 0.651 | 0.604 |
| O3 VL53L4CD | 0.607 | 0.568 | 0.622 | 0.603 |
| M1 magnetic pad | 0.591 | 0.565 | 0.650 | 0.633 |
| A AnySkin-style skin | 0.675 | 0.647 | 0.760 | 0.749 |
| M2 gap gauge | **0.840** | **0.745** | **0.945** | **0.840** |
| B0 + O1 | 0.773 | 0.677 | 0.865 | 0.755 |
| B0 + O2 | 0.769 | 0.679 | 0.859 | 0.734 |
| B0 + O3 | 0.765 | 0.675 | 0.854 | 0.743 |
| B0 + M1 | 0.792 | 0.677 | 0.903 | 0.755 |
| B0 + A | 0.789 | 0.694 | 0.851 | 0.764 |
| B0 + M2 | 0.805 | 0.710 | 0.898 | 0.793 |

Against the superseded run, no balanced accuracy moved by more than 0.0073 (A, nominal, top-down); M2's headline did not move. Readings at the ±21.3 mT rail (`rail_fraction`, test grasps):

| Option | Prior, top-down | Prior, scoop | Nominal, top-down | Nominal, scoop |
| --- | --- | --- | --- | --- |
| M1 magnetic pad | 0.002 | 0.0003 | 0 | 0 |
| A AnySkin-style skin | 0.149 | 0.089 | 0.177 | 0.072 |
| M2 gap gauge | 0 | 0 | 0 | 0 |

Where the cloth covers only part of the soft skin, the grip force concentrates there and indents it past about 0.49 mm. So 7–18% of A's check readings sit at the rail (before the fix only fields above 50 mT were clipped), and A's balanced accuracy moved by at most 0.0073. A magnet set farther from the sensor would keep the skin off the rail; decision 031's pad sets that distance. O1 never reached its 16-bit full scale.

What it shows, for the paired comparison to test:

- **The gap gauge is the strongest single option.** Under the full priors, top-down, its one-sheet recall is 0.814 [Wilson 0.789, 0.837], against B0's 0.624 [0.594, 0.654]. It is confident (≥ 0.8) on 68.5% of grasps and right on 91.5% of those.
- **The optical options see presence but count poorly.** Their EMPTY recall is 0.959–0.997, but one-sheet recall is only 0.38–0.41. Under the priors the cloth's colour spans most of the reflectance range, and the window sees cloth only when it reaches 6 mm behind the tip.
- **M1 in the stiff printed pad is among the weakest options** (0.591 and 0.565 under the priors). That is the full-coverage result above. A soft skin (A) does better.
- **Under the priors, fusing with B0 helps every option except M2.** Because the kNN weighs every standardized feature equally, the noisier baseline features dilute M2's. The protocol therefore picks each sensor's feature set on training seeds.
- **The per-episode spread costs more than datasheet noise.** Every option loses accuracy from nominal (reading noise only) to the full priors. The spread of the per-episode parameters, most of them UNVERIFIED, matters more than the datasheet noise.

Scoop grasps of one sheet put a single layer of 0.11–0.63 mm between soft pads. When it covers little of the pad, the pads swallow it. Under the priors, B0 calls 389 of 1,000 one-sheet scoops empty, and M2 calls 148.

### Cost

`hardware/sensors/cost-table.csv`, with one row per line: vendor, part, link, fetch date (2026-12-04), unit price, quantity for both grippers, and stock.

| Option | Total |
| --- | --- |
| B0 | $0.00 |
| O1 | $52.20 |
| O2 | $70.20 |
| O3 | $72.20 |
| M1 | $89.85 |
| M2 | $68.05 |
| A | UNVERIFIED |

- Each priced option stays within $200 even with 2 m USB-C cables (+$16.00).
- Shipping and tax are not included (UNVERIFIED).
- Out of stock on the fetch date: the 200 mm Qwiic cable (Adafruit 4401) and Adafruit's VCNL4040 (4161). The SparkFun VCNL4040 that is priced was in stock.
- Blocked fetches: K&J Magnetics and Total Element (403) are replaced by first4magnets; the AnySkin kit (403/429) stays UNVERIFIED.

## Paired-comparison protocol (fixed before it runs)

This protocol is fixed at the commit that adds this record. Changing it after the first `validation` episode runs needs a new decision record that says why.

Amended on 4 Dec 2026, in review, before anything ran: item 1 names the training cloth; item 4 fixes when the layer profile is taken (it had been read from the gathered and lifted mesh, which reads artifacts); item 6 labels calibration grasps from that profile; item 7 fixes the kNN tie-break; the MLX90393 setting changed from RES 0 (±7.9 mT, saturated at rest) to RES 2.

1. **When and what runs.**
   - **When:** after Phase D's executor exists and the expert has passed its ≥ 90% check on `validation`.
   - **Where:** natively, on the training cloth: MuJoCo flex `emp256_m0.5_2k` (Connor's decision of 4 Dec 2026, decision 036), in Phase D's episode setup.
   - **What runs:** the Phase D executor driven by the privileged expert, the full arms, and training randomization including the attachment grasp's miss and slip (rates in [0, 0.3], decision 028). Each episode also draws its sensor parameters (`priors.sample_episode`).
2. **Seeds.** The 500 seeds of the `validation` set, every arm on every seed. Each seed fixes the start, the cloth and the grasp-noise draws for all arms. Each option's reading noise comes from its own stream keyed by seed and option. A fused arm's baseline part therefore reads what B0 reads on the same grasp state. The training guard rejects reserved seeds by design, so Phase D's evaluator derives these streams through an evaluation-only path.
3. **Arms.**
   - **B0:** the free baseline with check-and-retry.
   - **One arm per priced candidate:** O1, O2, O3, M1, M2, plus A if a fetched price shows it within $200 when the comparison runs.
   - **N:** no check, reported for information.
4. **Grasp state at each check.**
   - At each close, when the attachment grasp chooses its caught set and before it gathers it, the executor calls `layers.snapshot_at_close` on the cloth mesh in the gripper's TCP frame, with the vertices inside the jaw volume (`training.cloth.grasp.caught_vertices`, before the independent-set thinning). This holds for both grasp kinds.
   - The close check and the lift check read `GraspSnapshot.state(held)`, where `held` is what the attachment holds at that check (`Attachment.vertices`). That is the close-time profile while the grasp holds, and an empty profile after a miss or a slip.
   - The mesh after the gather or the lift is never read for a profile (see "When the profile is taken").
   - The jaw opening is None (the attachment grasp).
   - The pad grid and positions are decision 031's gripper if it has set them by then, else this record's placeholders.
5. **Policy.**
   - The expected class comes from the expert's grasp intent: ONE for a pinch of the top sheet, SEVERAL for a grasp of a folded stack, ANY otherwise.
   - `decide` and `after_lift` act, with at most 2 retries per grasp and a 2 mm height step.
   - `REOBSERVE` hands the current cloth state back to the expert to re-plan.
   - Retries and re-observations count toward the episode's step budget.
6. **Calibration (training range only).**
   - Run the executor on training-range seeds from [330,200,000, 330,300,000).
   - At each grasp, record the grasp state (item 4's snapshot; its true class is the label), plus extra grasps at ±2 mm and ±4 mm from the planned height, as in Tirumala et al.'s collection.
   - Stop when each kind has 600 grasps of each class.
   - Fit each arm's classifier on readings from training-range streams, with the calibration rows in collection order (seed, then grasp within the episode). Neighbour ties go to the earlier row (`check.GraspCheck`).
7. **Tuning (training range only, by 5-fold cross-validation on the calibration grasps, no episodes).**
   - **Feature set:** for each sensor, use it alone or fused with B0, whichever has the higher balanced accuracy averaged over the two kinds. On a tie, use it alone.
   - **τ:** the smallest value in {0.5, 0.6, 0.7, 0.8, 0.9} whose confident accuracy averaged over kinds is ≥ 0.90; 0.9 if none is. B0 gets τ the same way.
8. **Endpoint.** Tier-1 success per episode (spec 1; `experiments.md`, Metrics).
9. **Statistics (decision 001).**
   - **Rates:** each arm's success rate with a 95% Wilson interval.
   - **Differences:** for each sensor arm against B0, the difference in points with a 95% paired-bootstrap percentile interval. It uses 10,000 resamples of the 500 seeds with replacement and RNG seed 0, with the same resampled indices for every arm.
   - **Multiplicity:** a Bonferroni-adjusted interval (percentiles 2.5/k and 100 − 2.5/k for k sensor arms) is reported for information only.
10. **Rule.** A sensor arm passes only if all of these hold:
    - (a) its point difference against B0 is ≥ 5.0 and the lower bound of the unadjusted interval is > 0;
    - (b) the cost-table total for both grippers is ≤ $200 at prices re-fetched in the 7 days before the reading, with shipping and tax added where the vendor shows them without an account and marked UNVERIFIED otherwise;
    - (c) it reads over USB on the Mac as a USB CDC serial device, per the fetched documentation; the hardware phase confirms it on the bench.

    If several arms pass, the one with the largest point difference wins; within 1.0 point, the cheaper wins. If none passes, no sensor is bought and B0's check-and-retry stays in the executor.
11. **Reported, never deciding.**
    - Each sensor alone against fused.
    - Per-grasp confusion on the `validation` grasps.
    - Retries and re-observations per episode, and wall time.
    - Arm N's success rate.
    - If the winner's lower bound is within 2 points of zero, a re-run of B0 and the winner with the stall repeatability fixed at 0.03 mm and at 0.3 mm.
12. **Records.**
    - One registry line per arm (kind `eval`, seeds `{"set": "validation"}`) and one for the paired analysis, each with its `run/<run_id>` tag.
    - This record then moves to Accepted, either recommending one sensor or none, with the run IDs.

**Seed set.** The work item described the comparison as running on 500 paired training-range seeds. Decision 001, which is frozen, assigns the paired sensor study to the reserved `validation` set and forbids tuning there. This protocol follows decision 001: the comparison runs on `validation`, and every tuned choice (calibration, feature set, τ) uses training-range seeds. If Connor prefers the training range, only item 2's seed list changes. This is flagged in the PR.

## Decision

Proposed, and no sensor is recommended. The sensor rule, the decision and the purchase all wait for the paired comparison above. Fixed now:

- the six options and their models;
- the check-and-retry interface;
- the cost table;
- the protocol.

On per-grasp characterization the magnetic gap gauge (M2, $68.05) is the most promising candidate. It measures the quantity the free baseline measures, without the servo's stall repeatability. Its advantage depends on that repeatability, which is UNVERIFIED and can be measured on the real STS3215 in the hardware phase without buying anything.

## What would reverse it

- **The paired comparison:** whichever arm passes the rule is recommended; if none passes, no sensor.
- **A measured stall repeatability** of the real STS3215 near the low end of the prior (≤ 0.05 mm over 20 closes on the bench) would leave little for M2 to add over B0. One near the high end would strengthen it.
- **Decision 031's transmission.** B0's prior (45 mm over 90–270° of servo rotation, 0.015–0.044 mm per tick) leaves out a direct-drive jaw like the stock one. The stock jaw opens about 52 mm over 0.5 rad (`training/cloth/grasp.py`), roughly 0.16 mm per tick, which is comparable to one compressed layer (0.11–0.63 mm). With such a transmission B0 would lose resolution and M2's advantage would grow. The characterization does not cover it; B0's model takes decision 031's mm per tick once it is set.
- **A fetched measurement** of cotton jersey's 850–940 nm reflectance and transmittance per layer would narrow the optical priors. If colour spread proves small, O1 would gain.
- **Decision 031's gripper** may leave no room for a window recessed 2.8 mm, or for a magnet facing a sensor across the jaws. The models' geometry changes with it, and so might the ranking.
- **Price changes** before the reading push an option over $200 or make the AnySkin kit priceable.
- **USB on the Mac** fails on the bench: the QT Py does not enumerate, the cable cannot pass the wrist roll, or there are no free ports.
