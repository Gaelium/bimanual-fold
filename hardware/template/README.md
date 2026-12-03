# Arm placement template

A 1:1 paper template that puts the two AM-ARM200 bases, the shirt's nominal pose and the Tier-1 placement zone on the work surface (spec section 2: "Connor reproduces them with a printed paper template"). Everything here is generated from [`models/rig/placement.json`](../../models/rig/placement.json) (and the camera platform's footprint from [`models/rig/camera.json`](../../models/rig/camera.json)) by `python -m training.studies.placement.drawing`; never edit the PDFs by hand. The choice behind it is [decision 007](../../docs/decisions/007-arm-placement.md), on the Tier-1 zone of [decision 020](../../docs/decisions/020-connor-answers-gate-a.md), and the study is [`docs/studies/placement.md`](../../docs/studies/placement.md) (section 4 for this placement).

> **Check the status line in `placement.json` before you print.** It must start with `Accepted`. If it says `PROVISIONAL`, every page carries a red PROVISIONAL banner and the arms must not be set up on it: Gate A's reachability check failed and the run stopped to ask Connor.

> **The side folds may still move the bases.** This placement passes Gate A, but the core pick-and-place pairs of both side folds hold together on only 82.4% of the Tier-1 starts, below the expert's 90% bar (report section 4.4). A search that ranks Gate A's items and those pairs together has not been run. If Phase B's expert cannot fold the sides from here, that search may move the bases, and this template would be regenerated. Printing it now is fine for a first look; check for a newer `placement.json` before you fix the arms to the table.

| File | What |
| --- | --- |
| `placement-template-letter.pdf` | The template tiled on US Letter. Page 1 is the assembly map and instructions. |
| `placement-template-a4.pdf` | The same on A4. |
| `placement-drawing.pdf`, `placement-drawing.svg` | One A3 sheet at a reduced scale, dimensioned in mm (base positions and yaws, base separation, zone and shirt extents). |

## Printing

1. Print every page at **100% / "Actual size"**. Turn off "Fit to page", "Shrink oversized pages" and any borderless or poster mode. Use the paper the file is named for.
2. **Verify the scale on every page.** Each page has a 100 mm bar with a tick and a label every 10 mm. Measure it with a steel rule; it must read 100 mm ± 1 mm. If it does not, fix the print setting and reprint. Do not scale by hand.
3. Pages are labelled `R<row>C<column>`. Row 1 is the top row (largest table y), column 1 the left one. Each page names its neighbours; the assembly map on page 1 shows them all.

## Assembly

1. On every page with a neighbour to its left or above, cut along the solid **CUT** edge.
2. Lay each cut edge on the dashed line inside the neighbour's grey **OVERLAP** band (20 mm). The grey registration crosses (every 100 mm, labelled with their table coordinates in mm) must sit exactly on top of each other. Tape the seams on the back or with thin tape on top.
3. Check the assembled sheet: measure between two far-apart registration crosses and compare with the difference of their labels (for example `-300,+100` to `+400,-500` is √(700² + 600²) = 922 mm). An error over 2 mm means a seam is off.
4. Tape the sheet flat on the table so it cannot slide.

## Setting up the rig

- **Arm bases.** The solid outline is the base's bottom face (what touches the table); the dashed outline is the plan view of the whole base, including the controller-cover slot that overhangs it. Set each base on its solid outline so the four mounting-hole circles line up with the base plate's holes. The red and green arrows are the base frame's x and y axes; the black arrow is the direction the arm faces at q = 0 (its −y). The left and right bases are labelled.
- **Mounting holes.** 4 × Ø5.0 mm through the 15.1 mm bottom plate, on an 80.2 × 60.0 mm pattern, measured from the base STL (`models/am-arm200-left/assets/left_Base.STL`). Three of them open into a Ø9.7 mm recess on the top of the plate. The upstream AM-ARM documentation does not say how the base is fixed to a table, so the fastener size is **UNVERIFIED**. Clamping the base also works; the template only fixes the position.
- **Shirt.** The shirt centre (body centre: on the centre line, halfway between the shoulder seam line and the hem) goes on the cross at the origin, collar along the "collar" arrow, for the nominal pose. The dashed square is where the shirt centre may go in a Tier-1 start (±20 mm); the dashed outline around it is the Tier-1 zone (every shirt pose, ±2 cm and ±7.5°, at sizes ×0.9–1.1; decision 020). The dotted rectangle is the folded target.
- **Accuracy.** The outlines are drawn at the poses `placement.json` stores (0.1 mm and 0.001°), and the study verified exactly these (report section 4). The labels round them to 1 mm and 0.1° (for example `(-359, -55) mm, yaw +160.8°`); set the bases on the outlines, not from the label numbers. On the reach maps every fold keypoint keeps at least 9 mm of reach margin (the back collar is the tightest), but the side folds' shoulder and sleeve pairs have samples at the very edge of reach. A base set a few millimetres off, or turned: 1° moves a target 0.5 m away by 8.7 mm, can lose such samples. Set the bases as exactly as the template allows.
- **Camera platform.** The hatched rectangle beyond the collar is the camera platform's table footprint from [`models/rig/camera.json`](../../models/rig/camera.json) ([decision 008](../../docs/decisions/008-camera-placement-and-park-poses.md), [camera study](../../docs/studies/camera.md)). With the stock gripper jaws it lies outside both arms' guaranteed reach plus a 30 mm margin (3.8 mm to spare on the left, 4.3 mm on the right), so the stand's post and base go there and nowhere else; the white square marks the post. Phase C's new jaws re-run the camera study before the stand is built on it (decision 008: jaws that reach about 4 mm further than the stock ones break the margin). The boom runs from the post's top, above the arms' highest reach, to the ZED Mini over the shirt. Phase C designs the stand inside the keep-out volume `camera.json` lists (spec 7).

## Regenerating

```sh
python -m training.studies.placement.study      # the study: writes models/rig/placement.json (and a registry line)
python -m training.studies.camera.study         # the camera study: writes models/rig/camera.json (the platform footprint)
python -m training.studies.placement.drawing    # this folder, from placement.json and camera.json
```

`tests/test_placement_drawing.py` checks the page sizes, the tiling overlap, that the scale bar prints at exactly 100 mm with each label centred on its tick, and that no page text runs under the scale-check box.
