# Calibration sheets (E3, decision 035)

Printed for the hardware phase's Calibrate session ([docs/hardware/calibration.md](../../docs/hardware/calibration.md)).
Regenerate with `python -m real.calibration.sheets`; `tests/test_calib_sheets.py` checks them.

| File | What it is |
| --- | --- |
| `grid-sheet-letter.pdf`, `grid-sheet-a4.pdf` | The 9-point grid: crosses P1–P9 on a 3 × 3 lattice, 80 mm across and 85 mm up the page, each with the heading (blue arrow) and tilt to touch it at, the sheet axes, where to lay the sheet for each arm, and a 100 mm scale-check bar. |
| `charuco-board-letter.pdf`, `charuco-board-a4.pdf` | The ChArUco board: OpenCV `DICT_4X4_50`, 5 × 7 squares of 27 mm, 20 mm markers, drawn in vectors from OpenCV's own marker bits (the test rasterises the page and finds every corner within 0.1 mm of where the fit expects it). Columns a–d and rows 1–6 in the margin name the interior corners; the check corners are C1 = b2, C2 = c3, C3 = b4, C4 = c5. The four crosses T1–T4 around the board (160 × 200 mm apart) are the points both arms touch. A 100 mm scale-check bar. |

Print at 100 % ("Actual size", no "Fit to page"), on plain matte paper. Measure the scale bar: it must be 100 mm ± 1 mm, or the print is rejected. Keep the board flat, uncreased and unmarked.
