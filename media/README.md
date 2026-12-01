# Media

- `manifest.csv` lists **every** media file, curated or raw: path, date, run ID, both commits, scene, camera and a one-line caption.
- `clips/` holds curated clips and stills, tracked in Git LFS (`.gitattributes`). Keep each clip small (H.264, ≤ 1080p, a few MB) so the repo stays within GitHub's free LFS quota.
- Raw footage stays outside the repo in `../bimanual-fold-raw/` (a sibling folder of the checkout). Manifest rows for raw files use paths starting with `../bimanual-fold-raw/`.
