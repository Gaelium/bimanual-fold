# Paper

- `paper.md`: the draft. Each section is filled as its phase finishes. Citations use `[@key]` keys from `refs.bib`.
- `refs.bib`: related work from a real literature search. Every entry is fetched and checked; an entry not yet checked carries `note = {UNVERIFIED metadata}`.
- `experiments.md`: experiments defined **before** they run (metrics, seeds, ablations, statistics).
- `dataset-card.md`, `model-card.md`: cards for the simulated dataset and the shipped policy.

Rules: every number in the paper cites a registry run ID, and every figure comes from a script in `figures/` run on raw logs.
