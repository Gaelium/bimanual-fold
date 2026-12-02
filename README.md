# bimanual-fold

Two AM-ARM200 arms and one ZED Mini fold a T-shirt with a policy trained only in simulation (Simulo + native MuJoCo), then run on the real arms.

- Plan: [`docs/SPEC.md`](docs/SPEC.md) · Rules: [`docs/RULES.md`](docs/RULES.md) · Status: [`docs/report.md`](docs/report.md)
- Records: [`docs/journal/`](docs/journal/), [`docs/decisions/`](docs/decisions/), [`experiments/registry.jsonl`](experiments/registry.jsonl), [`media/manifest.csv`](media/manifest.csv)
- Simulo changes live in the `robot-sim` repo on branch `feat/bimanual-fold`; every result here records the `robot-sim` commit it used.

## License

- Everything in this repo is under the [MIT License](LICENSE), except the files below.
- The AM-ARM200 URDFs and meshes in [`models/am-arm200-left/`](models/am-arm200-left/) and [`models/am-arm200-right/`](models/am-arm200-right/) are derived from [AM-ARM](https://github.com/liyiteng/AM-ARM) and stay under the Apache License 2.0: see each folder's `LICENSE` and `NOTICE`.

The choice is recorded in [decision 020](docs/decisions/020-connor-answers-gate-a.md).
