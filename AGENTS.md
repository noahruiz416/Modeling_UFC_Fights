# Instructions for coding agents

This project collects every UFC fight since 1993 and trains a model that predicts who will win. The [README](README.md) describes the three model versions, the commands and where to find each part of the code. The [contributor guide](.github/CONTRIBUTING.md) covers pull requests and what belongs in Git.

## Rules

- `ledger/predictions.csv` only grows. Never edit, reorder or delete a line, because it is the evidence that predictions were made before each fight.
- Every feature must use only what was known before the fight. Split by date, never at random, to avoid temporal leakage.
- Columns that start with `target_` are targets and must never be features. Columns that start with `market_` are betting odds and are used only for comparison.
- Select between experiments on 2017 to 2022. 2023 and later is the holdout, and is only for confirming a selected model.
- Version 3 is the current model. Do not replace it without results on the same fights, and report a result that did not improve as well as one that did. The betting odds are still more accurate, so do not describe the model as beating them.
- The figures in the README, the papers and the model card come from specific runs. Do not change a figure without running the code that produced it. [Maintenance](docs/maintenance.md) explains why some of them differ slightly.
- Read the README section "What did not help" before proposing a model. Archetypes, neural networks, XGBoost and a fight simulator have been tested.
- Record changes that a user would notice in the [release notes](docs/release-notes.md).

## Where to start

| Change | Files |
| --- | --- |
| Downloads and cleaning | [`ufcdata/collect`](ufcdata/collect) |
| Features, model and experiments | [`ufcdata/modeling`](ufcdata/modeling) |
| Ledger, prediction database and grading | [`ufcdata/tracking`](ufcdata/tracking) |
| API and website | [`ufcdata/server`](ufcdata/server) |
| The steps of a build and an update | [`ufcdata/store.py`](ufcdata/store.py), [`ufcdata/update.py`](ufcdata/update.py), [`ufcdata/export.py`](ufcdata/export.py) |

## Checks

```bash
pip install -e ".[dev]"
pytest
```

The tests do not need the downloaded data, though some are skipped without it. `python -m ufcdata update` downloads data and adds to the ledger, so run it in a separate copy unless you intend to publish new predictions.
