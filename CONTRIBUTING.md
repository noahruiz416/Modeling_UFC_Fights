# Contributing to MMA Analytics

For a bug, include the commit, operating system, steps to reproduce, expected result and actual result. Follow [the security policy](SECURITY.md) for sensitive reports.

## Check a clean checkout

Use Python 3.12 and Node.js 24 to match CI. From the repository root on macOS or Linux, run the following commands.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q -rs
```

Node runs the website tests. Some tests skip when downloaded data is missing. Include the skip reasons in your report. The test suite can run without updating the data.

## Prepare a change

Start a branch from `main` and keep the change focused on one problem. Include a regression test for a fix. In the pull request, explain how to reproduce the result and list checks you could not run.

For a model change, give the training cutoff, evaluation dates, fight count, accuracy and log loss for both models on the same fights. Use 2017 through 2022 to choose experiments and reserve 2023 onward for evaluation. Include a result that did not improve.

Build each feature from information available before the fight. Keep `target_` columns out of the inputs and use `market_` columns only for comparison. Add a test that changes a later fight and checks that earlier inputs stay the same.

Leave existing rows in [the prediction ledger](ledger/predictions.csv) intact. The update command downloads data and writes predictions. Run it in a separate copy for experiments and keep those outputs out of an unrelated pull request.

## Code and data rights

The repository has no project license yet. The owner is reviewing rights before granting reuse. Check with the owner before submitting code for distribution. Include the source and license of any third-party material.

Check the [source list](README.md#references) before adding data. Identify any code copied from the GPL-3.0 scraper separately from records it collected. Review redistribution of ESPN records, odds, derived files in `app/` and the papers separately. A link to a source does not establish permission to republish it.
