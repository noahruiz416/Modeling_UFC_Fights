# MMA Analytics

[![Version](https://img.shields.io/badge/dynamic/toml?url=https%3A%2F%2Fraw.githubusercontent.com%2Fnoahruiz416%2Fmma-analytics%2Fmain%2Fpyproject.toml&query=%24.project.version&label=version&color=59636e)](docs/release-notes.md)
[![Model v3](https://img.shields.io/badge/model-v3-59636e)](#results)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-0f766e)](pyproject.toml)

MMA Analytics estimates how likely each fighter is to win a UFC matchup by knockout, submission or decision. It uses fight records going back to 1993.

You can try the model with the files in this repository. The [full server](#run-the-full-app) adds an API, fighter rating histories and a database for grading predictions.

## Quick start

Run the bundled snapshot with Git and Python 3.10 or later. Skip the first two commands if you've already cloned the repository.

```bash
git clone https://github.com/noahruiz416/mma-analytics.git
cd mma-analytics
python3 -m http.server 8080 --bind 127.0.0.1 -d app
```

Open [localhost:8080](http://localhost:8080). Try Khabib Nurmagomedov against Alex Pereira, or search **Upcoming cards** for a division. The dates at the bottom tell you how recent the results and schedule are. Press Ctrl+C to stop the server.

Picks stay in the browser profile and address where you saved them. See [Reading a UFC prediction](docs/user-guide.md) for the odds, fighter comparisons and scoring rules.

## Results

Version 3 picked the winner in 66.3% of 2,069 fights from 2023 to 2026. On the 1,788 fights with recorded betting odds, the model picked 66.9% correctly and the odds picked 69.6%. I don't recommend betting real money on the model.

On December 26, 2026 I corrected a fight credited to the wrong Jean Silva. That changes the full-sample figure from 66.3% to 66.4%. The tables in this repository predate that correction and a smaller one to the stance feature. The app has both. [Maintenance](docs/maintenance.md#why-some-figures-differ) lists the differences.

<details>
<summary>Model history, features and experiments</summary>

### Comparing versions

| Model | Inputs | Accuracy, 2023–2026 |
| --- | --- | --- |
| V1, CatBoost (the original project, not public) | 8 features, including names | See below |
| V2, logistic regression | 29 features from earlier UFC fights, excluding names | 64.7% |
| V3, logistic regression | 63 features, adding opponent strength, non-UFC records and corner assignment | 66.3% |

V1 originally reported 71% accuracy. Its random split let later fights leak into training. On the [2,259 fights after all three training cutoffs](docs/model-comparison.md), V1 picked 56.1% of winners, V2 picked 64.0% and V3 picked 65.9%.

### How V3 scores a fight

V2 and V3 use L2-regularized logistic regression with no intercept. The inputs are differences between fighters. They cover striking, grappling, age, reach, height, stance, knockout losses and time away. V3 adjusts for past opponents and accounts for the UFC’s tendency to give the higher-ranked fighter the red corner.

Multiply each difference by its coefficient and sum the products to get the predicted log-odds. The app translates those contributions into approximate percentage points.

### What did not help

The Markov chain simulator and XGBoost failed to beat V3. Neural networks gave similar probabilities with no gain in accuracy. Clustering fighters by career statistics made it easier to describe styles, but adding the groups to the model didn’t improve its picks. The app still shows them for comparison.

</details>

## How it works

![MMA Analytics builds tables from earlier fights. The V3 API uses them to predict a matchup and saves results in SQLite by default. The browser demo uses a separate snapshot.](docs/images/how-it-works.svg)

The [update command](ufcdata/update.py) rebuilds the [fight tables](ufcdata/store.py). Each [feature](ufcdata/modeling/features.py) uses only information available before the fight. The [exporter](ufcdata/export.py) writes the browser snapshot to [app/](app/).

The [API](ufcdata/server/service.py) runs the [model](ufcdata/modeling/model.py) and saves predictions in [SQLite](ufcdata/tracking/db.py) by default. The [ledger](ufcdata/tracking/ledger.py) keeps a separate, append-only record of predictions made before each card.

## Run the full app

Create a virtual environment in the repository root. Use Node.js 24 for the browser script tests. Some tests skip when processed fight data is missing.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q
```

On Windows PowerShell, use `py` in place of `python3` and activate with `.venv\Scripts\Activate.ps1`.

> [!IMPORTANT]
> `update` downloads data, retrains the model, refreshes the web snapshot and can append predictions to [the ledger](ledger/predictions.csv). Use a separate checkout for trial runs. Never edit existing ledger entries.

```bash
python -m ufcdata update
python -m ufcdata serve
```

Open [the app](http://localhost:8000) or [interactive API docs](http://localhost:8000/docs). Try a matchup from a second terminal while the server runs.

```bash
curl http://localhost:8000/v1/predictions -H 'Content-Type: application/json' \
  -d '{"a":"Khabib Nurmagomedov","b":"Alex Pereira"}'
```

The response includes win probabilities, possible finishes and the reasons behind the prediction. This request saves the prediction in `data/ufc.db`. To preview one without saving, add `"save": false` to the JSON body.

Run `update` again after each event, or use `serve --update-hours 24` for daily updates. An explicit `--update-hours 0` disables scheduling even if `UFC_UPDATE_HOURS` is set.

## Build your own model

1. Run `python -m ufcdata build` to create CSV and Parquet tables in `data/processed`.
2. Start with [logistic regression](examples/baseline.py) or [XGBoost](examples/xgb_red_blue.py). Read the [data notes](#data) before choosing features.
3. Register a model in [EXPERIMENTS](ufcdata/modeling/experiments.py) and run `python -m ufcdata experiments`. Train each year’s model only on earlier fights. Select on 2017–2022 and reserve 2023 onward for confirmation.

## Resource guide

| Task | Files |
| --- | --- |
| Understand the training cutoff and evaluation | [Model card](docs/model-card.md), [comparison](docs/model-comparison.md), [V3 paper](docs/paper.md) |
| Reproduce the style experiments | [Fighter styles paper](docs/paper-styles.md), [archetypes](research/archetypes), [neural networks](research/neural) |
| Compare alternatives | [Logistic regression](examples/baseline.py), [XGBoost](examples/xgb_red_blue.py), [compare three models](examples/compare_old_model.py) |
| Trace a fight through the code | [Collection](ufcdata/collect), [modeling](ufcdata/modeling), [tracking](ufcdata/tracking), [tests](tests) |
| Run or change the API | [API guide](docs/api.md), [server](ufcdata/server), [web client](ufcdata/server/web) |
| Publish a new card | [Maintenance](docs/maintenance.md), [ledger](ledger/), [release notes](docs/release-notes.md) |

## Data

The repository includes [ESPN tables](data/espn) and the static snapshot. Run `python -m ufcdata build` to produce CSV and Parquet tables in `data/processed`.

| File | What it has |
|---|---|
| `red_blue` | The same 144 columns as `data.csv` from Version 1, in the same order |
| `model_fights` | The features used by the model, along with the betting odds |
| `leaderboard` | Results for every experiment |
| `fighter_fights` | Stats for each fighter in each fight |
| `rounds` | Stats for each round |
| `fights`, `events`, `fighters` | Results, cards and fighter profiles |
| `judge_scores` | Scorecards for decisions |

### Training on `red_blue`

- Split the data by date. A random split causes temporal leakage, because the model is trained on fights that happened after the ones it is evaluated on.
- `Winner` is `Draw` for draws and no contests, so remove those rows first.
- Do not use `R_Weight_lbs` and `B_Weight_lbs`. They are each fighter's most recent weight, not their weight at the time of the fight.
- Fighters making their debut have no averages, so those values are missing. XGBoost and CatBoost both handle missing values, so do not impute zeros.

In `model_fights`, the columns that start with `target_` are the targets and should never be used as features. The columns that start with `market_` are the betting odds, which I use only for comparison.

## References

- https://github.com/Greco1899/scrape_ufc_stats (fight data, a daily copy of ufcstats.com, GPL-3.0)
- https://github.com/WarrierRajeev/UFC-Predictions (Rajeev Warrier, for the original dataset and its layout)
- https://www.espn.com/mma (upcoming cards, fights outside the UFC and betting odds)
- https://github.com/shortlikeafox/ultimate_ufc_dataset (betting odds for fights that ESPN is missing)
- https://doi.org/10.1016/j.ijforecast.2022.01.007 (Holmes, McHale and Żychaluk, for the idea behind the skill ratings)
- https://agentmma.com, https://fightiq.net and https://www.ufcalendar.com (records of other apps)
- https://scikit-learn.org and https://pytorch.org (modeling tools)

## Contributing and reuse

Before submitting a change, read the [contributor guide](.github/CONTRIBUTING.md). Report vulnerabilities [privately](.github/SECURITY.md).

Licensing is pending a rights review. This repository does not yet grant an open-source license. Existing third-party terms still apply.
