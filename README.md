# MMA Analytics

Predict UFC matchups, inspect each feature’s contribution and compare models on fights that happened after training. The Python package collects results dating back to 1993 and powers a local web app and REST API.

[Model card](docs/model-card.md) · [API reference](docs/api.md) · [Example models](examples) · [Contributing](.github/CONTRIBUTING.md)

## Quick start

**Explore the bundled predictions** with Python 3.10+ from the repository root. This serves the saved snapshot without downloading fight data or training a model.

```bash
python -m http.server 8080 --bind 127.0.0.1 -d app
```

Open [localhost:8080](http://localhost:8080). Press Ctrl+C to stop.

**Develop locally** in a virtual environment. The test suite skips checks that need missing data.

```bash
git clone https://github.com/noahruiz416/mma-analytics.git
cd mma-analytics
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.

## Run the full app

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

The response includes win probabilities, possible finishes and the reasons behind the prediction. The service records predictions in `data/ufc.db`.

Run `update` again after each event, or use `serve --update-hours 24` for daily updates. An explicit `--update-hours 0` disables scheduling even if `UFC_UPDATE_HOURS` is set.

## Build your own model

1. Run `python -m ufcdata build` to create CSV and Parquet tables in `data/processed`.
2. Start with [logistic regression](examples/baseline.py) or [XGBoost](examples/xgb_red_blue.py). Read the [data notes](#data) before choosing features.
3. Register a model in [EXPERIMENTS](ufcdata/modeling/experiments.py) and run `python -m ufcdata experiments`. Train each year’s model only on earlier fights. Select on 2017–2022 and reserve 2023 onward for confirmation.

## Results


On 2,069 fights from 2023 to 2026, the current model picked the winner 66.3% of the time. The betting odds are still more accurate. On the 1,788 of those fights that have odds available, the odds picked 69.6% of winners and the model picked 66.9%. For this reason I do not recommend using the model to place real bets.

On December 26, 2026 I corrected one past fight that was credited to the wrong Jean Silva. The tables in this repository were created before the correction. After it, Version 3 picks 66.4% of winners instead of 66.3%.

<details>
<summary>Model history, features and experiments</summary>

### The Three Versions
The project has had three models. The rest of this repository refers to them by number.

| Version | What it is | What makes it different | Accuracy, 2023 to 2026 |
|---|---|---|---|
| Version 1 | The [original project](https://github.com/noahruiz416/UFC-Fight-Prediction-Application-Model). A gradient-boosted decision tree ensemble, trained with CatBoost. | It has 8 features, including the fighters' names. It was evaluated on a random split, so later fights leaked into training. | Not comparable, see below |
| Version 2 | An L2-regularized logistic regression on the differences between the two fighters' features, without an intercept. | Names are removed. It has 29 features built only from earlier UFC fights, and it is evaluated only on later fights. | 64.7% |
| Version 3 | The same kind of logistic regression as Version 2. This is the current model. | It adds 34 features, for 63 in total. They adjust for the strength of past opponents, include fights outside the UFC, and encode who has the red corner. | 66.3% |

Version 1 reported 71% accuracy, which is higher than the later versions. However, that number was inflated by data leakage. On 2,259 fights after the training cutoff of all three models, Version 1 picked 56.1% of winners, Version 2 picked 64.0% and Version 3 picked 65.9%. The [model comparison](docs/model-comparison.md) explains these problems in detail.

### What the Model Looks At
 - Fighter record and the quality of past opponents
 - Striking and grappling, adjusted for who the fighter faced
 - Record before and outside the UFC
 - Age
 - Reach, height and stance
 - Knockout losses and time off
 - Red corner, which the UFC usually gives to the higher ranked fighter

The model is linear in the log-odds: each feature has one coefficient, and their products are summed. Because of this, every prediction can be broken down into the exact contribution of each feature, in log-odds.

### What Did Not Help
Most of the ideas I tested did not improve on Version 3. The two papers cover them in detail.

 - A Markov chain fight simulator and XGBoost (gradient-boosted decision trees) did not perform better than Version 3
 - Fighter archetypes, which are k-means clusters of career stats such as maulers (Khabib) and knockout artists (Ngannou), describe fighters well but did not improve the predictions. The app still shows them for reference
 - Neural networks, which can learn nonlinear effects and interactions that a linear model cannot, gave predictions very close to those of Version 3 and were not more accurate

</details>

## Resource Guide

### docs
- [Model Card](docs/model-card.md): how the current model was trained and how well it performs
- [Model Comparison](docs/model-comparison.md): all three versions on the same fights
- [User Guide](docs/user-guide.md): how to use the web app
- [API Guide](docs/api.md): how to call the model from other programs, what gets saved, and how to host it
- [Maintenance](docs/maintenance.md): what to do after each event, and why some figures differ between runs
- [Release Notes](docs/release-notes.md): what changed and what to know before upgrading
- [First paper](docs/paper.md): how Version 3 was built, what worked, and how to read its coefficients
- [Second paper](docs/paper-styles.md): fighter archetypes, neural networks and the reasons for keeping the simpler model

### app
The static snapshot used in the quick start. The full version is in `ufcdata/server/web`.

### ufcdata
The code that collects the data, trains the model and serves the website and API.
- [collect](ufcdata/collect): downloads fights, cards and odds, and cleans them
- [modeling](ufcdata/modeling): the features, the ratings, the model, the archetypes and the experiments
- [tracking](ufcdata/tracking): the ledger, the prediction database and how predictions are graded
- [server](ufcdata/server): the API and the website
- `store.py`, `update.py` and `export.py`: the steps that connect these parts

### research
[research/archetypes](research/archetypes) and [research/neural](research/neural) contain the code used in the second paper.

### ledger
Predictions saved before each card, their results, and the picks from other apps.

### examples
- [xgb_red_blue.py](examples/xgb_red_blue.py): XGBoost on the same data layout as Version 1, a good starting point for new models
- [baseline.py](examples/baseline.py): a simple logistic regression
- [compare_old_model.py](examples/compare_old_model.py): runs all three versions on the same fights

### tests
Test cases for the data, features, model and prediction service.

## Data
The UFC data is not stored in this repository. The only exception is the set of tables from ESPN (`data/espn`), since those take a long time to download. To create the rest, run `python -m ufcdata build`, which saves everything as CSV and Parquet files in `data/processed`.

| File | What it has |
|---|---|
| `red_blue` | The same 144 columns as `data.csv` from Version 1, in the same order |
| `model_fights` | The features used by the model, along with the betting odds |
| `leaderboard` | Results for every experiment |
| `fighter_fights` | Stats for each fighter in each fight |
| `rounds` | Stats for each round |
| `fights`, `events`, `fighters` | Results, cards and fighter profiles |
| `judge_scores` | Scorecards for decisions |

If you want to train your own model on `red_blue`, keep the following in mind:
 - Split the data by date. A random split causes temporal leakage, because the model is trained on fights that happened after the ones it is evaluated on.
 - `Winner` is `Draw` for draws and no contests, so remove those rows first.
 - Do not use `R_Weight_lbs` and `B_Weight_lbs`. They are each fighter's most recent weight, not their weight at the time of the fight.
 - Fighters making their debut have no averages, so those values are missing. XGBoost and CatBoost both handle missing values, so do not impute zeros.

In `model_fights`, the columns that start with `target_` are the targets and should never be used as features. The columns that start with `market_` are the betting odds, which I only use for comparison.

## References
- https://github.com/Greco1899/scrape_ufc_stats (fight data, a daily copy of ufcstats.com, GPL-3.0)
- https://github.com/WarrierRajeev/UFC-Predictions (Rajeev Warrier, for the original dataset and its layout)
- https://www.espn.com/mma (upcoming cards, fights outside the UFC and betting odds)
- https://github.com/shortlikeafox/ultimate_ufc_dataset (betting odds for fights that ESPN is missing)
- https://doi.org/10.1016/j.ijforecast.2022.01.007 (Holmes, McHale and Żychaluk, for the idea behind the skill ratings)
- https://agentmma.com, https://fightiq.net and https://www.ufcalendar.com (records of other apps)
- https://scikit-learn.org and https://pytorch.org (modeling tools)

## Contributing and reuse

The [contributor guide](.github/CONTRIBUTING.md) covers local checks, test data and the review of third-party material. See the [security policy](.github/SECURITY.md) to report a vulnerability privately.

Licensing is pending a rights review. This repository does not yet grant an open-source license. Existing third-party terms still apply.
