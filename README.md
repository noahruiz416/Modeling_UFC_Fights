# Modeling_UFC_Fights
A redux of my original UFC fight prediction project: https://github.com/noahruiz416/UFC-Fight-Prediction-Application-Model

# Status Update:
V.3 of the project is complete! The model now uses fights from outside the UFC, stats adjusted for each opponent and which fighter has the red corner. In addition the web app compares the model to betting odds and other prediction apps, tracks your own picks and updates with one command.

# Summary:
This project pulls every UFC fight since 1993, cleans the data, trains a model and serves the predictions in a simple web app. On 2,069 fights from 2023 to 2026, V.3 picks the winner 66.3% of the time, compared to 64.7% for V.2. The model used is a logistic regression with 63 features. XGBoost with the same features did a little worse.

The betting odds are still better. On the 1,788 of those fights that I have odds for, the odds pick 69.6% of winners and V.3 picks 66.9%. Because of this I would not use the model to place real bets.

The original project reported 71% accuracy, so this may look like a step back. The old number was too high because of problems in the data, which I explain in the model comparison: [Docs/Model_Comparison.md](Docs/Model_Comparison.md)

These are the types of features that the model uses:
 - Fighter Record and Quality of Past Opponents
 - Striking and Grappling, adjusted for who the fighter faced
 - Record Before and Outside the UFC
 - Fighter Age
 - Fighter Reach, Height and Stance
 - Knockout Losses and Time Off
 - Red Corner, which the UFC usually gives to the higher ranked fighter

Fighter Name is no longer in the model. It was a key feature in V.1, however the model was memorizing fighters, and removing it improved accuracy by around 3 points.

# How to Run the Project:
```bash
pip install -e ".[dev]"
python -m ufcdata update            #pulls new fights and odds, scores past predictions and makes new ones
python -m ufcdata experiments       #scores every experiment
python -m http.server 8080 -d app   #web app, go to http://localhost:8080
python -m ufcdata serve             #API, go to http://127.0.0.1:8000/docs
pytest
```
Run the second command again after each UFC event. It takes around 3 minutes.

## How the Update Works:
Each time you run `python -m ufcdata update` it will:
 1. Pull new fights, fights from other promotions, upcoming cards and betting odds
 2. Score the predictions that were saved before each card started
 3. Rebuild the features and retrain the model
 4. Run every experiment again with the new fights
 5. Save predictions for the upcoming cards and update the web app

Predictions are saved in `ledger/predictions.csv`. The update only adds lines to this file and stops once a card has started, so a prediction can't change after the fact.

## How to Run Your Own Experiment:
Add an entry to `EXPERIMENTS` in [ufcdata/experiments.py](ufcdata/experiments.py) and run `python -m ufcdata experiments`. Every experiment predicts each year using only earlier years. Choose the best one based on 2017 to 2022, then use 2023 and on to check it.

## Resource Guide:
Below is what you will find in each folder of this repository.

### Docs:
Contains simple read me files that explain various aspects of the project.
- [Model Card](Docs/Model_Card.md): how the model was trained and how well it does
- [Model Comparison](Docs/Model_Comparison.md): V.1, V.2 and V.3 on the same fights
- [Paper](Docs/Paper.md): the V.3 experiments, what worked and what did not
- [User Guide](Docs/UserGuide.md): how to use the web app and API

### app:
The web app. It runs in the browser and does not need a server.

### ufcdata:
The code that pulls the data, cleans it, builds the features, trains the model and runs the experiments.

### ledger:
Predictions saved before each card, their results and the picks from other apps.

### examples:
- [xgb_red_blue.py](examples/xgb_red_blue.py): XGBoost on the same data layout as V.1, a good starting point for new models
- [baseline.py](examples/baseline.py): a simple logistic regression
- [compare_old_model.py](examples/compare_old_model.py): runs V.1, V.2 and V.3 on the same fights

### tests:
Test cases for the data, features, model and API.

## Data:
The UFC data is not stored in this repo, only the tables from ESPN are (`data/espn`), since those take a while to download. To create the rest run `python -m ufcdata build`, which saves everything as CSV and Parquet files in `data/processed`.

| File | What it has |
|---|---|
| `red_blue` | The same 144 columns as `data.csv` from V.1, in the same order |
| `model_fights` | The features used by the model, along with the betting odds |
| `leaderboard` | Results for every experiment |
| `fighter_fights` | Stats for each fighter in each fight |
| `rounds` | Stats for each round |
| `fights`, `events`, `fighters` | Results, cards and fighter profiles |
| `judge_scores` | Scorecards for decisions |

If you want to train your own model on `red_blue`, keep these in mind:
 - Split the data by date. With a random split the model learns from fights that happened after the ones it is tested on.
 - `Winner` is `Draw` for draws and no contests, so remove those rows first.
 - Do not use `R_Weight_lbs` and `B_Weight_lbs`. They are the fighters most recent weight, not their weight at the time of the fight.
 - Fighters making their debut have no averages, so those values are null. In addition XGBoost and CatBoost can handle nulls, so there is no need to impute 0's.

In `model_fights`, the columns that start with `target_` are the outcomes and should never be used as features. The columns that start with `market_` are the betting odds, which I only use for comparison.

# References:
- https://github.com/Greco1899/scrape_ufc_stats (fight data, a daily copy of ufcstats.com, GPL-3.0)
- https://github.com/WarrierRajeev/UFC-Predictions (Rajeev Warrier, for the original dataset and its layout)
- https://www.espn.com/mma (upcoming cards, fights outside the UFC and betting odds)
- https://github.com/shortlikeafox/ultimate_ufc_dataset (betting odds for fights that ESPN is missing)
- https://doi.org/10.1016/j.ijforecast.2022.01.007 (Holmes, McHale and Żychaluk, for the idea behind the skill ratings)
- https://agentmma.com, https://fightiq.net and https://www.ufcalendar.com (records of other apps)
- https://scikit-learn.org (for modeling technology)
