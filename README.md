# Modeling_UFC_Fights
A redux of my original UFC fight prediction project: https://github.com/noahruiz416/UFC-Fight-Prediction-Application-Model

# Status Update:
V.2 of the project is complete! The original app relied on a dataset that stopped in July 2022, so this version pulls its own data, fixes a few problems I found in the old dataset and uses a new model. In addition there is a new web app, where you can pick any two fighters and get a prediction.

# Summary:
V.2 of this project pulls every UFC fight since 1993, cleans the data, trains a model and serves the predictions in a simple web app. Overall the model picks the winner 64.0% of the time on fights it has never seen, compared to 56.1% for the original model on the same fights. The model used is a logistic regression with 28 features. I also tried XGBoost and CatBoost, however neither did better with the same features.

The original project reported 71% accuracy, so 64% may look like a step back. The old number was too high because of problems in the data, which I explain in the model comparison: [Docs/Model_Comparison.md](Docs/Model_Comparison.md)

These are the types of features that the model uses:
 - Fighter Record and Quality of Past Opponents
 - Striking and Grappling, adjusted for who the fighter faced
 - Fighter Age
 - Fighter Reach, Height and Stance
 - Knockout Losses and Time Off

Fighter Name is no longer in the model. It was a key feature in V.1, however the model was memorizing fighters, and removing it improved accuracy by around 3 points.

# How to Run the Project:
```bash
pip install -e ".[dev]"
python -m ufcdata app               #pulls the latest fights and updates the web app data
python -m http.server 8080 -d app   #web app, go to http://localhost:8080
python -m ufcdata serve             #API, go to http://127.0.0.1:8000/docs
pytest
```
The web app does not update on its own, so run the second command again after each UFC event.

## Resource Guide:
Below is what you will find in each folder of this repository.

### Docs:
Contains simple read me files that explain various aspects of the project.
- [Model Card](Docs/Model_Card.md): how the model was trained and how well it does
- [Model Comparison](Docs/Model_Comparison.md): V.1 vs V.2 on the same fights
- [User Guide](Docs/UserGuide.md): how to use the web app and API

### app:
The web app. It runs in the browser and does not need a server.

### ufcdata:
The code that pulls the data, cleans it, builds the features and trains the model.

### examples:
- [xgb_red_blue.py](examples/xgb_red_blue.py): XGBoost on the same data layout as V.1, a good starting point for new models
- [baseline.py](examples/baseline.py): a simple logistic regression
- [compare_old_model.py](examples/compare_old_model.py): runs the V.1 and V.2 models on the same fights

### tests:
Test cases for the data, features, model and API.

## Data:
The data is not stored in this repo. To create it run `python -m ufcdata build`, which saves everything as CSV and Parquet files in `data/processed`.

| File | What it has |
|---|---|
| `red_blue` | The same 144 columns as `data.csv` from V.1, in the same order |
| `model_fights` | The features used by the V.2 model |
| `fighter_fights` | Stats for each fighter in each fight |
| `rounds` | Stats for each round |
| `fights`, `events`, `fighters` | Results, cards and fighter profiles |
| `judge_scores` | Scorecards for decisions |

If you want to train your own model on `red_blue`, keep these in mind:
 - Split the data by date. With a random split the model learns from fights that happened after the ones it is tested on.
 - `Winner` is `Draw` for draws and no contests, so remove those rows first.
 - Do not use `R_Weight_lbs` and `B_Weight_lbs`. They are the fighters most recent weight, not their weight at the time of the fight.
 - Fighters making their debut have no averages, so those values are null. In addition XGBoost and CatBoost can handle nulls, so there is no need to impute 0's.

In `model_fights`, the columns that start with `target_` are the outcomes and should never be used as features.

# References:
- https://github.com/Greco1899/scrape_ufc_stats (fight data, a daily copy of ufcstats.com, GPL-3.0)
- https://github.com/WarrierRajeev/UFC-Predictions (Rajeev Warrier, for the original dataset and its layout)
- https://www.espn.com/mma (upcoming cards)
- https://scikit-learn.org (for modeling technology)
