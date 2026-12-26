# UFC Fight Predictor User Guide

## Summary
This file contains information regarding the UFC fight predictor and how fight fans can use it to make predictions on UFC fights. Unlike V.1 you do not need to look up any stats, since the app already has them for every fighter.

### Making a Prediction
To make a prediction follow these steps:
  1. Type a name into the Red corner box and pick a fighter
  2. Do the same for the Blue corner
  3. Pick the weight class and number of rounds

The app will then show each fighters chance of winning. Weight class and rounds only affect how the fight is likely to end, not who wins.

In addition you can go down to Upcoming cards and click on any fight to load it.

### Prediction Interpretation
There are three sections below the prediction:
  - How it could end: the chance that each fighter wins by knockout, submission or decision. All six numbers add up to 100%
  - Why the model leans that way: how much each area, such as Striking or Age, moves the prediction and towards which fighter
  - Tale of the tape: the stats for both fighters, using UFC fights only

For example, if the Age bar points towards the red fighter, we can interpret that as age pushing the model to predict that the red fighter wins.

### Retired Fighters
You can match up retired fighters as well. If a fighter has not fought in around three years, the model uses their form from shortly after their last fight.

### Precautions when using the tool
I would recommend using the model on fighters who have at least 3 fights in the UFC. The app will let you know if a fighter has less than that. If neither fighter has fought in the UFC, there is no prediction, since the model has no data on them.

## API
If you want to use the predictions or data in your own code, run `python -m ufcdata serve` and go to http://127.0.0.1:8000/docs to see everything in one place. These are the main ones:

| Endpoint | What it does |
|---|---|
| `/predict?a=&b=` | Chance of each fighter winning, and how |
| `/matchup/red_blue?red=&blue=&weight_class=` | An upcoming fight in the same layout as `red_blue`, to use with your own model |
| `/matchup?a=&b=` | The features for a fight in the same layout as `model_fights` |
| `/fighters/{name}` | A fighters profile and UFC record |
| `/fights` | Fights by fighter, weight class, method or date |
| `/datasets/{table}` | Download a full table |
| `/refresh` (POST) | Pull the latest fights |

The API does not have a login, so I would not recommend hosting it publicly as is.
