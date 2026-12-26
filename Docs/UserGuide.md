# UFC Fight Predictor User Guide

## Summary
This file contains information regarding the UFC fight predictor and how fight fans can use it to make predictions on UFC fights. Unlike the original project, you do not need to look up any stats, since the app already has them for every fighter.

### Making a Prediction
To make a prediction follow these steps:
  1. Type a name into the Red corner box and pick a fighter
  2. Do the same for the Blue corner
  3. Pick the weight class, number of rounds and who has the red corner. If you do not know the corner leave it on Not set

The app will then show each fighter's chance of winning. Weight class and rounds only affect how the fight is likely to end, but the red corner does affect who wins.

You can also go down to Upcoming cards and click on any fight to load it.

### Prediction Interpretation
There are three sections below the prediction:
  - How it could end: the chance that each fighter wins by knockout, submission or decision. All six numbers add up to 100%
  - Why the model leans that way: how much each area, such as Striking or Age, moves the prediction and towards which fighter
  - Tale of the tape: the stats for both fighters, using UFC fights only

For example, if the Age bar points toward the red fighter, we can interpret that as age pushing the model to predict that the red fighter wins.

### What Kind of Fighter
Fighters with at least 5 UFC fights are sorted into one of six groups with similar career stats: mauler, knockout artist, brawler, submission hunter, point fighter or technical kicker. You also get the three fighters most like them. A firm fit means they land in the same group at least 80% of the time when their own fights are redrawn at random. A fair fit is 50% to 79%, and anything less is loose.

This only describes the fighter. It does not change the prediction, because it did not improve it when I tested it.

### My Picks
When you load an upcoming fight you can save your own pick, along with your percentage, a paper bet and who the other apps picked. Once the fight is over your record shows up under My picks. A paper bet keeps the odds from when you saved it, and picks lock once the card starts.

### Scoreboard
This compares the model to the betting odds and to other apps. You can also see what would have happened if you bet on every fight where the model and the odds disagree.

### Experiments
This shows every version of the model that I tested and how much each idea helped. Two names come up often:
  - Version 2 is the previous model. It uses 29 inputs built only from earlier UFC fights
  - Version 3 is the current model. It adds 34 inputs that adjust for the strength of past opponents, include fights outside the UFC, and record who has the red corner

Log loss is the main score. It rates the percentages, not only the picks, and lower is better.

### Retired Fighters
You can match up retired fighters as well. If a fighter has not fought in around three years, the model uses their form from shortly after their last fight.

### Precautions when using the tool
I would recommend using the model on fighters who have at least 3 fights in the UFC. The app will let you know if a fighter has less than that. If the model has no record for either fighter, there is no prediction.

## Using the Predictions in Your Own Code
The project includes an API, which lets other programs ask for predictions and data. To start it, run `python -m ufcdata serve` and go to http://127.0.0.1:8000/docs to see everything in one place. These are the main addresses:

| Address | What it does |
|---|---|
| `/predict?a=&b=&red=` | Chance of each fighter winning, and how |
| `/matchup/red_blue?red=&blue=&weight_class=` | An upcoming fight in the same layout as `red_blue`, to use with your own model |
| `/matchup?a=&b=` | The inputs for a fight in the same layout as `model_fights` |
| `/fighters/{name}` | A fighter's profile and UFC record |
| `/fights` | Fights by fighter, weight class, method or date |
| `/datasets/{table}` | Download a full table |
| `/refresh` (POST) | Pull the latest fights, takes around 2 minutes |

The API does not have a login, so I would not recommend hosting it publicly as is.
