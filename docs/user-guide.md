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
Fighters with at least 5 UFC fights are assigned to one of six clusters of similar career stats: mauler, knockout artist, brawler, submission hunter, point fighter or technical kicker. The app also lists the three most similar fighters. A firm fit means that the fighter is placed in the same group in at least 80% of bootstrap samples, which redraw their own fights with replacement. A fair fit is 50% to 79%, and anything below that is loose.

The group is only a description of the fighter. It is not used in the prediction, since it did not improve the results when I tested it.

### My Picks
When you load an upcoming fight you can save your own pick, along with your percentage, a paper bet and who the other apps picked. Once the fight is over, your record will appear under My picks. A paper bet keeps the odds from when you saved it, and picks lock once the card starts.

### Scoreboard
This compares the model to the betting odds and to other apps. You can also see what would have happened if you bet on every fight where the model and the odds disagree.

### Experiments
This shows every version of the model that I tested and how much each idea helped. Two names come up often:
  - Version 2 is the previous model. It uses 29 features built only from earlier UFC fights
  - Version 3 is the current model. It adds 34 features that adjust for the strength of past opponents, include fights outside the UFC, and encode who has the red corner

Log loss is the main metric. It measures the quality of the probabilities and not only of the picks, and lower is better.

### Retired Fighters
Retired fighters can be matched up as well. If a fighter has not fought in around three years, the model uses their age, time off and ratings from shortly after their last UFC fight. Fights in other promotions after that are not counted. A fighter who is booked for an upcoming card is always rated as of today, since their time away is part of the matchup.

### Precautions when using the tool
I would recommend using the model on fighters who have at least 3 fights in the UFC. The app will let you know if a fighter has less than that. If the model has no record for either fighter, there is no prediction.

## Running Your Own Copy
`python -m ufcdata serve` starts a version of this app that saves everything to a database, shows the rating history of each fighter, and answers other programs. The [API Guide](api.md) covers how to start it, call it and put it online.
