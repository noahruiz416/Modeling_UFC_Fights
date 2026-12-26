# Release Notes

## December 26, 2026
This release allows you to run the predictor as your own website and to call the model from other programs. Predictions are now saved in a database and graded after each fight. The release also improves how the model predicts the way a fight will end, and corrects the predictions for fighters making their UFC debut.

### New Features
- An API that other programs can use to request a prediction. It returns each fighter's chance of winning, the ways the fight could end and the reasons for the prediction. Examples can be found in the [API Guide](API.md)
- A database, stored in `data/ufc.db`, which saves predictions, your picks, the weights of each model and the rating of each fighter over time. Predictions are never edited, and only the last one made before a fight is counted
- A website with pages for predictions, upcoming cards, saved predictions, the record so far and the history of each fighter
- Automatic updates. If the server is started with `--update-hours 24`, it will get new results, retrain the model and grade past predictions once a day

### Model Changes
The model for how a fight ends now looks separately at what a fighter does and what they allow their opponents to do. I tested it on 2,065 fights from 2023 to 2026, using log loss, an error score where lower is better. Over the six ways a fight can end, the log loss went from 1.566 to 1.550, although there was almost no gain on the 2026 fights.

The model for who wins is still Version 3, a weighted sum of 63 inputs. Around 140 changes were tested, and none of them was clearly better.

### Bug Fixes
- Fighters making their UFC debut were missing much of their record outside the UFC, and in many cases their age, height and reach. For the 23 upcoming fights that include a fighter with no UFC fights, the predictions changed by 5 points on average and the predicted winner changed in 3
- A win in 2024 was credited to the wrong Jean Silva. After the correction, Version 3 picks 66.4% of winners from 2023 to 2026 instead of 66.3%
- When a fighter was replaced shortly before a fight, the prediction was only counted if it was correct. These fights are no longer counted
- The web app did not open after every saved card had taken place
- A single outdated card could cause the entire update to fail
- A saved pick could be assigned to the wrong fighter if the corners changed

### Before You Upgrade
- `/` now opens the website. The data summary that was previously there has moved to `/status`.
- The server only accepts requests from your own computer unless `UFC_API_KEY` is set.
- The first start rebuilds the ratings, which can take a couple of minutes.

```bash
git pull
pip install -e .
python -m ufcdata update
python -m ufcdata serve --update-hours 24   #go to http://localhost:8000
```

### Known Issues
- The ratings of retired fighters continue to decrease over time, so these fighters may be underrated. This can change a prediction by 20 points or more.
- If a scheduled fight is requested by name, the corner and number of rounds are not included. To include them, use the `cid` from `/v1/cards`.
- The Docker files have not been tested.
- No saved prediction has been graded on a real fight yet. The first will be on the January 16, 2027 card.
- The betting odds are still more accurate than the model. On the same 1,789 fights, the odds picked 69.6% of winners and the model picked 67.0%.
