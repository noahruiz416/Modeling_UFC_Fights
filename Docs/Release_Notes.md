# Release Notes

## December 26, 2026
You can now run the predictor as your own website and call it from other programs. Every prediction is saved and graded after the fight. This release also improves how the model predicts the way a fight ends, and fixes the predictions for fighters making their UFC debut.

### New
- **API.** Any program can ask for a prediction. It returns each fighter's chance of winning, how the fight could end, and the reasons. The [API Guide](API.md) has examples.
- **Database.** Predictions, your picks, the weights of each model and each fighter's rating over time are saved in one file, `data/ufc.db`. Predictions are never edited, and only the last one before a fight counts.
- **Website.** It has pages for predictions, upcoming cards, saved predictions, the record so far and each fighter's history.
- **Automatic updates.** Start the server with `--update-hours 24` and it gets new results, retrains and grades past predictions every day.

### Better Predictions
- **How a fight ends.** The model now looks separately at what a fighter does and what they allow. I tested it on 2,065 fights from 2023 to 2026. Its log loss, an error score where lower is better, went from 1.566 to 1.550 over the six ways a fight can end. The gain was close to zero in 2026.
- **Who wins.** This is still Version 3, the weighted sum of 63 inputs. Around 140 changes were tried and none was clearly better.

### Fixed
- Fighters making their UFC debut were missing much of their record outside the UFC, and often their age, height and reach. In the 23 upcoming fights with someone who has no UFC fights yet, the prediction moved by 5 points on average and 3 picks changed.
- A 2024 win was credited to the wrong Jean Silva. With this corrected, Version 3 picks 66.4% of winners from 2023 to 2026 instead of 66.3%.
- When a fighter was replaced late, the prediction was only counted if it turned out right. These fights are no longer counted.
- The web app did not open once every saved card had passed.
- One leftover card could stop the whole update.
- A pick could end up on the wrong fighter if the corners changed.

### Before You Upgrade
- `/` now opens the website. The data summary that was there has moved to `/status`.
- The server only answers your own computer unless you set `UFC_API_KEY`.
- The first start rebuilds the ratings, which can take a couple of minutes.

```bash
git pull
pip install -e .
python -m ufcdata update
python -m ufcdata serve --update-hours 24   #go to http://localhost:8000
```

### Known Issues
- Ratings for retired fighters keep fading with time, although the user guide says they are judged on their form shortly after their last fight. This can change a matchup by 20 points or more.
- Asking for a booked fight by name leaves out the corner and number of rounds. Use its `cid` from `/v1/cards` to include them.
- The Docker files have not been tested.
- No saved prediction has been graded on a real fight yet. The first will be the January 16 card.
- The betting odds still pick more winners than the model, 69.6% against 67.0% on the same 1,789 fights.
