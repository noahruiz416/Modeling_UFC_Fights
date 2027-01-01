# Release Notes

## Unreleased

A prediction with a `date` other than that of the booked fight is no longer saved as that fight. Before, it took the event, the odds and the date of the booking, and it could replace your real prediction in the record. Questions about another day or with the corners swapped no longer count in the record, also those you saved before.

Security changes for a server with a key: `/docs` is off, `/v1/health` no longer shows the error of a failed update, requests are limited to 1 MB, and the website has a Content-Security-Policy. The Docker container no longer runs as root. If you have volumes from an earlier version, [give them to the new user](api.md#putting-it-online) before you start it.

A fighter whose stance is unknown no longer counts as not being a southpaw. The chance of winning changes by at most 1.6 percentage points, and by much less for most fights. The [model card](model-card.md#unitary-results) has the results. The predictions in `app/` have the change since the update on January 1, 2027. The update added 68 lines to the ledger, and the earlier lines stay as they were. No upcoming fight has a different favorite.

The same update is the first with the combined record of Matthieu Duclos. On the 1,790 past fights with odds, the app now shows 67.0% for Version 3 and 69.6% for the odds.

A damaged page from another prediction app can no longer hold up the server during an update.

In the API website’s fighter search, Escape dismisses pending results. A slow response can no longer replace a newer query. If the connection drops, press Enter to retry without losing the matchup.

Use **Upcoming cards** above the fighter fields to search across events by fighter, event number, date or division. Results are grouped by date and event. Choose a bout to see its breakdown, then return to the same search. Clear the search to browse the selected card. Cards without announced fights are skipped.

The snapshot now explains how to start a local server when opened directly and keeps matchup controls disabled until data loads. Fighter numbers identify the two search fields. Colors follow the assigned corner when you swap fighters, and a message explains how to restore the pick form. The finish breakdown explains why rounded percentages may not total 100%.

Predictions still load when live results are unavailable. Adjusting rounds, weight or corners keeps an unsaved pick for the current fight. Swapping the fighters back restores the pick form in card order.

`serve --update-hours 0` disables scheduled updates even when `UFC_UPDATE_HOURS` is set. Omit the flag to inherit the environment setting. Negative intervals still disable scheduling. Both settings reject nonfinite and oversized intervals at startup.

## December 28, 2026

The code in `ufcdata` is now grouped into `collect`, `modeling`, `tracking` and `server`. The commands, the API and the predictions did not change. However, imports in your own scripts need the new names, for example `from ufcdata.modeling import model` instead of `from ufcdata import model`. The API is now at `ufcdata.server.api:app`.

The web app in `app/` now saves your picks only in the browser. Support for the storage of a Claude artifact was removed, so picks saved there do not carry over.

The [contributor guide](../.github/CONTRIBUTING.md) explains how to run tests without downloading fight records. Pull requests now include a test workflow that checks whether the tests changed the prediction ledger.

## December 26, 2026
This release allows you to run the predictor as your own website and to call the model from other programs. Predictions are now saved in a database and graded after each fight. The release also improves how the model predicts the way a fight will end, and corrects the predictions for fighters making their UFC debut.

### New Features
- An API that other programs can use to request a prediction. It returns each fighter's chance of winning, the ways the fight could end and the reasons for the prediction. Examples can be found in the [API Guide](api.md)
- A database, stored in `data/ufc.db`, which saves predictions, your picks, the coefficients of each model and the rating of each fighter over time. Predictions are never edited, and only the last one made before a fight is counted
- A website with pages for predictions, upcoming cards, saved predictions, the record so far and the history of each fighter
- Automatic updates. If the server is started with `--update-hours 24`, it will get new results, retrain the model and grade past predictions once a day

### Model Changes
The model for how a fight ends now looks separately at what a fighter does and what they allow their opponents to do. I tested it on 2,065 fights from 2023 to 2026, using multiclass log loss, where lower is better. Over the six ways a fight can end, the log loss went from 1.566 to 1.550, although there was almost no gain on the 2026 fights.

The model for who wins is still Version 3, a logistic regression with 63 features. Around 140 changes were tested, and none of them was clearly better.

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

### Update on December 27, 2026
- Retired fighters are now rated on their form shortly after their last UFC fight. Previously their ratings continued to decrease every year. For example, Khabib Nurmagomedov's chance against Justin Gaethje went from 63% to 86%
- This only applies to fighters who are not booked. I tested the same change on 85 real fights in which a fighter returned after around three years or more, and it did not improve the predictions. The log loss was 0.644 with the older ratings and 0.631 with the current ones, a difference that is within sampling error. For this reason, a returning fighter is still rated as of today
- A scheduled fight requested by name now includes the corner, number of rounds and date of the card
- The Docker files have been tested, including a restart with saved data

### Reliability Update on December 27, 2026
These changes protect the saved predictions and the data behind them. The model features, hyperparameters and method are the same.
- The ledger now closes at the first fight of a card. ESPN sometimes gives a card the time of its main fights, which happened on 3 of 212 UFC cards since 2022. For UFC 287 the difference was four hours, so a prediction could have been added after the card had started
- A card is also closed once ESPN reports that one of its fights is under way or finished, and it stays closed if ESPN later gives it a new time on the same day. The update stops if the clock of the computer is more than two minutes slow
- If ESPN does not name a winner, the result is now checked against the UFC data before it is saved. ESPN still has no winner for one decision from February 2026, and a saved result is never changed
- The update now stops if a downloaded file is incomplete or has a value it does not know. Previously, a file with a third of its rows was accepted, and the model would have been retrained on part of the history. The message explains what to do. To go on with the saved files, run `python -m ufcdata update --no-download`
- Only one update can run at a time, including one started by hand while the server is running. A stopped update can no longer leave half a line in the ledger
- Matthieu Duclos had his two UFC fights saved under two spellings, so he was treated as two fighters. After combining them, Version 3 still picks 66.4% of winners from 2023 to 2026. On the 1,790 fights that now have odds, it picks 66.9% of winners and the odds pick 69.6%. This will reach the app and the ledger with the next update
- Every page of the website now has its own title, and the Predict page has a heading for screen readers

### Known Issues
- No saved prediction has been graded on a real fight yet. The first will be on the January 16, 2027 card. The grading was tested on a copy with synthetic results, including a draw, a cancelled fight, a late replacement and two debuts.
- The betting odds are still more accurate than the model. On the same 1,789 fights, the odds picked 69.6% of winners and the model picked 67.0%. This was before the Matthieu Duclos correction above. The README, the model card and the first paper use 1,788 fights and 66.9%, since their tables were made before the Jean Silva correction as well.

### Repository checks on December 28, 2026

The [contributor guide](../.github/CONTRIBUTING.md#what-belongs-in-git) lists the research outputs kept in Git and explains how to check staged files.
