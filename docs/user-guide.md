# Reading a UFC prediction

For a quick matchup, [run the snapshot](../README.md#quick-start). The snapshot includes fighter records and a copy of the schedule. Check the dates at the bottom of the page before relying on a card.

## Find a fight

Open **Upcoming cards** above the fighter fields. **Search all cards** accepts a fighter, division, date or event number. Try `flyweight`. Each result shows the event and both fighters, so you can tell rematches apart.

Select a bout to load the matchup. Return to **Upcoming cards** to see the same results. **Clear** or Escape in the search field takes you back to the selected event. If all the scheduled events have passed, you can still compare fighters by name.

For a hypothetical fight, select a name in **Fighter 1** and **Fighter 2**. Set the weight class and number of rounds. Those choices affect how the fight might end. The red corner also affects the win estimate because the UFC often assigns it to the higher-ranked fighter. Leave it unset if you don't know.

## Read the percentages

A fighter with a 60% win chance can still lose four times in ten. To see how often that happened in past predictions, open **Scoreboard → Calibration**.

- **How it could end** splits each fighter’s chance across knockout, submission and decision. A 20% submission figure means a 20% chance of that fighter winning by submission across all outcomes. Rounding can put the six displayed figures a point above or below 100%.
- **Why the model leans that way** shows which fighter benefits from each factor. If Age points toward the underdog, age helped their estimate even though the other fighter remains the favorite.
- **Tale of the tape** compares UFC statistics. Treat the numbers cautiously for fighters with fewer than three UFC fights. If both lack usable records, the app leaves the prediction blank.

### Fighter styles

After five UFC fights, a fighter can appear in one of six groups based on career statistics. The app also shows three similar fighters. These comparisons don't affect the pick.

The fit describes how often a fighter lands in the same group when their fights are resampled with replacement. Firm means at least 80%, fair means 50% to 79%, and loose means below 50%.

### Retired fighters

After roughly three years away, an unbooked fighter gets an estimate based on their age, inactivity and ratings six months after their last UFC fight. Later appearances in other promotions don't count toward that estimate. For a scheduled return, the time away counts.

## Save a pick

Open a scheduled bout and choose a winner under **Your pick**. You can add your own probability, a paper bet or another app’s pick. Select **Save pick** before the card starts. If you've swapped the fighters, select **Swap** again to restore the official order and the form.

A paper bet keeps the quoted odds when you save it. Changing the side or amount places it again. The card start locks picks. **My picks** shows the outcome once your snapshot includes the result.

If your picks seem to be missing, check the browser profile and address. `localhost:8080` and `127.0.0.1:8080` have separate storage. Clearing site data also clears your picks.

## Compare results

**Scoreboard** compares predictions with betting odds and other apps. The paper betting chart uses hypothetical $10 stakes. **Experiments** compares model versions. Lower log loss means the probabilities fit the outcomes better. A confident wrong pick carries a particularly large penalty.

See the [model comparison](model-comparison.md) for the fights and training dates behind those figures.

## Running your own copy

The [full server](api.md) adds fighter histories and a SQLite database. Its **Predict** page previews a matchup. Choose **Save prediction** to keep it under **Saved**. The server and the snapshot keep separate records.
