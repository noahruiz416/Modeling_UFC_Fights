# Maintenance

This page is for whoever keeps the published predictions up to date.

## After each UFC event

1. Wait until the UFC data has the results, which can take a day or two. If the update is run earlier, a fight without a winner at ESPN will wait for the next update.
2. Run `python -m ufcdata update` from the root of the repository.
3. Commit `ledger/`, `app/` and `data/espn` together.

Before a card starts, push the predictions for it. The time of the push is what shows others that the predictions came first. The first saved predictions that can be graded are for January 16, 2027.

## Reading the records

- A winner in `ledger/results.csv` is kept as it was first saved, even if the result is overturned later. The database takes its results from the UFC data, so the two records can differ for such a fight.
- Fighters who have been away for around three years are rated on their form 180 days after their last fight, unless they are booked.
- An update prints a message when an ESPN athlete moves to another fighter id. This usually means that the source used a second spelling, which belongs in `ALIASES` in `ufcdata/collect/clean.py`.

## Why some figures differ

- One fight was credited to the wrong Jean Silva and later corrected. The tables were made before the correction, so 66.3% and 66.4% both appear for Version 3.
- The number of fights with odds depends on the run. It is 1,788 in the README, the model card and the first paper, 1,789 after the Jean Silva correction and 1,790 after two records of Matthieu Duclos were combined. The model picked 66.9%, 67.0% and 66.9% of winners, and the odds picked 69.6% each time.
- To reproduce the tables in the README and the model card, remove the age rule in `_Resolver` and the Duclos line in `ALIASES`, both in `ufcdata/collect/clean.py`, restore the first version of `data/espn/athletes.csv` with `git show 52d3fea:data/espn/athletes.csv` and run the experiments.

## Dependencies

`scikit-learn` is limited to versions before 1.14, because the code uses the `C` setting that 1.14 removes.
