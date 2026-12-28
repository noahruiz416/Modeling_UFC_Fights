# Fighting Styles and Neural Networks

This folder contains the code used in the [second paper](../../docs/paper-styles.md). It asks whether fighting styles or neural networks can improve on Version 3, the current model. Version 3 is a logistic regression, which adds up 63 weighted inputs and converts the total to a probability.

Neither did. On 2,069 fights from 2023 to 2026, none of the seven finalists performed better than Version 3.

## How to Run It
```bash
pip install -e ".[dev,research]"
python -m ufcdata build                  #only needed once, creates the data
python research/neural/final_test.py     #scores the seven finalists, takes around 11 minutes
```

## What Is in Each File

| File | What it has |
|---|---|
| `data.py` | Builds the inputs: Version 3's 63, the 22 style rates and each fighter's last 12 fights |
| `common.py` | Splits the fights by year, fits Version 3 and measures the gain |
| `styles.py` | Sorts fighters into style groups |
| `similar.py` | Past results against opponents with a similar style |
| `fighter_vectors.py` | A network that summarizes each fighter in 16 numbers without being told who won |
| `tabular_nets.py` | Networks that see the same inputs as Version 3 |
| `career_nets.py` | Networks that read a fighter's past fights |
| `final_test.py` | Runs and scores the seven finalists |
| `PLAN.md` | The test plan, written before the final scoring |
| `final_scores.csv` | Results on 2023 to 2026 |
| `selection_scores.csv` | Results for all 172 configurations on 2017 to 2022 |

## Reading the Scores
 - `log_loss` measures how accurate the percentages are. Lower is better.
 - `gain` is the drop in log loss compared with Version 3. A negative number means the model performed worse.
 - `standard_error` is how much the gain would vary by chance. A gain smaller than about two standard errors could easily be luck.
 - `low` and `high` are the 95% interval for the gain.

The search on 2017 to 2022 was run in a separate workspace. This folder has the finalists and all of the networks, but not the script for every configuration.
