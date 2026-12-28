# Fighter Archetypes

This folder tests two ideas from the [second paper](../../docs/paper-styles.md):
 1. Do a fighter's career statistics put them in a group with similar fighters, and does the group match their reputation?
 2. Does knowing the group improve the predictions?

The groups matched reputation in most cases, but they did not improve the predictions. The method produced six groups: maulers, knockout artists, brawlers, submission hunters, point fighters and technical kickers. Adding them to Version 3, the current model with 63 inputs, changed 29 of 2,069 picks from 2023 to 2026, and 14 of the new picks were right.

## How to Run It
```bash
python -m ufcdata build                  #only needed once, creates the data
python research/archetypes/groups.py     #finds and checks the groups, under two minutes
python research/archetypes/inputs.py     #tests them as inputs, around four minutes
```
The groups themselves are defined in [ufcdata/modeling/archetypes.py](../../ufcdata/modeling/archetypes.py), because the app also uses them. Their centers are saved so that the names stay the same when new fights are added.

## What Is in Each File

| File | What it has |
|---|---|
| `profiles.csv` | Averages for each archetype |
| `fighters.csv` | Every fighter with five or more UFC fights, their archetype, and how often they land in each one |
| `reputations.csv` | 41 well-known fighters, what they are known for and where they landed |
| `group_counts.csv` | How stable the groups are with 3 to 12 of them |
| `input_scores.csv` | Predictions with and without the archetypes |
| `matchups.csv` | How often each archetype beat the others, next to what Version 3 expected |

## Reading the Results
 - The shares in `fighters.csv` come from drawing each fighter's own fights again at random, 500 times. Close to 1 means the label is firm.
 - `placement_seen_before` marks 13 fighters whose group I had already seen when I wrote the reputations down. The other 28 give a fairer estimate, and 15 of them matched.
 - `gain` is the drop in log loss, which measures how accurate the percentages are. A negative number means the model performed worse. `Rating` and `Rating and age` are compared with a coin flip, and everything else with the same model without the archetype.
