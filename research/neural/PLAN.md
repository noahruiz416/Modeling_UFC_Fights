# Test plan

This plan was written on December 26, 2026, before any of these models had been scored on 2023 to 2026. The original text is included at the bottom without changes. In summary, the plan was as follows:

- **Data.** Fights from January 1, 2023 on. Each year is predicted by models refitted on earlier years only. No setting may change after this point.
- **Baseline.** Version 3, the current model: a logistic regression with 63 features.
- **Seven finalists.** Version 3 plus one of the following, except the last, which is a model of its own:
  1. A style group for each fighter, with three groups
  2. The same with four groups
  3. The 22 style rates, with no grouping
  4. The 16-dimensional embedding that a network learns from each fighter's history
  5. Past results against opponents with a similar style
  6. A small correction from the network that keeps a state for every fighter
  7. A small neural network that sees both fighters' features and style rates
- **Measure.** The average drop in log loss compared with Version 3, with a 95% interval from resampling event dates.
- **Rule.** Replace Version 3 only if the interval of the gain is above zero with a Bonferroni correction for seven comparisons, which is a 99.29% interval.
- **Check.** The code must reproduce the forecasts for 2022 from the first stage.

None of the seven models met the rule. The scores are in [final_scores.csv](final_scores.csv).

## Original text

```
# Test plan, written before any 2023-2026 result for these models was looked at
Data: fights from 2023-01-01 on. Each year is predicted by models refitted on earlier years only. No setting may change after this point.
Baseline: Version 3 (63 inputs, logistic regression, C=.01, 8-year half-life).
Finalists, one or two per approach, settings taken from the 2017-2022 comparison:
1 groups3   V.3 + style group (k-means, 3 groups on 12 how-they-fight rates, one-hot, none if <3 UFC fights). The readable reference.
2 groups4   same with 4 groups. Best grouping on 2017-2022.
3 rates     V.3 + the 22 style rates themselves (no grouping), logistic, C=.01
4 vectors   V.3 + difference of learned 16-number fight-history vectors, Ce=.01
5 similar   V.3 + past results against similar-style opponents, matchups/best.py unchanged (c=3)
6 state     V.3 + fighter-state network correction (tgn_wide, 5 seeds)
7 pair      small network on both fighters' V.3 inputs + style rates (pair, 10 seeds). Best of all 172 on 2017-2022.
Measure: mean log loss gain over V.3, 95% interval from resampling event dates (10,000 draws).
Rule: replace V.3 only if the interval corrected for 7 comparisons (99.29%) is above zero. Also report accuracy, Brier, by-year gains.
Check: the 2022 fold must reproduce the logits from the selection study.
```
