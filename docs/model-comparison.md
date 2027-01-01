# Model comparison: Versions 1, 2 and 3

## Summary

This file compares the original model with the two versions that came after it. On fights after the training cutoff of all three models, Version 3 picked 65.9% of winners, Version 2 picked 64.0% and Version 1 picked 56.1%. Always picking the red corner would get 55.6%, so Version 1 was only slightly better than that.

## The three versions

| Version | What it is | What makes it different |
|---|---|---|
| Version 1 | The original project's model. A gradient-boosted decision tree ensemble, trained with CatBoost. | It has 8 features, including the fighters' names. It was evaluated on a random split, so later fights leaked into training. |
| Version 2 | An L2-regularized logistic regression on the differences between the two fighters' features, without an intercept. | Names are removed. It has 29 features built only from earlier UFC fights, and it is evaluated only on later fights. |
| Version 3 | The same kind of logistic regression as Version 2. | It adds 34 features, for 63 in total. They adjust for the strength of past opponents, include fights outside the UFC, and encode who has the red corner. |

The tables below use log loss, a proper scoring rule for probabilities where lower is better. It heavily penalizes a high probability on the wrong fighter. A constant 50% forecast scores 0.693.

## How the models were compared

- All three models were tested on 2,259 fights, from August 6, 2022 to December 12, 2026
- Version 1 is the saved `catBoost_final.pkl` file from the original repo, which is not public. It was trained on fights up to July 30, 2022
- Version 2 and Version 3 were retrained for this test using the same cutoff

To run this yourself see [examples/compare_old_model.py](../examples/compare_old_model.py). It needs that file.

## Results

| | Version 1 | Version 2 | Version 3 | Always pick Red |
|---|---|---|---|---|
| Accuracy | 56.1% | 64.0% | 65.9% | 55.6% |
| Log Loss (lower is better) | 0.869 | 0.637 | 0.620 | |
| Picked Red | 87% | 56% | 66% | 100% |

Version 3 picks Red more often than Version 2 because the red corner is now a feature.

Version 1 was also poorly calibrated and overconfident. On the picks with its highest probabilities it gave the fighter 88% on average, however those fighters only won 59% of the time. For comparison, when Version 2 gave a fighter around 74%, they won 77% of the time.

## Why did Version 1 report 71% accuracy?

- Target leakage through the corner: Red always won before March 2010, since the source lists the winner first for these fights and that fighter became the red corner. Around 16% of the test data came from this period
- Temporal leakage: the data was split at random. Because of this, the model was tested on fights from the same years that it was trained on, instead of future fights
- A high base rate: always picking Red already got 65.5% on that test data. Because of this, 71% was only an improvement of around 5 points
- Target leakage through missing values: missing reach was imputed with 0. When only one fighter had a reach listed, that fighter won 95% of the time (2010 and on), so a 0 told the model who lost

The original also used SMOTE, which balances the classes by interpolating synthetic examples of the smaller one. It made the model favor Red and become overconfident. After retraining on the original data without it, the model went from picking Red 87% of the time to 58%.

## What improved Version 2?

Every model below was trained on fights before August 2022 and tested on the same 2,259 fights.

| Model | Accuracy | Log Loss |
|---|---|---|
| Version 1 as saved | 56.1% | 0.869 |
| CatBoost, original data without SMOTE | 55.6% | 0.746 |
| CatBoost, clean data with the same 8 features | 55.8% | 0.733 |
| CatBoost, clean data without fighter names | 59.2% | 0.706 |
| CatBoost, Version 2's features | 63.6% | 0.646 |
| Version 2, logistic regression with the same features | 64.0% | 0.637 |

Based on these results, the new features helped accuracy the most, followed by removing fighter names. The model class did not make much of a difference. I went with logistic regression since it is simple and each prediction splits exactly into feature contributions.

## What improved Version 3?

Each row was tested on 2,868 fights from 2017 to 2022, where Version 2 has a log loss of 0.6532.

| Added to Version 2 | Log Loss |
|---|---|
| Red corner | 0.6447 |
| Red corner and record before the UFC | 0.6413 |
| Red corner and stats adjusted for each opponent | 0.6405 |
| Red corner and skill ratings | 0.6400 |
| Red corner and career rating with other promotions | 0.6359 |
| All of them (Version 3) | 0.6306 |

## What did not improve on Version 3?

I also tested fighting styles and neural networks. Seven models were selected on 2017 to 2022 and evaluated once on 2,069 holdout fights from 2023 to 2026. None of them beat Version 3, which has a log loss of 0.6177 there. The seven scored between 0.6178 and 0.6196. I also clustered fighters into six archetypes, such as mauler and knockout artist, and added those to Version 3, which scored 0.6181. The [second paper](paper-styles.md) covers them.

## Limitations

- Version 3 still gets around a third of fights wrong
- The new features were designed after these fights had already happened, so upcoming fights will be the real test
- The betting odds are still more accurate than Version 3. See the [Model Card](model-card.md)
