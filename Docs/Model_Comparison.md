# Model Comparison: V.1, V.2 and V.3

## Summary
This file compares the original CatBoost model with the two versions that came after it. On fights that none of the models had seen, V.3 picked 65.9% of winners, V.2 picked 64.0% and V.1 picked 56.1%. In addition always picking the red corner would get 55.6%, so V.1 was barely better than that.

## How the models were compared
- All three models were tested on 2,259 fights, from August 6, 2022 to December 12, 2026
- V.1 is the saved `catBoost_final.pkl` file from the original repo, which was trained on fights up to July 30, 2022
- V.2 and V.3 were retrained for this test using the same cutoff

To run this yourself see [examples/compare_old_model.py](../examples/compare_old_model.py)

## Results

| | V.1 | V.2 | V.3 | Always pick Red |
|---|---|---|---|---|
| Accuracy | 56.1% | 64.0% | 65.9% | 55.6% |
| Log Loss (lower is better) | 0.869 | 0.637 | 0.620 | |
| Picked Red | 87% | 56% | 66% | 100% |

V.3 picks Red more often than V.2 because the red corner is now a feature.

V.1 was also too confident. On its most confident picks it gave the fighter an 88% chance on average, however those fighters only won 59% of the time. For comparison, when V.2 gave a fighter around 74%, they won 77% of the time.

## Why did V.1 report 71% accuracy?
- **Red always won before March 2010.** The source lists the winner first for these fights, and that fighter became the red corner. Around 16% of the test data came from this period
- **The data was split at random.** The model was tested on fights from the same years that it was trained on, instead of future fights
- **Always picking Red already got 65.5% on that test data.** Because of this, 71% was only an improvement of around 5 points
- **Missing reach was imputed with 0.** When only one fighter had a reach listed, that fighter won 95% of the time (2010 and on), so a 0 told the model who lost

In addition SMOTE made the model favor Red and become too confident. After retraining on the original data without SMOTE, the model went from picking Red 87% of the time to 58%.

## What improved V.2?
Every model below was trained on fights before August 2022 and tested on the same 2,259 fights.

| Model | Accuracy | Log Loss |
|---|---|---|
| V.1 as saved | 56.1% | 0.869 |
| CatBoost, original data without SMOTE | 55.6% | 0.746 |
| CatBoost, clean data with the same 8 features | 55.8% | 0.733 |
| CatBoost, clean data without fighter names | 59.2% | 0.706 |
| CatBoost, new features | 63.6% | 0.646 |
| V.2, logistic regression with new features | 64.0% | 0.637 |

Based on these results the new features helped accuracy the most, followed by removing fighter names. The type of model did not make much of a difference. I went with logistic regression since it is simple and can explain each prediction.

## What improved V.3?
Each row was tested on 2,868 fights from 2017 to 2022, where V.2 has a log loss of 0.6532.

| Added to V.2 | Log Loss |
|---|---|
| Red corner | 0.6447 |
| Red corner and record before the UFC | 0.6413 |
| Red corner and stats adjusted for each opponent | 0.6405 |
| Red corner and skill ratings | 0.6400 |
| Red corner and career rating with other promotions | 0.6359 |
| All of them (V.3) | 0.6306 |

## Limitations
- V.3 still gets around a third of fights wrong
- The new features were designed after these fights had already happened, so upcoming fights will be the real test
- The betting odds are still better than V.3. See the [Model Card](Model_Card.md)
