# Model Comparison: V.1 vs V.2

## Summary
This file compares the original CatBoost model with the new model. On fights that neither model had seen, V.2 picked 64.0% of winners and V.1 picked 56.1%. In addition always picking the red corner would get 55.6%, so V.1 was barely better than that.

## How the models were compared
- Both models were tested on 2,259 fights, from August 6, 2022 to December 12, 2026
- V.1 is the saved `catBoost_final.pkl` file from the original repo, which was trained on fights up to July 30, 2022
- V.2 was retrained for this test using the same cutoff

To run this yourself see [examples/compare_old_model.py](../examples/compare_old_model.py)

## Results

| | V.1 | V.2 | Always pick Red |
|---|---|---|---|
| Accuracy | 56.1% | 64.0% | 55.6% |
| Log Loss (lower is better) | 0.869 | 0.637 | |
| Picked Red | 87% | 56% | 100% |

V.1 was also too confident. On its most confident picks it gave the fighter an 88% chance on average, however those fighters only won 59% of the time. For comparison, when V.2 gave a fighter around 74%, they won 77% of the time.

## Why did V.1 report 71% accuracy?
- **Red always won before March 2010.** The source lists the winner first for these fights, and that fighter became the red corner. Around 16% of the test data came from this period
- **The data was split at random.** The model was tested on fights from the same years that it was trained on, instead of future fights
- **Always picking Red already got 65.5% on that test data.** Because of this, 71% was only an improvement of around 5 points
- **Missing reach was imputed with 0.** When only one fighter had a reach listed, that fighter won 95% of the time (2010 and on), so a 0 told the model who lost

In addition SMOTE made the model favor Red and become too confident. After retraining on the original data without SMOTE, the model went from picking Red 87% of the time to 58%.

## What improved the model?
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

## Limitations
- V.2 still gets more than a third of fights wrong
- It is weaker when a fighter is making their UFC debut, with 61.7% accuracy compared to 64.5% for all other fights
- The new features were designed after these fights had already happened, so upcoming fights will be the real test
- Neither model has been compared to betting odds
