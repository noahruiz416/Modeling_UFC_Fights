# Model card for UFC Fight Prediction Model, Version 3

This project has had three models. **Version 1** is the original: a CatBoost model (gradient-boosted decision trees) with 8 features, including the fighters' names. **Version 2** is an L2-regularized logistic regression on the differences between the two fighters' features, without an intercept. It drops the names and uses 29 features built only from earlier UFC fights. **Version 3** is the same kind of model with 34 more features, 63 in total. The new ones adjust for the strength of past opponents, include fights outside the UFC, and encode who has the red corner. This card describes Version 3.

Sections and prompts from the [model cards paper](https://arxiv.org/abs/1810.03993), version 2.

Jump to section:

- [Model details](#model-details)
- [Intended use](#intended-use)
- [Factors](#factors)
- [Metrics](#metrics)
- [Training data](#training-data)
- [Quantitative analyses](#quantitative-analyses)
- [Ethical considerations](#ethical-considerations)
- [Caveats and recommendations](#caveats-and-recommendations)

## Model details

- Person or organization developing model: Noah Ruiz

- Model date:
  12/26/26

- Model version:
  - 3.0

- Final Model type:
  - Logistic Regression

- Information about training algorithms, parameters, fairness constraints or other applied approaches, and features:
  - The model has 63 features. 60 of them are differences between the two fighters and 3 encode the red corner. The features are scaled by their standard deviation, the inverse L2 regularization strength is C = 0.01, and there is no intercept
  - It keeps the 29 features from Version 2, which cover record, quality of opponents, striking, grappling, age, reach, height, stance, knockout losses and time off
  - The new features are stats adjusted for each opponent, a career rating that includes other promotions, the record before the UFC and the red corner
  - The model is linear in the log-odds, so every prediction can be broken down into the exact contribution of each feature (its coefficient times its value)
  - The model is antisymmetric: swapping the two fighters and their corners turns a probability p into exactly 1 − p
  - A second model, a multinomial logistic regression, predicts how the fight ends given who wins: knockout, submission or decision. Its features are what each fighter does (strikes, knockdowns, takedowns, control, submissions and finishes) and what each one allows, adjusted for opponents. Multiplying by the win probability gives six joint probabilities, and the two for a decision add up to the probability that the fight goes the distance

- Paper or other resource for more information:
  - [First paper](paper.md), which lists all 63 features and their coefficients
  - [Second paper](paper-styles.md), which tests fighter archetypes and neural networks against this model
  - Code: [ufcdata/modeling/model.py](../ufcdata/modeling/model.py) and [ufcdata/modeling/ratings.py](../ufcdata/modeling/ratings.py)
  - Original model card: `Docs/Model_Card.md` in the repository of Version 1, which is not public

- Where to send questions or comments about the model:
  - https://github.com/noahruiz416/mma-analytics/issues

## Intended use

### Primary intended uses

- Allow fight fans to predict UFC fights, ideally for fighters that have at least 3 fights in the UFC
- Aid in the understanding of the features that predict a fighter winning. The coefficients are associations and not causal effects

### Primary intended users

- UFC Fight Fans

### Out-of-scope use cases

- Using the model to make bets on fights. The betting odds are more accurate than the model
- Predicting fights between fighters who have never fought in the UFC

## Factors

### Relevant factors

- The final model was trained on 8,452 fights, from January 2005 to December 12, 2026
- Recent fights count more. Sample weights decay exponentially with a half-life of 8 years
- Records and ratings use a fighter's full history, including fights before 2005

## Metrics

- Accuracy
- Log Loss

### Model performance measures

- The main metric is log loss, a proper scoring rule for probabilities where lower is better. It heavily penalizes a high probability on the wrong fighter. A constant 50% forecast scores 0.693
- Accuracy, the share of winners picked, is reported since it is easy to understand
- Version 1 used the F1 score, which only evaluates the predicted class and ignores the probability

### Approaches to uncertainty and variability

- The model is evaluated by walk-forward validation: each year was predicted by a model that was only trained on earlier years
- The features and hyperparameters were selected on 2017 to 2022, so the results below are from the holdout period, 2023 and on. Earlier versions had already been evaluated on that period, so it is not a fully independent test

## Training data

### Datasets

- https://github.com/Greco1899/scrape_ufc_stats
- ESPN, for around 57,000 fights outside the regular UFC cards

### Preprocessing

- Before March 21, 2010 the source always lists the winner first, so the order of the fighters is randomized
- If one fighter is missing their age, height, reach or stance, it is removed for both fighters. Otherwise the missingness itself predicts who loses, which is a form of target leakage
- Draws and no contests are not used to train the model
- Every feature only uses fights from before the date of the fight, which prevents target leakage

## Quantitative analyses

### Unitary results

On December 26, 2026 I corrected one past fight that was credited to the wrong Jean Silva. The tables in this repository were created before the correction. After it, Version 3 picks 66.4% of winners instead of 66.3%. The model for how fights end was also replaced that day. On 2,065 fights from 2023 to 2026, its log loss over the six possible outcomes went from 1.566 to 1.550.

On January 1, 2027 I corrected the stance feature, which counted a fighter with an unknown stance as not being a southpaw. Now the feature is left out if either stance is unknown. This is the case in 157 of 8,452 fights. I trained Version 3 in both ways and tested it on the same fights. The log loss went from 0.63064 to 0.63057 on 2,868 fights from 2017 to 2022, and from 0.61700 to 0.61698 on 2,069 fights from 2023 to 2026. Both differences are within the margin of error, so this corrects the input but does not make the model measurably better. The tables were created before this correction. The predictions in `app/` and new lines in the ledger use it.

- Results on 2,069 fights from 2023 to 2026:

| | Version 3 | Version 2 |
|---|---|---|
| Accuracy | .663 | .647 |
| Log Loss | .618 | .634 |

### Compared to betting odds

- Results on the 1,788 fights that have odds:

| | Betting odds | Version 3 | Version 2 |
|---|---|---|---|
| Accuracy | .696 | .669 | .650 |
| Log Loss | .592 | .613 | .631 |

### Results by type of fight

- Both fighters have fought in the UFC before: .671 accuracy
- At least one fighter is making their debut: .631 accuracy

### Calibration

The holdout fights are grouped by the probability that the model gave its predicted winner.

| Mean predicted probability | Observed win rate | Fights |
|---|---|---|
| 52% | 54% | 365 |
| 57% | 59% | 382 |
| 62% | 65% | 367 |
| 67% | 68% | 335 |
| 74% | 76% | 440 |
| 85% | 83% | 180 |

## Ethical considerations

### Data

- Upcoming cards change often, so predictions may be for fights that end up being cancelled
- The sport changes over time, so the model should be retrained after each event

### Risks and harms

- The model favors younger fighters with a longer reach, so it may underrate older fighters who continue to win

## Caveats and recommendations

- The model does not know about injuries, short notice changes, missed weight or training camps
- I designed the features after the holdout fights had already happened. Because of this the first prospective test will be the card on January 16, 2027
- When the model and the betting odds are 15 points or more apart, the odds have been more accurate
- The model does not use the archetype of a fighter as a feature. I tested fighter archetypes and neural networks, and neither improved the predictions
- ESPN is missing records for some older fighters, so their record before the UFC is left blank
