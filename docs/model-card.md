# Model card for UFC Fight Prediction Model, Version 3

This project has had three models. **Version 1** is the original: a CatBoost model (many small decision trees combined) with 8 inputs, including the fighters' names. **Version 2** is a logistic regression, which adds up weighted inputs and converts the total to a probability. It drops the names and uses 29 inputs built only from earlier UFC fights. **Version 3** is the same kind of model with 34 more inputs, 63 in total. The new ones adjust for the strength of past opponents, include fights outside the UFC, and record who has the red corner. This card describes Version 3.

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
  - The model takes in 63 inputs. 60 of them are the difference between the two fighters and 3 are for the red corner
  - It keeps the 29 inputs from Version 2, which cover record, quality of opponents, striking, grappling, age, reach, height, stance, knockout losses and time off
  - The new inputs are stats adjusted for each opponent, a career rating that includes other promotions, the record before the UFC and the red corner
  - Each input has one weight, and the weighted inputs are added together to make the prediction. Because of this, every prediction can be broken down into the exact contribution of each input
  - If you swap the two fighters and their corners, the percentages swap as well
  - A second model predicts how the fight ends: knockout, submission or decision. It looks at what each fighter does (strikes, knockdowns, takedowns, control, submissions and finishes) and what each one allows, adjusted for opponents. Its two decision chances add up to the chance that the fight goes the distance

- Paper or other resource for more information:
  - [First paper](paper.md), which lists all 63 inputs and their weights
  - [Second paper](paper-styles.md), which tests fighter archetypes and neural networks against this model
  - Code: [ufcdata/modeling/model.py](../ufcdata/modeling/model.py) and [ufcdata/modeling/ratings.py](../ufcdata/modeling/ratings.py)
  - Original model card: https://github.com/noahruiz416/UFC-Fight-Prediction-Application-Model/blob/main/Docs/Model_Card.md

- Where to send questions or comments about the model:
  - https://github.com/noahruiz416/mma-analytics/issues

## Intended use

### Primary intended uses
- Allow fight fans to predict UFC fights, ideally for fighters that have at least 3 fights in the UFC
- Aid in the understanding of the inputs that predict a fighter winning

### Primary intended users
- UFC Fight Fans

### Out-of-scope use cases
- Using the model to make bets on fights. The betting odds are more accurate than the model
- Predicting fights between fighters who have never fought in the UFC

## Factors

### Relevant factors
- The final model was trained on 8,452 fights, from January 2005 to December 12, 2026
- Recent fights count more. The weight of a fight is cut in half every 8 years
- Records and ratings use a fighter's full history, including fights before 2005

## Metrics
- Accuracy
- Log Loss

### Model performance measures
- The main metric is log loss, which scores a probability and is better when lower. It penalizes a model for being confident and wrong. Always saying 50% scores 0.693
- Accuracy, the share of winners picked, is reported since it is easy to understand
- Version 1 used the F1 score, which only looks at the picks and ignores how confident they were

### Approaches to uncertainty and variability
- To test the model, each year was predicted by a model that was only trained on earlier years
- The inputs and settings were picked based on 2017 to 2022, so the results below are from 2023 and on

## Training Data

### Datasets
- https://github.com/Greco1899/scrape_ufc_stats
- ESPN, for around 57,000 fights outside the regular UFC cards

### Preprocessing
- Before March 21, 2010 the source always lists the winner first, so the order of the fighters is randomized
- If one fighter is missing their age, height or reach, it is removed for both fighters. Otherwise the missing value itself predicts who loses
- Draws and no contests are not used to train the model
- Every input only uses fights from before the date of the fight, so the model never sees the result it is asked to predict

## Quantitative analyses

### Unitary results:
On December 26, 2026 I corrected one past fight that was credited to the wrong Jean Silva. The tables in this repository were created before the correction. After it, Version 3 picks 66.4% of winners instead of 66.3%. The model for how fights end was also replaced that day. On 2,065 fights from 2023 to 2026, its log loss over the six possible outcomes went from 1.566 to 1.550.

- Results on 2,069 fights from 2023 to 2026:

| | Version 3 | Version 2 |
|---|---|---|
| Accuracy | .663 | .647 |
| Log Loss | .618 | .634 |

### Compared to betting odds:
- Results on the 1,788 fights that have odds:

| | Betting odds | Version 3 | Version 2 |
|---|---|---|---|
| Accuracy | .696 | .669 | .650 |
| Log Loss | .592 | .613 | .631 |

### Results by type of fight:
- Both fighters have fought in the UFC before: .671 accuracy
- At least one fighter is making their debut: .631 accuracy

### Results by confidence:

| Model gave its pick | Pick actually won | Fights |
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
- I designed the inputs after the test fights had already happened. Because of this the first real test will be the card on January 16, 2027
- When the model and the betting odds are 15 points or more apart, the odds have been more accurate
- The model does not use the type of fighter as an input. I tested fighter archetypes and neural networks, and neither improved the predictions
- ESPN is missing records for some older fighters, so their record before the UFC is left blank
