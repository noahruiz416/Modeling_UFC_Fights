# Model card for UFC Fight Prediction Model V.2

Sections and prompts from the [model cards paper](https://arxiv.org/abs/1810.03993), v2.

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
  - 2.0

- Final Model type:
  - Logistic Regression

- Information about training algorithms, parameters, fairness constraints or other applied approaches, and features:
  - The model takes in 28 features, and each one is the difference between the two fighters
  - Features cover record, quality of opponents, striking, grappling, age, reach, height, stance, knockout losses and time off
  - There is no intercept, so if you swap the two fighters the percentages swap as well
  - A second model predicts how the fight ends: knockout, submission or decision

- Paper or other resource for more information:
  - Code: [ufcdata/model.py](../ufcdata/model.py)
  - Original model card: https://github.com/noahruiz416/UFC-Fight-Prediction-Application-Model/blob/main/Docs/Model_Card.md

- Where to send questions or comments about the model:
  - https://github.com/noahruiz416/Modeling_UFC_Fights/issues

## Intended use

### Primary intended uses
- Allow fight fans to predict UFC fights, ideally for fighters that have at least 3 fights in the UFC
- Aid in the understanding of the features that lead to a fighter winning

### Primary intended users
- UFC Fight Fans

### Out-of-scope use cases
- Using the model to make bets on fights. The model has not been compared to betting odds
- Predicting fights between fighters who have never fought in the UFC

## Factors

### Relevant factors
- The final model was trained on 8,452 fights, from January 2005 to December 12, 2026
- Recent fights count more. The weight of a fight is cut in half every 8 years
- Records and ratings use a fighters full UFC history, including fights before 2005

## Metrics
- Accuracy
- Log Loss

### Model performance measures
- V.1 used F1 score as the main metric. For V.2 I chose log loss, since the goal is to predict probabilities and log loss penalizes a model for being confident and wrong
- In addition accuracy is reported since it is easy to understand

### Approaches to uncertainty and variability
- To test the model, each year was predicted by a model that was only trained on earlier years
- The features and settings were picked based on 2019 to 2022, so the results below are from 2023 and on

## Training Data

### Datasets
- https://github.com/Greco1899/scrape_ufc_stats

### Preprocessing
- Before March 21, 2010 the source always lists the winner first, so the order of the fighters is randomized
- If one fighter is missing their age, height or reach, it is removed for both fighters. Otherwise the missing value itself predicts who loses
- Draws and no contests are not used to train the model
- Every feature only uses fights from before the date of the fight, which prevents target leakage

## Quantitative analyses

### Unitary results:
- Results on 2,069 fights from 2023 to 2026:
  - Accuracy: .647
  - Log Loss: .634

### Results by type of fight:
- Both fighters have fought in the UFC before: .658 accuracy
- At least one fighter is making their debut: .601 accuracy

### Results by confidence:

| Model gave its pick | Pick actually won | Fights |
|---|---|---|
| 52% | 54% | 506 |
| 58% | 61% | 492 |
| 62% | 65% | 393 |
| 67% | 71% | 298 |
| 72% | 77% | 204 |
| 79% | 82% | 168 |

## Ethical considerations

### Data
- Upcoming cards change often, so predictions may be for fights that end up being cancelled
- In addition model drift is still an issue, so the model should be retrained after each event

### Risks and harms
- The model favors younger fighters with a longer reach, so it may underrate older fighters who continue to win

## Caveats and recommendations
- The model does not know about fights outside of the UFC, injuries, short notice changes or missed weight
- I designed the features after the test fights had already happened. Because of this the first real test will be the card on January 16, 2027
- Moving forward I recommend adding records from other promotions and comparing the model to closing betting odds
