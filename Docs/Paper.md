# Predicting UFC fights with opponent-adjusted ratings

Noah · Dec 26, 2026

## Abstract

We forecast the winner of Ultimate Fighting Championship (UFC) bouts using information available before the fight. The model is a regularised logistic regression. Its inputs adjust each fighter’s record for the quality of the opponents faced, both inside the UFC and across other promotions.

Design choices were made on 2,868 fights from 2017 to 2022 and evaluated on 2,069 fights from 2023 to 2026. On the later fights, log loss fell from 0.6339 for our previous model to 0.6177, a gain of 0.0162 (95% interval 0.0078 to 0.0245). Accuracy rose from 64.7% to 66.3%, but the interval for that change includes zero.

The largest single improvement came from a rating fitted to results from all promotions. A Markov chain simulator, tuned gradient boosting, style-matchup terms and situational variables added little or nothing. Bookmaker odds remained better than the model: 0.5917 against 0.6132 on the 1,788 fights with prices. We find no reliable evidence of a profitable betting rule.

## 1 Introduction

UFC fights are hard to forecast because fighters compete rarely, and the promotion tends to match fighters of similar standing. Many have only a handful of UFC bouts when a prediction is needed. In our held-out sample, 406 of 2,069 fights include at least one UFC debutant.

Raw career averages are also misleading. Landing five strikes a minute against weak defenders is not the same as doing so against elite ones. A model that sees only the average cannot tell the two apart.

We ask three questions:

1. Does adjusting performance for opponent strength improve pre-fight forecasts?
2. Do results from outside the UFC help, given how short UFC records are?
3. Do more complex models, such as a fight simulator or boosted trees, beat a linear model given the same information?

The answers are yes, yes and no. We report the failed experiments beside the successful ones, because the final model was picked from several hundred candidate configurations and its results should be read with that in mind.

## 2 Related work

**Paired comparison.** The [Bradley-Terry model](https://doi.org/10.2307/2334029) (1952) gives each competitor a latent strength and models the win probability as a function of the difference. [Király and Qian](https://arxiv.org/abs/1701.08055) (2017) connect it to Elo ratings and to logistic regression with covariates. Our model belongs to this family.

**Fight simulation.** [Holmes, McHale and Żychaluk](https://doi.org/10.1016/j.ijforecast.2022.01.007) (2023) estimate attacking and defending skills, then simulate the bout as a Markov chain. They report 61.77% accuracy on 327 fights, against 61.16% for bookmakers. Their logistic benchmark reached 47.71%, which they attribute to its lack of opponent adjustment. Our results are consistent with that explanation: a linear model given adjusted inputs was as good as our simulator. [Halverson et al.](https://arxiv.org/abs/2610.31787) (2026) fit hierarchical absorbing Markov chains to no-gi jiu-jitsu sequences.

**Machine learning.** Yin (2024) compares five classifiers on UFC data. Logistic regression was the best single model at 63.99%, XGBoost reached 60.64%, and a majority vote reached 65.52%. [Lam](https://biblos.hec.ca/biblio/memoires/lam_cedric_m2025.pdf) (2025) reports 69.26% with XGBoost, but uses betting odds as an input. [Berthet](https://arxiv.org/abs/2312.11067) (2023) reports 80% using statistics from the fight in progress, which is a different problem.

Accuracies from different papers cannot be ranked against each other. The fights, years and permitted inputs all differ.

## 3 Data

The data combine UFC bout statistics, results from other promotions, and betting prices.

| Source | Contents | Size | Use |
| --- | --- | --- | --- |
| UFC Stats (public mirror) | Results, round statistics, scorecards, November 1993 to December 12, 2026 | 9,048 fights, 801 events, 4,638 fighters | Training, evaluation, ratings |
| ESPN | Bouts outside regular UFC cards | 57,262 bouts | Pre-UFC records, all-promotion rating |
| ESPN odds, with gaps filled from a public dataset | Win prices from 2020 | 1,788 of the 2,069 held-out fights | Benchmark only |

Of the UFC fights, 8,890 have a winner. The win model trains on those from 2005 onwards, of which there are 8,452. Draws and no contests are excluded as targets.

**Timing.** Every feature is computed from fights that took place before the one being predicted. ESPN’s displayed win-loss records reflect the present day, so we rebuilt each record from dated bouts instead.

**Selection bias.** A fighter’s early opponents enter the data largely because someone in the network later reached the UFC. We therefore hide an outside card until the first person on it has reached the UFC or an affiliated competition.

**Odds.** Prices are converted to probabilities and rescaled to sum to one, which removes the bookmaker’s margin. They are never a model input. No prices were available for April to August 2026.

## 4 Methods

### 4.1 Win model

Let x(a) and x(b) be the pre-fight features of fighters a and b, and let c hold three corner terms signed towards a. The model is

```math
P(a \text{ beats } b) = \sigma\!\left( \beta^{\top}\left(x_a - x_b\right) + \gamma^{\top} c \right), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}
```

There is no intercept, so swapping the fighters turns p into exactly 1 − p. Coefficients minimise L2-penalised log loss (C = 0.01) on standardised inputs. A fight t years old has weight 0.5^(t/8). A feature missing for either fighter contributes zero.

The previous model, V.2, has the same form, with C = 0.005 and 29 features covering record, Elo-style ratings, striking, grappling, age, size and layoffs. The new model, V.3, adds 34 features for a total of 63. They fall into the five groups below.

### 4.2 Opponent-adjusted statistics

For each of six per-fight rates y, such as significant strikes per minute or control share, we fit an attacking effect o and a defending effect d by ridge regression:

```math
\min_{o,\,d} \sum_{k} w_k \left( y_k - \bar{y} - o_{i(k)} + d_{j(k)} \right)^2 + 1.5 \left( \lVert o \rVert^2 + \lVert d \rVert^2 \right)
```

Here fighter i faced opponent j in observation k. Weights rise with bout length and halve every four years. We add two Bradley-Terry ratings, with half-lives of five and two years, whose targets reflect how decisive the win was.

### 4.3 Skill gaps

Following Holmes et al., we model eight event types as multiplicative rates: standing strikes, ground strikes, knockdowns, knockouts, takedowns, control, submission attempts and submissions.

```math
\mathbb{E}[N_{ij}] = T_{ij}\, \mu_{c}\, A_i\, D_j
```

T is the time in which the event could occur, μ is the weight-class mean, A is the attacker’s multiplier and D is the opponent’s rate of conceding. A and D are shrunk towards 1 with gamma priors. Prior strengths and half-lives were chosen by one-step-ahead likelihood on 2008 to 2016. Each feature is the difference between fighters in log A − log D.

### 4.4 All-promotion rating and pre-UFC record

A Bradley-Terry model over all recorded promotions gives each fighter a career rating, with a six-year half-life and a separate offset for UFC fighters. A second feature averages the strength of the fighter’s non-UFC opponents. Seven further features summarise the record brought into the UFC, and four of them fade as 1/(1 + n/3) after n UFC fights.

### 4.5 Corner

The red corner usually goes to the higher-ranked fighter, so it carries some of the matchmaker’s judgement. We include the corner and its interactions with debuts and with the top two bouts on a card. Before March 21, 2010 the source lists winners first, so the corner is set to zero for those fights.

### 4.6 Alternatives tested

- **Markov chain.** Fighters move between standing, control by a and control by b, with knockout and submission as absorbing states. Steps last ten seconds, and judges’ scoring weights are fitted to earlier years.
- **XGBoost.** Trees are trained on the same inputs as V.3, and predictions are averaged over both fighter orderings.
- **Others.** We tested Bayesian skill models, style-matchup interactions, and situational variables such as short notice, altitude, travel and layoffs.

### 4.7 Evaluation

For each test year, the model is refitted on fights before January 1 of that year. Features continue to update through the year. Choices between models used 2017 to 2022 only, and results for 2023 to 2026 are reported separately.

The primary measure is log loss, which rewards accurate probabilities and not only correct picks:

```math
L = -\frac{1}{n} \sum_{m=1}^{n} \left[ y_m \log p_m + (1 - y_m) \log (1 - p_m) \right]
```

A coin-flip forecast scores 0.6931. We also report accuracy and the Brier score. Intervals are 95% percentile bootstraps over 10,000 draws that resample whole event dates.

## 5 Results

### 5.1 Forecast quality

V.3 had the lowest log loss in both periods.

| Model | 2017–22 log loss | 2017–22 accuracy | 2023–26 log loss | 2023–26 accuracy | 2023–26 Brier |
| --- | --- | --- | --- | --- | --- |
| V.2 | 0.6532 | 61.5% | 0.6339 | 64.7% | 0.2216 |
| V.2 + corner | 0.6447 | 61.5% | 0.6310 | 65.4% | 0.2204 |
| V.2 + corner + pre-UFC record | 0.6413 | 62.6% | 0.6284 | 65.6% | 0.2193 |
| V.2 + corner + adjusted statistics | 0.6405 | 62.7% | 0.6256 | 66.0% | 0.2179 |
| V.2 + corner + skill gaps | 0.6400 | 63.0% | 0.6263 | 65.3% | 0.2183 |
| V.2 + corner + all-promotion rating | 0.6359 | 62.6% | 0.6224 | 66.2% | 0.2166 |
| XGBoost on V.3 inputs | 0.6391 | 63.0% | 0.6255 | 64.7% | 0.2179 |
| V.3 without corner | 0.6360 | 62.9% | 0.6193 | 66.9% | 0.2151 |
| **V.3** | **0.6306** | **63.5%** | **0.6177** | **66.3%** | **0.2145** |

![Every addition gained less on held-out fights than on selection fights](figures/paper_gain.png)

*Figure 1. Gain over V.2 by model. 2,069 held-out fights and 2,868 selection fights.*

Reduction in log loss relative to V.2. Right is better.\
2023 to 2026, with 95% interval · 2017 to 2022, used for selection

The held-out gain is about 70% of the gain in the selection period, which is the shrinkage one expects after choosing among many candidates. It was positive in each of the four held-out years, between 0.010 and 0.022.

Accuracy improved by 1.6 percentage points, with an interval of −0.1 to 3.4. The evidence for better probabilities is therefore stronger than the evidence for more correct picks.

The corner’s contribution is uncertain. Removing it from V.3 cost 0.0017 on held-out fights, with an interval of −0.0025 to 0.0059, and accuracy was slightly higher without it.

### 5.2 Linear model against boosted trees

Given identical inputs, V.3 beat XGBoost by 0.0078 on held-out fights (interval 0.0018 to 0.0139). With 6,400 to 7,900 noisy training fights and inputs already expressed as strength differences, the trees found no extra structure that carried forward.

### 5.3 Experiments that did not help

These trials were scored on 2017 to 2022 against an intermediate model with a log loss of 0.6368. They used an earlier, less complete copy of the ESPN data, so they are not directly comparable with the table above.

| Experiment | Configurations | Result |
| --- | --- | --- |
| Markov chain alone | About 23 | Log loss 0.6605, accuracy 59.3% |
| Markov chain skill ratings, no simulation | Same set | Log loss 0.6346 |
| Skill ratings plus simulation | Same set | Log loss 0.6339 |
| Bayesian skill model | About 55 | Gain 0.0025 ± 0.0017 |
| Tuned XGBoost | 72 | Log loss 0.6388, worse than the linear model |
| Style-matchup terms | About 80 | Gain 0.0007 ± 0.0008 |
| Situational variables | About 95 feature sets | No reliable gain |

Values after ± are standard errors. The Markov chain’s value lay in its skill estimates: adding the simulation changed log loss by only 0.0007. We kept the ratings as features and dropped the simulator. The style-matchup result is not simply a lack of power for large effects, because strong effects planted in the data were detected.

### 5.4 Calibration

![Stated win probabilities track how often the favourite won](figures/paper_calibration.png)

*Figure 2. Calibration of V.3 on 2,069 held-out fights, in six groups by predicted probability.*

Fights won by the model favourite (%), 2023 to 2026. Bars show 95% ranges.\
Mean predicted probability (%)\
Perfect calibration

Predicted and observed rates agree within sampling error in all six groups. The calibration slope is 1.06, where 1 is ideal, so the forecasts are if anything slightly cautious.

### 5.5 Comparison with bookmaker odds

Odds were the better forecast on the 1,788 held-out fights with prices.

| Forecast | Log loss | Accuracy | Brier |
| --- | --- | --- | --- |
| V.2 | 0.6313 | 65.0% | 0.2204 |
| V.3 | 0.6132 | 66.9% | 0.2126 |
| Bookmaker odds | 0.5917 | 69.6% | 0.2029 |

V.3 closes 46% of the log-loss gap between V.2 and the odds. The remaining gap is 0.0214 (interval 0.0112 to 0.0316).

The model was least reliable where it disagreed most with the market. When the two differed by at least 15 points (365 fights), V.3 had a log loss of 0.682 and the odds 0.616.

We then asked whether V.3 adds anything to the odds. In a pooled logistic regression on both log-odds, V.3 has a coefficient of 0.33 (interval 0.15 to 0.52). That suggests some independent information. Used as a forecast, with weights refitted each year on earlier fights, the combination improved on raw odds by 0.0039 (interval −0.0001 to 0.0079). Against recalibrated odds the gain was 0.0025 (interval −0.0008 to 0.0057). Neither result is conclusive.

Flat $10 paper bets on the side V.3 rated above the market lost 7.4% when placed on all 1,788 fights. Requiring a gap of 3 points returned −4.6% on 1,406 bets, and 5 points returned −0.5% on 1,160. Thresholds of 10 and 15 points returned +3.3% and +5.0% on 666 and 365 bets. Only the loss on all fights is distinguishable from chance.

## 6 Robustness

We looked for ways the gain could be an artefact of leakage, chance or an unrepresentative period.

| Check | Result |
| --- | --- |
| Shuffle the 34 new features within each year, five runs | Log loss 0.6547 to 0.6566, no better than V.2 (0.6532) |
| Replace outcomes with random labels, five runs | Log loss 0.6956 to 0.6988, no better than a coin flip (0.6931) |
| Rebuild features from data cut off at each prediction date | Rebuilt values matched the stored ones |
| Compare recorded corners with ufc.com | 474 of 474 fights agreed |
| Check corners in title fights for dependence on the result | The champion was listed first in 180 of 180, including 51 the champion lost |
| Score 2012 to 2016, outside both main periods | V.2 0.6572, V.3 0.6342 on 2,150 fights |

The 2012 to 2016 result is supporting evidence only, because skill-rating settings were tuned on data that overlap those years.

The gain also holds for inexperienced fighters. In held-out fights with a UFC debutant, accuracy rose from 60.1% to 63.1% (406 fights). In the rest it rose from 65.8% to 67.1% (1,663 fights).

## 7 Discussion and limitations

Better inputs mattered more than a more flexible model. Every feature set that accounted for opponent quality helped, while changing the model class did not. The all-promotion rating helped most, plausibly because UFC records alone are short and outside results fill the gap.

The odds remain ahead. They can reflect injuries, training-camp news, weigh-ins and other bettors’ judgement, none of which our data contain. We did not test which of these explains the gap.

Several limits apply:

- **The held-out period is not pristine.** Earlier versions of the model had been scored on 2023 to 2026. The final specification was frozen before its own held-out evaluation, which gave a log loss of 0.6187. We then completed the ESPN data, and the score became 0.6177. That correction was made after seeing the first result.
- **Many configurations were tried.** Selection-period gains are inflated by that search. The held-out gains are the fairer estimate.
- **Intervals are partial.** They reflect sampling of event dates, not uncertainty from model selection or data errors.
- **Records are incomplete.** Rebuilt pre-UFC records matched the reference record exactly for 81% of fighters.
- **The betting test is simplified.** It uses one price per fight and ignores stake limits and price movement. Fights without prices are excluded.
- **Finish methods are not evaluated.** The software also predicts knockout, submission or decision, but this paper makes no claim about those forecasts.

A prospective test avoids the first two problems. Predictions for upcoming fights are now logged before each event, beginning with the card on January 16, 2027.

## 8 Conclusion

Adjusting for opponent strength and including results from outside the UFC improved pre-fight probabilities on 2,069 later fights. A linear model was enough to use that information, and neither boosted trees nor a fight simulator improved on it. Bookmaker odds are still more accurate, and the evidence that the model adds to them is suggestive but not conclusive. The logged predictions will show whether the gain survives on fights that had not happened when the model was fixed.

## Reproducibility

Code, tests, the ESPN extracts and the prediction log are in the [modeling\_ufc\_fights repository](https://github.com/noahruiz416/modeling_ufc_fights/tree/claude/ufc-model-redux), on the branch `claude/ufc-model-redux`. The repository reproduces V.2, V.3 and the comparisons in section 5.1. The exploratory trials in section 5.3 and the checks in section 6 were run in a separate workspace and are not included.

The experiments were run and this paper was drafted with Claude, an AI system.

## References

1. Berthet, V. (2023). [FightTracker: Real-time predictive analytics for Mixed Martial Arts bouts](https://arxiv.org/abs/2312.11067). arXiv:2312.11067.
2. Bradley, R. A. and Terry, M. E. (1952). [Rank analysis of incomplete block designs: I. The method of paired comparisons](https://doi.org/10.2307/2334029). *Biometrika*, 39(3/4), 324–345.
3. Halverson, B., Heiner, M., Lamas, L. and Fellingham, G. (2026). [Hierarchical absorbing Markov chain models for pooling sparse combat sequence data](https://arxiv.org/abs/2610.31787). arXiv:2610.31787.
4. Holmes, B., McHale, I. G. and Żychaluk, K. (2023). [A Markov chain model for forecasting results of mixed martial arts contests](https://doi.org/10.1016/j.ijforecast.2022.01.007). *International Journal of Forecasting*, 39(2), 623–640.
5. Király, F. J. and Qian, Z. (2017). [Modelling competitive sports: Bradley-Terry-Élő models for supervised and on-line learning of paired competition outcomes](https://arxiv.org/abs/1701.08055). arXiv:1701.08055.
6. Lam, C. (2025). [Data drift analysis in mixed martial arts outcome prediction](https://biblos.hec.ca/biblio/memoires/lam_cedric_m2025.pdf). Master’s thesis, HEC Montréal.
7. Yin, J. (2024). Data-driven MMA outcome prediction enhanced by fighter styles: A machine learning approach. *2024 4th International Conference on Machine Learning and Intelligent Systems Engineering (MLISE)*.
