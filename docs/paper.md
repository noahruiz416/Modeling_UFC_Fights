# Predicting UFC fights with opponent-adjusted ratings

Noah · Dec 26, 2026

## Abstract

We forecast the winner of Ultimate Fighting Championship (UFC) bouts using information available before the fight. The model is an L2-regularized logistic regression. Its features adjust each fighter’s record for the quality of the opponents faced, both inside the UFC and across other promotions.

Design choices were made on 2,868 fights from 2017 to 2022 and evaluated on 2,069 fights from 2023 to 2026. On the later fights, log loss fell from 0.6339 for our previous model to 0.6177, a gain of 0.0162 (95% interval 0.0078 to 0.0245). Accuracy rose from 64.7% to 66.3%, but the interval for that change includes zero.

The largest single improvement came from a rating fitted to results from all promotions. A Markov chain simulator, tuned gradient boosting, style-matchup terms and situational variables added little or nothing. Bookmaker odds remained better than the model: 0.5917 against 0.6132 on the 1,788 fights with prices. We find no reliable evidence of a profitable betting rule. Because the model is additive, each forecast splits exactly into feature contributions. Age, striking and the all-promotion record contribute the most.

## 1 Introduction

UFC fights are hard to forecast because fighters compete rarely, and the promotion tends to match fighters of similar standing. Many have only a handful of UFC bouts when a prediction is needed. In our held-out sample, 406 of 2,069 fights include at least one UFC debutant.

Raw career averages can also mislead. A fighter who lands five strikes a minute against weak defenders and one who does so against elite defenders have the same average, and a model that uses only the average treats them as equal.

We ask three questions:

1. Does adjusting performance for opponent strength improve pre-fight forecasts?
2. Do results from outside the UFC help, given how short UFC records are?
3. Do more complex models, such as a fight simulator or boosted trees, beat a linear model given the same information?

The results support the first two and not the third. Unsuccessful experiments are reported alongside the successful ones, because the final model was selected from several hundred candidate configurations and its results should be read with that in mind.

### 1.1 The three model versions

This project has produced three models. Each one is named by its version number throughout the paper.

| Version | What it is | What makes it different |
| --- | --- | --- |
| Version 1 (V.1) | The original project’s model, a gradient-boosted decision tree ensemble trained with CatBoost. | Eight features, including the fighters’ names. It was evaluated on a random split, so training and test fights came from the same period. This is temporal leakage. |
| Version 2 (V.2) | An L2-regularized logistic regression on feature differences, without an intercept. | Fighter names are removed. It uses 29 features built only from earlier UFC fights: record, striking, grappling, age, size and time off. It is evaluated only on later fights. |
| Version 3 (V.3) | The same kind of logistic regression as Version 2. | It adds 34 features, for 63 in total. The new ones adjust for opponent strength, include fights outside the UFC, and encode which fighter has the red corner. |

This paper compares Version 3 with Version 2. Version 1 is described for context only.

### 1.2 Terms used throughout

- Log loss is the mean negative log-likelihood of the outcomes under the forecast. It is a proper scoring rule, and lower is better. It heavily penalizes a high probability on the wrong fighter. A constant 50% forecast scores 0.693.
- Selection fights are the 2017 to 2022 fights, which were used to choose between models.
- Held-out fights are the 2023 to 2026 fights, which were not used for that choice. Section 8 describes how they had been used before.
- Elo-style rating is a single strength number that rises after a win and falls after a loss, by more when the result is a surprise.
- Bradley-Terry rating is similar, but all fighters’ strengths are estimated together from everyone’s results.
- XGBoost is an implementation of gradient-boosted decision trees, where each tree is fitted to the gradient of the loss of the ones before it.
- Markov chain here means a discrete-time simulator that moves a fight between positions, such as standing or being controlled, with probabilities that depend only on the current position and the two fighters.
- Standard error (SE) is the estimated standard deviation of a result over repeated samples. A gain smaller than about two standard errors is not statistically significant at the 5% level.

## 2 Related work

**Paired comparison.** The [Bradley-Terry model](https://doi.org/10.2307/2334029) (1952) gives each competitor a latent strength and models the win probability as a function of the difference. [Király and Qian](https://arxiv.org/abs/1701.08055) (2017) connect it to Elo ratings and to logistic regression with covariates. Our model belongs to this family.

**Fight simulation.** [Holmes, McHale and Żychaluk](https://doi.org/10.1016/j.ijforecast.2022.01.007) (2023) estimate attacking and defending skills, then simulate the bout as a Markov chain. They report 61.77% accuracy on 327 fights, against 61.16% for bookmakers. Their logistic benchmark reached 47.71%, which they attribute to its lack of opponent adjustment. Our results are consistent with that explanation: a linear model given adjusted features was as good as our simulator. [Halverson et al.](https://arxiv.org/abs/2610.31787) (2026) fit hierarchical absorbing Markov chains to no-gi jiu-jitsu sequences.

**Machine learning.** Yin (2024) compares five classifiers on UFC data. Logistic regression was the best single model at 63.99%, XGBoost reached 60.64%, and a majority vote reached 65.52%. [Lam](https://biblos.hec.ca/biblio/memoires/lam_cedric_m2025.pdf) (2025) reports 69.26% with XGBoost, but uses betting odds as an feature. [Berthet](https://arxiv.org/abs/2312.11067) (2023) reports 80% using statistics from the fight in progress, which is a different problem.

Accuracies from different papers cannot be ranked against each other. The fights, years and permitted features all differ.

## 3 Data

The data combine UFC bout statistics, results from other promotions, and betting prices.

| Source | Contents | Size | Use |
| --- | --- | --- | --- |
| UFC Stats (public mirror) | Results, round statistics, scorecards, November 1993 to December 12, 2026 | 9,048 fights, 801 events, 4,638 fighters | Training, evaluation, ratings |
| ESPN | Bouts outside regular UFC cards | 57,262 bouts | Pre-UFC records, all-promotion rating |
| ESPN odds, with gaps filled from a public dataset | Win prices from 2020 | 1,788 of the 2,069 held-out fights | Benchmark only |

Of the UFC fights, 8,890 have a winner. The win model trains on those from 2005 onward, of which there are 8,452. Draws and no contests are excluded as targets.

**Timing.** Every feature is computed from fights that took place before the one being predicted. ESPN’s displayed win-loss records reflect the present day, so we rebuilt each record from dated bouts instead.

**Selection bias.** A fighter’s early opponents enter the data largely because someone in the network later reached the UFC. We therefore hide an outside card until the first person on it has reached the UFC or an affiliated competition.

**Odds.** Prices are converted to probabilities and rescaled to sum to one, which removes the bookmaker’s margin. They are never a feature. No prices were available for April to August 2026.

## 4 Methods

### 4.1 Win model

Let x(a) and x(b) be the pre-fight features of fighters a and b, and let c hold three corner terms signed toward a. The model is

```math
P(a \text{ beats } b) = \sigma\!\left( \beta^{\top}\left(x_a - x_b\right) + \gamma^{\top} c \right), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}
```

There is no intercept, so swapping the fighters turns p into exactly 1 − p. Coefficients minimize L2-penalized log loss (C = 0.01) on features scaled to unit variance. A fight t years old has weight 0.5^(t/8). A feature missing for either fighter contributes zero.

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

T is the time in which the event could occur, μ is the weight-class mean, A is the attacker’s multiplier and D is the opponent’s rate of conceding. A and D are shrunk toward 1 with gamma priors. Prior strengths and half-lives were chosen by one-step-ahead likelihood on 2008 to 2016. Each feature is the difference between fighters in log A − log D.

### 4.4 All-promotion rating and pre-UFC record

A Bradley-Terry model over all recorded promotions gives each fighter a career rating, with a six-year half-life and a separate offset for UFC fighters. A second feature averages the strength of the fighter’s non-UFC opponents. Seven further features summarize the record brought into the UFC, and four of them fade as 1/(1 + n/3) after n UFC fights.

### 4.5 Corner

The red corner usually goes to the higher-ranked fighter, so it carries some of the matchmaker’s judgment. We include the corner and its interactions with debuts and with the top two bouts on a card. Before March 21, 2010 the source lists winners first, so the corner is set to zero for those fights.

### 4.6 The feature vector

Each fighter is described by 60 numbers known before the fight. The feature vector for a fight is the 60 differences plus the three corner terms:

```math
z = \left( x_{a,1} - x_{b,1},\; \ldots,\; x_{a,60} - x_{b,60},\; c_1,\; c_2,\; c_3 \right) \in \mathbb{R}^{63}
```

The 63 entries fall into eight groups. Appendix A defines every entry and gives its fitted coefficient.

| Group | Entries | From V.2 | New in V.3 |
| --- | --- | --- | --- |
| Record and rating | 10 | 8: Elo-style rating, opponents’ rating, form, win rate, experience, streak, losses, title fights | 2 Bradley-Terry ratings |
| Striking | 17 | 7: strike margin, volume, accuracy, defense, knockdowns | 6 opponent-adjusted rates, 4 skill gaps |
| Grappling | 15 | 5: control margin, takedowns, takedown defense, submission attempts | 6 opponent-adjusted rates, 4 skill gaps |
| Age | 2 | 2: age, years past 33 | None |
| Size and stance | 3 | 3: reach, height, southpaw | None |
| Chin and layoff | 4 | 4: knockdowns taken, knockout losses, recent knockout loss, long layoff | None |
| All-promotion record | 9 | None | 2 career ratings, 7 pre-UFC record terms |
| Red corner | 3 | None | Corner, corner in debuts, corner in top two bouts |

Three transformations are applied before differencing. Rates are shrunk toward the league average, so that one good debut is not treated as an elite career. Counts enter as log(1 + n) where returns diminish. A value unknown for one fighter is blanked for both, because profiles are completed more often for fighters who go on to win.

As an example, these are six of the 63 entries for Ilia Topuria against Charles Oliveira on June 28, 2025:

| Entry | Topuria | Oliveira | Difference |
| --- | --- | --- | --- |
| Age, years | 28.4 | 35.7 | −7.3 |
| All-promotion rating | 4.63 | 3.69 | 0.94 |
| Bradley-Terry rating, five-year half-life | 1.49 | 1.07 | 0.42 |
| Significant strike defense, shrunk | 0.639 | 0.495 | 0.144 |
| Submission-attempt skill gap | 0.70 | 1.37 | −0.67 |
| Win streak | 8 | 1 | 7 |

### 4.7 Alternatives tested

- **Markov chain.** Fighters move between standing, control by a and control by b, with knockout and submission as absorbing states. Steps last ten seconds, and judges’ scoring weights are fitted to earlier years.
- **XGBoost.** Trees are trained on the same features as V.3, and predictions are averaged over both fighter orderings.
- **Others.** We tested Bayesian skill models, style-matchup interactions, and situational variables such as short notice, altitude, travel and layoffs.

### 4.8 Evaluation

Models are evaluated by walk-forward validation with an expanding window. For each test year, the model is refitted on fights before January 1 of that year. Features continue to update through the year. Choices between models used 2017 to 2022 only, and results for 2023 to 2026 are reported separately.

The primary measure is log loss, which evaluates the estimated probabilities and not only the picks:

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
| XGBoost on V.3 features | 0.6391 | 63.0% | 0.6255 | 64.7% | 0.2179 |
| V.3 without corner | 0.6360 | 62.9% | 0.6193 | 66.9% | 0.2151 |
| **V.3** | **0.6306** | **63.5%** | **0.6177** | **66.3%** | **0.2145** |

![Every addition gained less on held-out fights than on selection fights](figures/paper_gain.png)

*Figure 1. Gain over V.2 by model. 2,069 held-out fights and 2,868 selection fights.*

The held-out gain is about 70% of the gain in the selection period, which is the shrinkage one expects from selection bias after choosing among many candidates. It was positive in each of the four held-out years, between 0.010 and 0.022.

Accuracy improved by 1.6 percentage points, with an interval of −0.1 to 3.4. The evidence for better probabilities is therefore stronger than the evidence for more correct picks.

The corner’s contribution is uncertain. Removing it from V.3 cost 0.0017 on held-out fights, with an interval of −0.0025 to 0.0059, and accuracy was slightly higher without it.

### 5.2 Linear model against boosted trees

Given identical features, V.3 beat XGBoost by 0.0078 on held-out fights (interval 0.0018 to 0.0139). With 6,400 to 7,900 noisy training fights and features already expressed as strength differences, the trees found no extra structure that carried forward.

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

Values after ± are standard errors. The Markov chain’s value lay in its skill estimates: adding the simulation changed log loss by only 0.0007. We kept the ratings as features and dropped the simulator. The style-matchup result is not simply a lack of power for large effects, because strong synthetic effects injected into the data were detected.

### 5.4 Calibration

![Stated win probabilities track how often the favorite won](figures/paper_calibration.png)

*Figure 2. Calibration of V.3 on 2,069 held-out fights, in six groups by predicted probability.*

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

We then asked whether V.3 adds anything to the odds. In a pooled logistic regression on both log-odds, V.3 has a coefficient of 0.33 (interval 0.15 to 0.52), which suggests that it holds some independent information. Used as a forecast, with weights refitted each year on earlier fights, the combination improved on raw odds by 0.0039 (interval −0.0001 to 0.0079). Against recalibrated odds the gain was 0.0025 (interval −0.0008 to 0.0057). Neither result is conclusive.

Flat $10 paper bets on the side V.3 rated above the market lost 7.4% when placed on all 1,788 fights. Requiring a gap of 3 points returned −4.6% on 1,406 bets, and 5 points returned −0.5% on 1,160. Thresholds of 10 and 15 points returned +3.3% and +5.0% on 666 and 365 bets. Only the loss on all fights is distinguishable from sampling error.

## 6 Interpreting the model

### 6.1 Every forecast is a sum

The log-odds are linear in the features, so a forecast splits exactly into one term per feature:

```math
\log \frac{p}{1-p} = \sum_{j=1}^{63} \phi_j, \qquad \phi_j = \beta_j z_j
```

Because there is no intercept, the reference point is an even fight. A term is positive when it favors fighter a and negative when it favors b. No approximation or background sample is needed, unlike explanation methods applied to boosted trees or neural networks.

### 6.2 Coefficients

Coefficients are reported per standard deviation of the difference, which makes them comparable across units.

![Career rating, age and striking skill carry the largest coefficients](figures/paper_coefficients.png)

*Figure 3. The 15 largest coefficients in V.3, fitted on 8,452 fights through December 12, 2026. Intervals from 300 event-date bootstrap refits.*

Some are easier to read in natural units, holding everything else equal:

- **Age.** Each extra year costs 0.048 in log-odds, and 0.088 after age 33. In an otherwise even fight, being five years older lowers the win probability from 50% to 44% when both fighters are under 33.
- **Corner.** The red corner is worth 0.187, or a 54.6% chance in an otherwise even fight. This reflects who is assigned the corner, not an effect of the corner itself.
- **All-promotion rating.** One full point adds 0.36, or a 58.9% chance in an otherwise even fight.

### 6.3 Which groups matter

Single coefficients can mislead when features are correlated, so we also measure whole groups on held-out fights. The first measure is the mean absolute contribution of a group, in log-odds. The second is permutation importance, the rise in log loss when its contributions are shuffled between fights. The third is an ablation, the rise when the model is refitted without the group.

| Group | Mean absolute contribution | Rise in log loss when permuted | Rise in log loss when ablated (SE) |
| --- | --- | --- | --- |
| Age | 0.253 | 0.0323 | 0.0114 (0.0026) |
| Striking | 0.262 | 0.0266 | 0.0091 (0.0026) |
| All-promotion record | 0.216 | 0.0181 | 0.0063 (0.0023) |
| Grappling | 0.209 | 0.0146 | 0.0026 (0.0018) |
| Red corner | 0.216 | 0.0063 | 0.0017 (0.0020) |
| Record and rating | 0.092 | 0.0031 | 0.0013 (0.0010) |
| Chin and layoff | 0.069 | 0.0013 | 0.0005 (0.0009) |
| Size and stance | 0.070 | 0.0023 | 0.0004 (0.0009) |

Age, striking and the all-promotion record are the groups the model cannot replace. Grappling moves many forecasts, but much of its information is recoverable from the other groups. The last three groups could be removed with little measurable cost.

### 6.4 A worked example

V.3 gave Ilia Topuria a 77% chance against Charles Oliveira.

![Youth, striking and career record made Topuria the favorite](figures/paper_example.png)

*Figure 4. One held-out forecast split by feature group. The model was fitted on fights before 2025. Topuria won.*

The same reading applies when the model is wrong. In June 2026 it gave Topuria 85% against Justin Gaethje, mostly on age (+0.56), striking (+0.37) and grappling (+0.37), and Gaethje won.

### 6.5 Limits of this reading

- **Features are collinear.** The two Bradley-Terry ratings correlate at 0.94, and raw and adjusted takedown rates also at 0.94. The 63 features carry roughly 27 independent dimensions, measured by the entropy of their correlation spectrum.
- **Signs can flip.** UFC win rate has a coefficient of −0.13, yet used alone it is strongly positive (+0.34). The ratings already credit the wins, so the remainder plausibly corrects for records built against weaker opponents. Sixteen of the 63 coefficients differ in sign from the same feature used alone.
- **Many are uncertain.** The 95% interval excludes zero for 27 of the 63. Penalized estimates are also biased toward zero.
- **Coefficients are not causes.** They describe what predicts winning, given everything else in the vector.

## 7 Robustness

We looked for ways the gain could be an artifact of leakage, sampling error or an unrepresentative period.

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

## 8 Discussion and limitations

Improving the features had a larger effect than using a more flexible model. Every feature set that accounted for opponent quality helped, while changing the model class did not. The all-promotion rating helped most, plausibly because UFC records alone are short and outside results fill the gap.

The odds remain more accurate. They can reflect injuries, training-camp news, weigh-ins and other bettors’ judgment, none of which our data contain. We did not test which of these explains the gap.

A [second paper](paper-styles.md) tests whether fighter archetypes or neural networks can improve on Version 3, and finds that neither did.

Several limits apply:

- The held-out period had been used before, since earlier versions of the model had been scored on 2023 to 2026. The final specification was frozen before its own held-out evaluation, which gave a log loss of 0.6187. We then completed the ESPN data, and the score became 0.6177. That correction was made after seeing the first result.
- Many configurations were tried, and the selection-period gains are inflated by that search. Because of this, the held-out gains are the fairer estimate.
- The intervals are partial. They reflect sampling of event dates, not uncertainty from model selection or data errors.
- The records are incomplete. Rebuilt pre-UFC records matched the reference record exactly for 81% of fighters.
- The betting test is simplified, since it uses one price per fight and ignores stake limits and price movement. Fights without prices are excluded.
- Finish methods are not evaluated. The software also predicts knockout, submission or decision, but this paper makes no claim about those forecasts.

A prospective test avoids the first two problems. Predictions for upcoming fights are now logged before each event, beginning with the card on January 16, 2027.

## 9 Conclusion

Adjusting for opponent strength and including results from outside the UFC improved pre-fight probabilities on 2,069 later fights. A linear model was sufficient to use that information, and neither boosted trees nor a fight simulator improved on it. Bookmaker odds are still more accurate, and there is only limited evidence that the model adds to them. The logged predictions will show whether the gain survives on fights that had not happened when the model was fixed.

## Reproducibility

Code, tests, the ESPN extracts and the prediction log are in the [mma-analytics repository](https://github.com/noahruiz416/mma-analytics). The repository reproduces V.2, V.3 and the comparisons in section 5.1. The exploratory trials in section 5.3 and the checks in sections 6 and 7 were run in a separate workspace and are not included.

The experiments were run and this paper was drafted with Claude, an AI system.

## References

1. Berthet, V. (2023). [FightTracker: Real-time predictive analytics for Mixed Martial Arts bouts](https://arxiv.org/abs/2312.11067). arXiv:2312.11067.
2. Bradley, R. A. and Terry, M. E. (1952). [Rank analysis of incomplete block designs: I. The method of paired comparisons](https://doi.org/10.2307/2334029). *Biometrika*, 39(3/4), 324–345.
3. Halverson, B., Heiner, M., Lamas, L. and Fellingham, G. (2026). [Hierarchical absorbing Markov chain models for pooling sparse combat sequence data](https://arxiv.org/abs/2610.31787). arXiv:2610.31787.
4. Holmes, B., McHale, I. G. and Żychaluk, K. (2023). [A Markov chain model for forecasting results of mixed martial arts contests](https://doi.org/10.1016/j.ijforecast.2022.01.007). *International Journal of Forecasting*, 39(2), 623–640.
5. Király, F. J. and Qian, Z. (2017). [Modelling competitive sports: Bradley-Terry-Élő models for supervised and on-line learning of paired competition outcomes](https://arxiv.org/abs/1701.08055). arXiv:1701.08055.
6. Lam, C. (2025). [Data drift analysis in mixed martial arts outcome prediction](https://biblos.hec.ca/biblio/memoires/lam_cedric_m2025.pdf). Master’s thesis, HEC Montréal.
7. Yin, J. (2024). Data-driven MMA outcome prediction enhanced by fighter styles: A machine learning approach. *2024 4th International Conference on Machine Learning and Intelligent Systems Engineering (MLISE)*.

## Appendix A: Feature definitions and coefficients

All entries are a minus b except the corner terms. β is the change in log-odds per standard deviation, from the model fitted on 8,452 fights through December 12, 2026. An asterisk marks a 95% interval that excludes zero. “Shrunk” means pulled toward the league average. “Adjusted” refers to section 4.2 and “skill gap” to section 4.3.

| Name | Group | Definition | β |
| --- | --- | --- | --- |
| rating | Record and rating | Elo-style rating with larger early and finish updates | −0.049 |
| opp\_rating | Record and rating | Mean rating of past UFC opponents, shrunk | 0.082\* |
| form | Record and rating | Recent results weighted by how surprising they were | −0.045 |
| win\_pct\_s | Record and rating | UFC win rate, shrunk to 50% | −0.130\* |
| log\_fights | Record and rating | log(1 + UFC fights) | −0.013 |
| streak | Record and rating | Current streak, negative when losing | 0.033 |
| ufc\_losses | Record and rating | UFC losses | −0.012 |
| title\_fights | Record and rating | UFC title fights | −0.027 |
| pm\_bt | Record and rating | Bradley-Terry rating, five-year half-life | 0.101\* |
| pm\_bt\_fast | Record and rating | Bradley-Terry rating, two-year half-life | 0.096\* |
| adj\_strike | Striking | Recent strike margin beyond what opponents usually allow | 0.008 |
| strike\_margin | Striking | Significant strikes landed minus absorbed per minute, shrunk | −0.076\* |
| sig\_rate\_s | Striking | Significant strikes landed per minute, shrunk | −0.052\* |
| sig\_absorbed\_s | Striking | Significant strikes absorbed per minute, shrunk | 0.026 |
| sig\_acc\_s | Striking | Significant strike accuracy, shrunk | 0.070\* |
| sig\_def\_s | Striking | Significant strike defense, shrunk | 0.069\* |
| kd\_rate\_s | Striking | Knockdowns per 15 minutes, shrunk | 0.002 |
| pm\_sig\_off | Striking | Significant strikes per minute, adjusted, offense | 0.017 |
| pm\_sig\_def | Striking | Significant strikes per minute, adjusted, defense | 0.080\* |
| pm\_kd\_off | Striking | Knockdown rate, adjusted, offense | 0.010 |
| pm\_kd\_def | Striking | Knockdown rate, adjusted, defense | −0.007 |
| pm\_head\_off | Striking | Head strikes per minute, adjusted, offense | 0.079\* |
| pm\_head\_def | Striking | Head strikes per minute, adjusted, defense | 0.080\* |
| sk\_ss | Striking | Standing strikes, skill gap | 0.211\* |
| sk\_sg | Striking | Ground strikes, skill gap | 0.065\* |
| sk\_dmg | Striking | Knockdowns, skill gap | 0.000 |
| sk\_ko | Striking | Knockout wins, skill gap | 0.037 |
| adj\_grapple | Grappling | Recent control margin beyond what opponents usually allow | 0.077\* |
| ctrl\_margin | Grappling | Share of time in control minus share controlled, shrunk | −0.025 |
| td\_rate\_s | Grappling | Takedowns per 15 minutes, shrunk | 0.070\* |
| td\_def\_s | Grappling | Takedown defense, shrunk | 0.052 |
| sub\_att\_per\_15 | Grappling | Submission attempts per 15 minutes | −0.034 |
| pm\_td\_off | Grappling | Takedown rate, adjusted, offense | 0.029 |
| pm\_td\_def | Grappling | Takedown rate, adjusted, defense | −0.038 |
| pm\_ctrl\_off | Grappling | Control share, adjusted, offense | 0.001 |
| pm\_ctrl\_def | Grappling | Control share, adjusted, defense | 0.095\* |
| pm\_subs\_off | Grappling | Submission attempts, adjusted, offense | −0.004 |
| pm\_subs\_def | Grappling | Submission attempts, adjusted, defense | −0.027 |
| sk\_td | Grappling | Takedowns and reversals, skill gap | 0.028 |
| sk\_ct | Grappling | Control time, skill gap | 0.010 |
| sk\_sub | Grappling | Submission attempts, skill gap | 0.107\* |
| sk\_sw | Grappling | Submission wins, skill gap | 0.033 |
| age | Age | Age in years | −0.250\* |
| over\_33 | Age | Years past 33, zero if younger | −0.091\* |
| reach\_in | Size and stance | Reach in inches | 0.047 |
| height\_in | Size and stance | Height in inches | 0.052\* |
| southpaw | Size and stance | 1 if southpaw | 0.032 |
| kd\_against\_s | Chin and layoff | Knockdowns suffered per 15 minutes, shrunk | −0.053 |
| ko\_losses | Chin and layoff | UFC losses by knockout | 0.003 |
| recent\_ko\_loss | Chin and layoff | 1 if knocked out in the last 400 days | −0.009 |
| long\_layoff | Chin and layoff | 1 if more than 420 days since the last UFC fight | −0.072\* |
| abt | All-promotion record | Bradley-Terry rating over all promotions | 0.258\* |
| abtopp | All-promotion record | Mean strength of non-UFC opponents, shrunk | 0.095\* |
| prepct | All-promotion record | Pre-UFC win rate, shrunk | 0.063 |
| prepct\_z | All-promotion record | Same, fading with UFC experience | 0.018 |
| prew | All-promotion record | log(1 + pre-UFC wins) | −0.008 |
| prew\_z | All-promotion record | Same, fading with UFC experience | 0.088\* |
| prel\_z | All-promotion record | log(1 + pre-UFC losses), fading | −0.028 |
| major\_z | All-promotion record | log(1 + bouts in 15 larger promotions), fading | 0.063\* |
| totfights | All-promotion record | log(1 + all professional bouts found) | 0.043\* |
| red | Red corner | +1 if a has the red corner, −1 if b, 0 if unknown | 0.177\* |
| red\_debut | Red corner | red, only when either fighter is a UFC debutant | 0.029 |
| red\_main | Red corner | red, only in the top two bouts of a card | 0.000 |
