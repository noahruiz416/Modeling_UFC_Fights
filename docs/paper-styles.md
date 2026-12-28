# Fighter archetypes, neural networks and explainable UFC forecasts

Noah · Dec 26, 2026

## Abstract

Fans commonly sort fighters into types. Khabib Nurmagomedov is described as a mauler, Francis Ngannou as a knockout artist and Charles Oliveira as a submission hunter. We examine whether career statistics support those labels, whether knowing a fighter’s type improves a forecast of who wins, and whether neural networks can find something that a simple model misses.

The statistics support these labels in part. We applied k-means clustering to the career statistics of 1,289 fighters, without giving it any names or labels, and it produced six groups that a fan would recognize: maulers, knockout artists, brawlers, submission hunters, point fighters and technical kickers. In bootstrap samples of each fighter’s own fights, Nurmagomedov is placed with the maulers every time and Ngannou with the knockout artists 87% of the time. However, the groups overlap, and many fighters fall between two of them.

Adding the labels did not improve the forecast. Our baseline is Version 3, a logistic regression with 63 features. It is linear in the log-odds, so every forecast splits exactly into feature contributions. On 2,069 fights from 2023 to 2026, adding the archetypes changed 29 of its picks, and 14 of the new picks were right. An earlier search over 172 other configurations, covering simpler style groups and neural networks, gave the same result, as none of its seven finalists beat Version 3.

The networks also behaved much like the simpler model. A linear function of the same features reproduces about 98% of the variation in the best network’s forecasts. We therefore keep Version 3, since no alternative was reliably more accurate and it is the most interpretable.

## 1 Introduction

“Styles make fights” is a common saying in combat sports. If the data can capture this effect, two fighters of equal ability should not always be evenly matched. For example, a wrestler may do well against one kind of striker and poorly against another.

Our [first paper](paper.md) built a model that rates each fighter and compares the ratings. That model has no information about what type of fighter each one is. This paper asks three questions:

1. If we add up a fighter’s statistics across their career, do they fall into a common group with other fighters, and does that group match their reputation?
2. Does knowing each fighter’s group improve the forecast of who wins?
3. Can neural networks, which can learn nonlinear effects and interactions, do better?

In summary, the groups matched reputation in most cases, but neither the groups nor the neural networks improved the forecasts.

We also consider whether a model can explain its forecasts, since a forecast without an explanation is difficult to check or correct. When two models predict equally well, we prefer the more interpretable one.

### 1.1 The three model versions

| Version | What it is | What makes it different |
| --- | --- | --- |
| Version 1 | The original project’s model, a gradient-boosted decision tree ensemble trained with CatBoost. | It has eight features, including the fighters’ names. It was evaluated on a random split, so training and test fights came from the same period. This is temporal leakage. |
| Version 2 | An L2-regularized logistic regression on feature differences, without an intercept. | Names are removed. It has 29 features built only from earlier UFC fights, and it is evaluated only on later fights. |
| Version 3 | The same kind of logistic regression as Version 2. | It adds 34 features, for 63 in total. The new ones adjust for the strength of past opponents, include fights outside the UFC, and encode who has the red corner. |

Version 3 is the baseline throughout this paper. Every alternative is described by what it adds to Version 3 or replaces in it.

### 1.2 Terms used throughout

- Archetype is one of six k-means clusters of fighters with similar career statistics. Section 3 explains how they are found.
- Resampling a fighter means taking bootstrap samples of their own fights, drawn with replacement, and assigning each sample to a cluster. A label that is stable under this does not depend on one or two fights.
- Log loss is the mean negative log-likelihood of the outcomes under the forecast, and lower is better. It heavily penalizes a high probability on the wrong fighter. A constant 50% forecast scores 0.693. Version 3 scores 0.618 on the 2023 to 2026 fights.
- Gain is the amount by which a model lowers log loss compared with Version 3. A negative gain means it did worse.
- Standard error (SE) is the estimated standard deviation of a result over repeated samples. A gain smaller than about two standard errors is not statistically significant at the 5% level.
- Neural network is a model that passes its inputs through layers of learned weights with nonlinear activations. This lets it learn nonlinear effects and interactions that a linear model cannot.
- Fighter vector is a learned embedding: a short list of numbers in which a network summarizes one fighter.
- Even fight means one Version 3 would call 50-50. We use it as a common reference when converting effects to percentage points.

## 2 How we tested

### 2.1 Data

The data are the same as in the first paper: every UFC fight since 1993, results from other promotions, and the 63 features of Version 3. Models are trained on the 8,452 fights with a winner from January 2005 to December 12, 2026. Betting odds are not used.

We add two descriptions of each fighter, both built only from fights before the one being predicted:

- **Style rates.** 22 numbers per fighter. 18 say how they fight, such as the share of strikes thrown from distance, takedown attempts per minute and time spent in control. The other four are height, reach, stance and age. Rates for fighters with few fights are shrunk toward the UFC average.
- **Fight history.** The last 12 UFC fights in order, with what happened in each and how strong the opponent was. Only the networks that read sequences use this.

### 2.2 Two stages

When many configurations are compared on the same fights, some will appear to improve by chance (the multiple comparisons problem). For this reason the testing was done in two stages.

1. **Selection, 2017 to 2022.** We scored 172 configurations on these 2,868 fights, including controls such as shuffled groups. Network hyperparameters were mostly tuned on fights before 2017.
2. **One final test, 2023 to 2026.** We fixed seven finalists, their exact settings and the decision rule in advance. We then scored them once on these 2,069 fights.

Both stages use walk-forward validation, where each year is predicted by a model trained on earlier years only. An alternative would replace Version 3 only if the confidence interval of its gain, with a Bonferroni correction for seven comparisons (99.29%), were above zero.

The later fights had already been used to compare Version 3 with Version 2. None of the seven finalists had been scored on them.

The six archetypes came afterward and are not among those 172 configurations or seven finalists. We tested them on the same two sets of fights, but by then we had seen results on both. Their scores should therefore be read as a check and do not count as an independent test.

### 2.3 What counts as an explanation

We judge the explanations of each model on two criteria:

- **Exactness.** The reasons given should add up to the forecast exactly.
- **Readability.** Each reason should be something a fan would understand, such as age or takedowns.

Every model here is also antisymmetric. Swapping the two fighters turns a 70% forecast into exactly 30%, so no forecast depends on who is listed first.

## 3 Do fighters fall into archetypes?

### 3.1 How the clusters are fitted

We take every fighter with at least five UFC fights, 1,289 in all, and add up their statistics across their career. That gives 16 numbers per fighter:

- **How they win:** the share of their fights won by knockout, by submission and by decision, and how long their fights last.
- **What they do:** knockdowns, takedowns, submission attempts, ground strikes and total strikes per minute, accuracy, time in control, and the share of strikes that go to the legs, to the body or are thrown in the clinch.
- **What is done to them:** strikes absorbed and time spent being controlled.

Each career is shrunk slightly toward the UFC average, as if the fighter had two extra average fights. Without this adjustment, a fighter with five quick wins would appear more extreme than one who won the same way over a much longer career.

K-means then clusters the fighters on the standardized rates. It places a chosen number of centers, assigns each fighter to the nearest one, moves each center to the mean of its members, and repeats until the assignments stop changing. It is unsupervised, so it is not told what the clusters should represent.

We chose the number of clusters by stability. We refitted on bootstrap samples of the fighters and compared each result with the original clusters by the adjusted Rand index. The answer changes little between four and six groups and becomes less stable at seven, so we use six.

### 3.2 The six archetypes

| Archetype | Fighters | What sets them apart | Clear examples |
| --- | --- | --- | --- |
| Mauler | 228 | 3 takedowns per 15 minutes and 37% of the fight in control | Khabib Nurmagomedov, Georges St-Pierre, Islam Makhachev |
| Knockout artist | 163 | Wins 36% of fights by knockout, and fights average under 8 minutes | Tom Aspinall, Anthony Johnson, Derrick Lewis |
| Brawler | 236 | Wins 30% by knockout at a high pace, and absorbs a lot in return | Justin Gaethje, Mark Hunt, Max Holloway |
| Submission hunter | 233 | Wins 27% by submission, and spends more time than most being controlled | Jim Miller, Paul Craig, Charles Oliveira |
| Point fighter | 179 | Throws the most, 10 strikes a minute, but finishes little | Belal Muhammad, Dominick Cruz, Sean Strickland |
| Technical kicker | 250 | Sends the most strikes to the legs and body, and goes to decisions | Leon Edwards, Joanna Jędrzejczyk, Lyoto Machida |

![Each archetype stands out on the habits its name suggests](figures/styles_profiles.png)

*Figure 1. Average profile of each archetype on 11 of the 16 numbers. 1,289 fighters with at least five UFC fights, through December 12, 2026.*

The method returns only numbers. We chose the names after examining the averages and members of each group.

Knockout artists and brawlers both win often by knockout. Knockout artists tend to end fights early at an average pace, while brawlers exchange more strikes over longer fights.

### 3.3 Do the archetypes match reputations?

We listed 41 well-known fighters with the archetype each is known for, then compared that with where the method put them. To measure the stability of each placement, we took 500 bootstrap samples of the fighter’s own fights.

| Fighter | Known as | Placed with | How often |
| --- | --- | --- | --- |
| Khabib Nurmagomedov | Mauler | Maulers | 100% |
| Islam Makhachev | Mauler | Maulers | 99% |
| Francis Ngannou | Knockout artist | Knockout artists | 87% |
| Justin Gaethje | Brawler | Brawlers | 100% |
| Charles Oliveira | Submission hunter | Submission hunters | 94% |
| Leon Edwards | Technical kicker | Technical kickers | 97% |
| Conor McGregor | Knockout artist | Brawlers | 74% |
| Alex Pereira | Knockout artist | Brawlers | 67% |
| Cain Velasquez | Mauler | Knockout artists | 88% |
| Ronda Rousey | Submission hunter | Knockout artists | 79% |
| Demian Maia | Submission hunter | Maulers | 95% |

In total, 27 of the 41 matched. That figure is likely too favorable, because we had already seen where 13 of them landed when we wrote the list. Among the other 28, 15 matched, against about 5 expected by chance.

The examples in the abstract are supported by the data. Nurmagomedov ranks above 99% of fighters for takedowns, time in control and ground strikes. Ngannou ranks above 99% for knockout wins.

Most of the mismatches have a plausible explanation. Five of the eight fighters known as knockout artists landed with the brawlers, mostly because they throw more or take longer to finish. Maia is famous for submissions, but his statistics reflect frequent takedowns and long periods of control. Velasquez combined the wrestling of a mauler with the finishing rate of a knockout artist, and the method placed him with the latter.

### 3.4 How distinct are the groups?

The groups are useful descriptions, although the boundaries between them are not sharp.

- **There are no clear gaps.** HDBSCAN, a density-based method that looks for separate dense regions, found none. The archetypes are therefore regions of one continuous distribution.
- **Many fighters sit near a border.** When fights are resampled, 39% of fighters land in their own group at least 80% of the time. For 14%, it is less than half the time. Israel Adesanya splits almost evenly between technical kicker and brawler.
- **They are partly stable over a career.** We sorted 643 fighters with ten or more fights twice, from alternate fights. The two labels agreed 49% of the time, against 17% by chance.

### 3.5 Do some archetypes beat others?

This is the “styles make fights” question. To test it, we compare how often each archetype beat the others with how often Version 3, which knows nothing about archetypes, expected it to. A gap between the two would mean that type matters beyond ability. Each fighter is placed using only their earlier fights, and needs at least three.

| Against all other archetypes | 2017–22 expected | 2017–22 won | 2023–26 expected | 2023–26 won |
| --- | --- | --- | --- | --- |
| Mauler | 58.2% | 59.0% | 59.7% | 57.4% |
| Knockout artist | 50.3% | 51.2% | 51.7% | 51.6% |
| Technical kicker | 49.9% | 55.5% | 49.6% | 50.4% |
| Submission hunter | 47.4% | 46.6% | 48.3% | 45.6% |
| Point fighter | 47.5% | 45.2% | 47.6% | 47.5% |
| Brawler | 47.2% | 43.6% | 43.6% | 46.3% |

Maulers win most often. Version 3 already anticipates this, because its features include their takedowns, control and ratings.

One pairing stood out. From 2017 to 2022, technical kickers beat brawlers 13 points more often than expected (112 fights, SE about 4.5 points). In the 106 later fights the gap was 3 points, which is well within sampling error. Since 15 pairings were examined, one large gap would not be unusual.

## 4 Using archetypes to forecast

Once every fighter has a category, it can be used as a feature to the model. This section tests whether the category adds information that the model does not already have.

### 4.1 The six archetypes as features

For each test year we refit the groups on careers up to January 1, then placed each fighter using only their earlier fights. Fighters with fewer than three fights get no archetype. We added the result to Version 3 in five forms:

- **Archetype.** One indicator (one-hot) feature per cluster.
- **Partial membership.** Six membership shares (a soft assignment) instead of one label, so a fighter can be mostly a brawler and partly a technical kicker.
- **Archetype matchup.** Interaction terms for the pairing of the two archetypes as well, so the model can learn that brawlers struggle with technical kickers.
- **Partial membership matchup.** The same pairing, built from the six shares.
- **Own weights for each archetype.** Interactions of the archetype with rating, age, striking and grappling, so that each can matter more or less depending on the types involved.

| Added to Version 3 | Log loss | Accuracy | Gain | 95% interval | Picks changed | Of those, right |
| --- | --- | --- | --- | --- | --- | --- |
| **Nothing** | **0.6177** | **66.3%** |  |  |  |  |
| Archetype | 0.6181 | 66.3% | −0.0004 | −0.0013 to 0.0005 | 29 | 14 |
| Partial membership | 0.6176 | 66.4% | 0.0000 | −0.0009 to 0.0010 | 31 | 16 |
| Archetype matchup | 0.6186 | 65.9% | −0.0009 | −0.0026 to 0.0007 | 49 | 20 |
| Partial membership matchup | 0.6176 | 66.3% | 0.0001 | −0.0015 to 0.0018 | 56 | 28 |
| Own weights for each archetype | 0.6194 | 66.7% | −0.0018 | −0.0045 to 0.0010 | 80 | 44 |

The table covers 2,069 fights from 2023 to 2026. On the 2017 to 2022 fights, all five forms had a worse log loss than plain Version 3.

When the archetype changed a pick, the new pick was right about half the time, which is no better than chance. It moved the average forecast by 0.7 percentage points.

**The label does carry some information.** It improves a model that has very few features. With only our UFC rating as a feature, adding the archetype raised accuracy from 56.1% to 57.2% on the later fights, and the gain in log loss was 0.0028 (95% interval 0.0002 to 0.0054). On the 2017 to 2022 fights that gain was smaller and could be sampling error. With rating and age, accuracy went from 62.5% to 62.9%, which is also within sampling error.

**Version 3 already contains this information.** An archetype is a summary of takedowns, control, knockdowns, pace and results. Version 3 sees most of those numbers directly, so a summary of them adds little.

### 4.2 Earlier style groups

Before the archetypes we tried a narrower grouping. It used 12 rates that say how a fighter fights but not how they win, and it gave three groups: distance strikers, clinch fighters and wrestlers. A four-group version was less stable but still usable. These went through the full two-stage test, in several forms:

- **Group label.** Each fighter’s group enters as a feature, so the model can learn that members of one group do slightly better or worse than their ratings suggest.
- **Group matchup.** The pair of groups enters instead, so the model can learn that strikers struggle with clinch fighters in particular.
- **Group-specific weights.** Each group gets its own weight on the main features. Age, for example, could matter more for wrestlers.
- **Style rates without groups.** The 22 style numbers enter directly. If clustering discarded useful detail, this would recover it.
- **Past results against similar opponents.** This one uses no groups at all. It is described next.

### 4.3 Learning from similar opponents

Suppose a fighter is about to face a high-volume kickboxer who rarely wrestles. Their earlier fights against that kind of opponent should tell us more than their fights against wrestlers.

For each past fight we therefore measure how similar that opponent was to the next one, using 18 style rates, and whether the fighter did better or worse than Version 3 expected at the time. We then average the second measure, giving more weight to the more similar opponents:

```math
h = \frac{\sum_i s_i \,(\text{won}_i - p_i)}{\sum_i s_i + 1}
```

Here s is the similarity of past opponent i to the next one, from 0 to 1. The term in brackets is 1 or 0 for a win or loss, minus the probability Version 3 gave at the time. This is the residual of the forecast, and h is its similarity-weighted average. The extra 1 in the denominator shrinks the result toward zero when there are few similar opponents. A positive h means the fighter has beaten expectations against this type.

### 4.4 Style group results on 2017 to 2022

| Added to Version 3 | Gain | SE |
| --- | --- | --- |
| Group label, three groups | 0.0004 | 0.0004 |
| Group label, four groups | 0.0008 | 0.0004 |
| Group matchup, three groups | 0.0006 | 0.0005 |
| Group-specific weights, three groups | 0.0002 | 0.0009 |
| 22 style rates, no groups | 0.0011 | 0.0007 |
| Past results against similar opponents | 0.0008 | 0.0009 |

For scale, the step from Version 2 to Version 3 was worth 0.0226 on the same fights. Every style gain is at least 20 times smaller, and none reaches two standard errors.

The four-group label came closest. We also scored it on 2010 to 2016, where it made forecasts slightly worse. Four of the finalists come from this section: both group labels, the style rates and the similar-opponent history.

## 5 Neural networks

Version 3 gives every feature one fixed coefficient. A year of age costs the same whether the fighter is a wrestler or a boxer, and there are no interactions between features. A neural network has no such constraint, so it is a natural way to test whether Version 3 is missing nonlinear effects or interactions.

### 5.1 Networks on the same features

The first set sees the same information as Version 3, with the style rates added in some runs. They differ in the functions that they can represent.

| Network | What it can learn that Version 3 cannot | Log loss | Gain (SE) |
| --- | --- | --- | --- |
| Version 3, for reference |  | 0.6306 |  |
| Difference network | Nonlinear effects and interactions of the feature differences | 0.6304 | 0.0002 (0.0003) |
| Pair network with style rates | How one fighter’s traits interact with the other’s | 0.6289 | 0.0017 (0.0013) |
| Additive network | A nonlinear function of each feature, but no interactions | 0.6303 | 0.0003 (0.0011) |
| Separate-strength network | One learned strength score per fighter, which are then compared | 0.6344 | −0.0037 (0.0016) |
| Cross network | Products of one fighter’s features with the other’s | 0.6340 | −0.0033 (0.0017) |
| Small transformer | Which features to pay attention to in each fight | 0.6373 | −0.0067 (0.0023) |

The larger designs performed worse, which we attribute to overfitting. In tests on earlier years, one network left to train without limits drove its error on past fights down to 0.14 while its error on new fights rose to 1.83. The networks that did well were small, heavily regularized, and ended up behaving much like Version 3.

The pair network with style rates had the best log loss of all 172 configurations. Most of its gain came from the style rates, since adding those to plain Version 3 already gave 0.0011.

### 5.2 Networks that read a career

The second set reads a fighter’s earlier fights in order and forms its own estimate of the fighter instead of using our ratings.

| Network | How it reads a career | Fight history only | With Version 3’s features |
| --- | --- | --- | --- |
| Recurrent network | One fight at a time, updating a hidden state | 0.6602 | 0.6321 |
| Transformer | All past fights at once, weighted by self-attention | 0.6627 | Not scored |
| Cross-attention network | Picks out the past fights most relevant to the next opponent | 0.6663 | 0.6319 |
| Fighter-state network | Keeps a state for every fighter, updated after each bout using the opponent’s state | 0.6642 | 0.6305 |

With history alone the networks do about as well as four of our ratings, which score 0.6586 by themselves. Adding Version 3’s features brings them close to Version 3 without a clear improvement. The best result, 0.6301, came from fixing Version 3’s forecast as an offset and letting the fighter-state network add only a small correction in log-odds.

One result here supports the main lesson of the first paper. When the fighter-state network could see how strong each past opponent was, its log loss improved by 0.0052 (SE 0.0020). This suggests that it learned to adjust for opponents on its own.

### 5.3 Learned fighter vectors

In the last approach, a network learns embeddings of fighters from auxiliary targets, without being told who won. It reads a career and predicts what will happen in the next fight: strikes, takedowns, control and how it ends. To do that well it has to compress each fighter into 16 numbers that capture how they fight.

The vectors contain useful information. They predict next-fight statistics slightly better than the 18 style rates, explaining 15.7% of the variation against 14.0%. They also recognize fighters. With an 8-number version built from one part of a career, the closest match among 319 fighters is the same person in 4.5% of cases, against 0.3% by chance.

However, most of this information was already available. Between 74% and 85% of what the learned vectors contain can be rebuilt from the features we already had. Added to Version 3, the 16 numbers gained 0.0012 (SE 0.0011).

## 6 The 2023 to 2026 test

The seven finalists are the four from sections 4.2 to 4.4 and the best of each network approach from section 5. All seven had a lower log loss than Version 3 on the selection fights, and none did on the later fights.

![No finalist improved on Version 3 in the later fights](figures/styles_final_test.png)

*Figure 2. Gain over Version 3 for the seven finalists. 2,868 selection fights and 2,069 later fights. Intervals resample whole event dates.*

| Model | Log loss | Accuracy | Gain | 95% interval |
| --- | --- | --- | --- | --- |
| **Version 3** | **0.6177** | **66.3%** |  |  |
| Vectors from fight history | 0.6178 | 65.9% | −0.0001 | −0.0024 to 0.0021 |
| Group label, three groups | 0.6178 | 66.0% | −0.0001 | −0.0011 to 0.0008 |
| Group label, four groups | 0.6178 | 66.2% | −0.0002 | −0.0012 to 0.0009 |
| 22 style rates | 0.6179 | 66.4% | −0.0002 | −0.0019 to 0.0015 |
| Results against similar opponents | 0.6181 | 65.9% | −0.0004 | −0.0019 to 0.0012 |
| Fighter-state network correction | 0.6181 | 66.1% | −0.0004 | −0.0017 to 0.0010 |
| Pair network with style rates | 0.6196 | 66.6% | −0.0019 | −0.0042 to 0.0004 |

Every interval includes zero, so we cannot conclude that any finalist is worse. The intervals do make a large improvement unlikely. The highest upper limit is 0.0021, about an eighth of what Version 3 gained over Version 2 on these same fights.

The pair network illustrates selection bias, the risk of selecting from many candidates. It ranked first of 172 on the selection fights and last of seven on the later ones. It picked slightly more winners than Version 3, but it scored worse when the two disagreed by more than five points.

## 7 Explaining the forecasts

Since the models were about equally accurate, we compare them on how well they explain a forecast.

### 7.1 One fight explained by each model

On April 8, 2023, Alex Pereira defended his title against Israel Adesanya, whom he had knocked out five months earlier. Each model below learned only from fights before 2023. Adesanya won.

| Model | Pereira’s win probability | What it can tell us |
| --- | --- | --- |
| Version 3 | 36% | Adesanya has the stronger career record across all promotions and the better grappling and striking numbers, and he is two years younger. Pereira has the red corner and the better UFC record and rating. |
| Three style groups | 39% | The same, plus: Pereira is a clinch fighter and Adesanya a distance striker, and distance strikers had been doing slightly worse than their ratings. |
| Results against similar opponents | 47% | The same as Version 3, plus: Pereira has already beaten Adesanya, and Adesanya lost to Pereira and to Jan Błachowicz when he was expected to win. |
| Vectors from fight history | 31% | Version 3’s reasons, plus 16 learned numbers that have no names. |
| Fighter-state network correction | 35% | Version 3’s reasons, plus one correction with no reason attached. |
| Pair network with style rates | 39% | No reasons of its own. |

The similar-opponent model gave an explanation close to what a fan might say, namely that Pereira had already beaten Adesanya. Version 3 was still closer to the result, although a single fight cannot show that one model is better.

### 7.2 Reasons that add up

Version 3 starts from an even fight and lets each area push the forecast toward one fighter. In log-odds, where an even fight is zero, the pushes for this fight were:

| Area | Toward Pereira (+) or Adesanya (−) |
| --- | --- |
| All-promotion record | −0.35 |
| Grappling | −0.23 |
| Age | −0.17 |
| Striking | −0.11 |
| Size and stance | −0.02 |
| Chin and layoff | +0.01 |
| Record and rating | +0.10 |
| Red corner | +0.22 |
| **Total** | **−0.56, which is a 36% chance** |

The contributions add up to the forecast exactly. The archetype, style-group and similar-opponent models keep this property, because each only adds lines to the table.

### 7.3 What the networks learned

A network does not provide such a table, so we examined the networks in other ways.

**It is nearly linear.** We fitted a linear surrogate model to each network’s forecasts for the later fights, using the same features, and evaluated the surrogate on fights it had not been fitted to. For the pair network this recovered 98.5% of the variation. Most of its output could therefore be reproduced by a model like Version 3. The remaining 1.5% is the part that is hard to explain, and it did not improve the forecasts.

**The learned functions were nearly linear.** The additive network learns a separate function of each feature, so it can be read directly. Version 3 models age as piecewise linear, with a steeper slope after 33. The network received the same two age features and could have bent either of them. In practice the difference was small, and its age effect stays within 1.5 percentage points of Version 3’s from 22 to 40. None of the 60 features showed clear curvature that Version 3 was missing.

![The age effect learned by the network is close to that of Version 3](figures/styles_age.png)

*Figure 3. Effect of age in Version 3 and in the additive network, both fitted on fights from 2005 to 2022.*

**Attention did not provide an explanation.** Networks with attention are often said to show what they are looking at. The cross-attention network was built to pick the past fights most relevant to the next opponent. It weighted all of them almost equally.

**The learned states were mostly one-dimensional.** In the fighter-state network, about three quarters of the variation between fighters lay along a single direction. We interpret this as overall strength, which is what a rating already measures.

### 7.4 Accuracy and explanation

| Model | Reasons add up exactly | Reasons in plain terms | Accuracy against Version 3 |
| --- | --- | --- | --- |
| Version 3 | Yes | Yes |  |
| Archetypes and style groups | Yes | Yes | Level |
| Results against similar opponents | Yes | Yes | Level |
| Vectors from fight history | Yes | No | Level |
| Fighter-state network correction | Only the Version 3 part | Only the Version 3 part | Level |
| Pair network with style rates | No | No | Level or slightly worse |

It is often assumed that a model which is harder to explain will produce better forecasts. We found no such benefit here, which is consistent with a wider argument by [Rudin](https://arxiv.org/abs/1811.10154) (2019), who advises using an interpretable model when it performs as well as a black-box one.

## 8 Limitations

Finding no improvement can mean that there is no effect or that the test had too little statistical power to detect it. To estimate the power, we injected synthetic style effects of known size into the data and measured how often our tests detected them. We did this for the earlier style groups. With six archetypes there are fewer fights per pairing, so small effects are even harder to detect.

- Large effects would have been detected. When the opponent’s group typically shifted an even fight by about seven points, the test had a power of 90%.
- However, small effects could still be missed. For shifts of about half that size the power was only 15% to 55%, depending on the form they took. A real but modest style effect is still possible.

Other limits apply:

- Our statistics may miss what matters. We have counts of strikes and takedowns, not footwork, timing or stance switching. A style that is visible only on film is not captured.
- Styles change, though we describe a fighter by their past. A fighter who recently changed training camps is still described by their earlier fights.
- The data are small for neural networks. There were 6,383 training fights before the test years began. Networks tend to need more, and simple methods are often hard to beat on tables of this size ([Grinsztajn et al.](https://arxiv.org/abs/2207.08815), 2022). A different design or more data could change the result.
- The baseline had an advantage. Version 3’s features were chosen partly on the 2017 to 2022 fights, which makes it harder to beat there. The later fights do not have that problem.
- The final test cannot be reused, since these seven models have now been scored on 2023 to 2026. Any further idea needs fights that have not happened yet.

## 9 Conclusion

The data support many of the common descriptions of fighters. From career statistics alone, Nurmagomedov is a mauler, Ngannou is a knockout artist and Oliveira is a submission hunter. The boundaries between groups are not sharp, and about one fighter in seven does not have a stable placement in any of them.

The archetypes are useful for describing a fighter, but they did not improve the forecasts beyond what Version 3 already captures through ratings, age, striking and grappling.

The neural networks led to a similar conclusion. Although they were free to find other patterns, the ones we examined behaved much like Version 3, with nearly linear effects, forecasts close to a linear function of the features, and an overall strength score adjusted for opponents.

We therefore keep Version 3 as the forecasting model. The archetypes remain useful as a label beside the forecast, together with the stability of each fighter’s placement, but they should not be used to adjust it.

## Reproducibility

The code is in the [mma-analytics repository](https://github.com/noahruiz416/mma-analytics):

- `research/archetypes` finds the six archetypes, checks them against reputations and tests them as features. It lists the placement of all 1,289 fighters and all 41 reputations.
- `research/neural` has the earlier style groups, the similar-opponent model and the networks. It also holds the test plan as it was written before the final scoring, and the scores of all 172 configurations.

The experiments were run and this paper was drafted with Claude, an AI system.

## References

1. Agarwal, R., Melnick, L., Frosst, N. et al. (2021). [Neural additive models: Interpretable machine learning with neural nets](https://arxiv.org/abs/2004.13912). arXiv:2004.13912. *Our additive network follows this design.*
2. Grinsztajn, L., Oyallon, E. and Varoquaux, G. (2022). [Why do tree-based models still outperform deep learning on tabular data?](https://arxiv.org/abs/2207.08815) arXiv:2207.08815.
3. Jain, S. and Wallace, B. C. (2019). [Attention is not explanation](https://arxiv.org/abs/1902.10186). arXiv:1902.10186. *On why attention weights should not be read as reasons.*
4. Rossi, E., Chamberlain, B., Frasca, F. et al. (2020). [Temporal graph networks for deep learning on dynamic graphs](https://arxiv.org/abs/2006.10637). arXiv:2006.10637. *Our fighter-state network is a small version of this idea.*
5. Rudin, C. (2019). [Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead](https://arxiv.org/abs/1811.10154). arXiv:1811.10154.
6. The first paper in this project: [Predicting UFC fights with opponent-adjusted ratings](paper.md) (2026).
