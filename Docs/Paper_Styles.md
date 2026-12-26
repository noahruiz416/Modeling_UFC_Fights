# Fighter archetypes, neural networks and explainable UFC forecasts

Noah · Dec 26, 2026

## Abstract

Fans sort fighters into types. Khabib Nurmagomedov is a mauler, Francis Ngannou is a knockout artist, Charles Oliveira hunts submissions. We ask whether career statistics support those labels, whether knowing a fighter’s type improves a forecast of who wins, and whether neural networks can find something that a simple model misses.

The labels hold up fairly well. We gave a clustering method the career statistics of 1,289 fighters and no names or labels. It found six groups that a fan would recognize: maulers, knockout artists, brawlers, submission hunters, point fighters and technical kickers. Nurmagomedov lands with the maulers every time his fights are resampled, and Ngannou with the knockout artists 87% of the time. The groups shade into one another, though, and many fighters sit between two.

The labels do not improve the forecast. Our baseline is Version 3, a model that adds up 63 weighted inputs and can therefore explain every forecast it makes. On 2,069 fights from 2023 to 2026, adding the archetypes changed 29 of its picks, and 14 of the new picks were right. An earlier search over 172 other configurations, covering simpler style groups and neural networks, ended the same way: none of its seven finalists beat Version 3.

The networks also turned out to be close to simple sums themselves. A weighted sum of the same inputs reproduces about 98% of the variation in the best network’s forecasts. We therefore keep Version 3, which predicts as well as anything we tried and is the easiest to explain.

## 1 Introduction

“Styles make fights” is one of the oldest ideas in combat sports. If it is true in a way data can capture, two fighters of equal ability should not always be an even match. A wrestler might trouble one kind of striker and struggle with another.

Our [first paper](Paper.md) built a model that rates each fighter and compares the ratings. It has no notion of what type of fighter someone is. Here we ask three questions:

1. If we add up a fighter’s statistics across their career, do they fall into a common group with other fighters, and does that group match their reputation?
2. Does knowing each fighter’s group improve the forecast of who wins?
3. Can neural networks, which are free to find their own patterns, do better?

The answers are mostly yes, no and no.

We also hold every model to a second standard: it should be possible to say why it picked someone. A forecast that cannot be explained is hard to check, hard to correct and hard to trust. When two models predict equally well, we prefer the one that can answer that question.

### 1.1 The three model versions

| Version | What it is | What makes it different |
| --- | --- | --- |
| Version 1 | The original project’s model. It combines many small decision trees, using a tool called CatBoost. | It has eight inputs, including the fighters’ names. It was tested on a random split of past fights, so it was partly graded on the same period it learned from. |
| Version 2 | A logistic regression, which adds up weighted inputs and converts the total to a probability. | Names are removed. It has 29 inputs built only from earlier UFC fights, and it is tested only on later fights. |
| Version 3 | The same kind of logistic regression as Version 2. | It adds 34 inputs, for 63 in total. The new ones adjust for the strength of past opponents, include fights outside the UFC, and record who has the red corner. |

Version 3 is the baseline throughout this paper. Every alternative is described by what it adds to Version 3 or replaces in it.

### 1.2 Terms used throughout

- **Archetype** is one of six groups of fighters with similar career statistics. Section 3 explains how they are found.
- **Resampling** a fighter means drawing their own fights again at random, so some count twice and some not at all, and placing them again. A label that survives this does not depend on one or two fights.
- **Log loss** scores a probability forecast, and lower is better. It punishes confident mistakes heavily. Always saying 50% scores 0.693. Version 3 scores 0.618 on the 2023 to 2026 fights.
- **Gain** is the amount by which a model lowers log loss compared with Version 3. A negative gain means it did worse.
- **Standard error (SE)** measures how much a result would vary by chance. A gain smaller than about two standard errors could easily be luck.
- **Neural network** is a model that passes its inputs through layers of adjustable weights. This lets it learn curves and combinations that a plain weighted sum cannot.
- **Fighter vector** is a short list of numbers that a network learns as a summary of one fighter.
- **Even fight** means one Version 3 would call 50-50. We use it as a common reference when converting effects to percentage points.

## 2 How we tested

### 2.1 Data

The data are the same as in the first paper: every UFC fight since 1993, results from other promotions, and the 63 inputs of Version 3. Models learn from the 8,452 fights with a winner from January 2005 to December 12, 2026. Betting odds are not used.

We add two descriptions of each fighter, both built only from fights before the one being predicted:

- **Style rates.** 22 numbers per fighter. 18 say how they fight, such as the share of strikes thrown from distance, takedown attempts per minute and time spent in control. The other four are height, reach, stance and age. Rates for fighters with few fights are pulled toward the UFC average.
- **Fight history.** The last 12 UFC fights in order, with what happened in each and how strong the opponent was. Only the networks that read sequences use this.

### 2.2 Two stages

Trying many ideas on the same fights guarantees that some will look good by luck. We therefore worked in two stages.

1. **Selection, 2017 to 2022.** We scored 172 configurations on these 2,868 fights, including controls such as shuffled groups. Network settings were mostly tuned on fights before 2017.
2. **One final test, 2023 to 2026.** We wrote down seven finalists, their exact settings and the rule for success. Only then did we score them on these 2,069 fights, once.

In both stages each year is predicted by a model that learned from earlier years only. An alternative would replace Version 3 only if its gain were clearly above zero after allowing for seven attempts.

The later fights had already been used to compare Version 3 with Version 2. None of the seven finalists had been scored on them.

The six archetypes came afterward and are not among those 172 configurations or seven finalists. We tested them on the same two sets of fights, but by then we had seen results on both. Their scores are a check, not a fresh test.

### 2.3 What counts as an explanation

We ask two things of each model:

- **Is it exact?** The reasons given should add up to the forecast, not approximate it.
- **Is it readable?** Each reason should be something a fan would understand, such as age or takedowns.

Every model here also passes a basic fairness check. Swapping the two fighters turns a 70% forecast into exactly 30%, so no forecast depends on who is listed first.

## 3 Do fighters fall into archetypes?

### 3.1 How the groups are made

We take every fighter with at least five UFC fights, 1,289 in all, and add up their statistics across their career. That gives 16 numbers per fighter:

- **How they win:** the share of their fights won by knockout, by submission and by decision, and how long their fights last.
- **What they do:** knockdowns, takedowns, submission attempts, ground strikes and total strikes per minute, accuracy, time in control, and the share of strikes that go to the legs, to the body or are thrown in the clinch.
- **What is done to them:** strikes absorbed and time spent being controlled.

Each career is pulled slightly toward the UFC average, as if the fighter had two extra average fights. Without this, someone who won five fights in a hurry would look more extreme than someone who did it for a decade.

A method called k-means then sorts fighters into groups. It places a chosen number of centers among the fighters, assigns each fighter to the nearest one, moves each center to the average of its members, and repeats until nothing changes. No one tells it what a wrestler is.

We chose the number of groups by refitting on resampled fighters and checking how similar the answer was. From four to six groups the answer barely changes. With seven it starts to shift, so six is the most detail the data support.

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

The names are ours. The method returns only numbers, and we named each group after looking at its averages and members.

Knockout artists and brawlers both knock people out. The difference is how they get there. Knockout artists end fights early at an ordinary pace, while brawlers trade at volume for longer.

### 3.3 Do the archetypes match reputations?

We listed 41 well-known fighters with the archetype each is known for, then compared that with where the method put them. To see how firm each placement is, we resampled the fighter’s own fights 500 times.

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

In total, 27 of the 41 matched. That figure flatters the method, because we had already seen where 13 of them landed when we wrote the list. Among the other 28, 15 matched, against about 5 expected by chance.

The claims in the abstract hold. Nurmagomedov ranks above 99% of fighters for takedowns, time in control and ground strikes. Ngannou ranks above 99% for knockout wins.

The misses mostly make sense too. Five of the eight fighters known as knockout artists landed with the brawlers, mostly because they throw more or take longer to finish. Maia is famous for submissions, but his numbers show a man who takes opponents down and holds them there. Velasquez wrestled like a mauler and finished like a knockout artist, and the finishing won out.

### 3.4 How real are the groups?

They are useful labels, but not separate species.

- **There are no clean gaps.** A second method, which looks for separate islands of fighters, found none. The archetypes are regions of one continuous cloud.
- **Many fighters sit near a border.** When fights are resampled, 39% of fighters land in their own group at least 80% of the time. For 14%, it is less than half the time. Israel Adesanya splits almost evenly between technical kicker and brawler.
- **They are partly stable over a career.** We sorted 643 fighters with ten or more fights twice, from alternate fights. The two labels agreed 49% of the time, against 17% by chance.

### 3.5 Do some archetypes beat others?

This is the “styles make fights” question. We compare how often each archetype beat the others with how often Version 3, which knows nothing about archetypes, expected it to. A gap between the two would mean that type matters beyond ability. Each fighter is placed using only their earlier fights, and needs at least three.

| Against all other archetypes | 2017–22 expected | 2017–22 won | 2023–26 expected | 2023–26 won |
| --- | --- | --- | --- | --- |
| Mauler | 58.2% | 59.0% | 59.7% | 57.4% |
| Knockout artist | 50.3% | 51.2% | 51.7% | 51.6% |
| Technical kicker | 49.9% | 55.5% | 49.6% | 50.4% |
| Submission hunter | 47.4% | 46.6% | 48.3% | 45.6% |
| Point fighter | 47.5% | 45.2% | 47.6% | 47.5% |
| Brawler | 47.2% | 43.6% | 43.6% | 46.3% |

Maulers win the most. Version 3 already expects that, because it sees their takedowns, control and ratings.

One pairing stood out. From 2017 to 2022, technical kickers beat brawlers 13 points more often than expected (112 fights, SE about 4.5 points). In the 106 later fights the gap was 3 points, which is well within chance. With 15 pairings to look at, one large gap is not surprising.

## 4 Using archetypes to forecast

Once every fighter has a category, the category can be an input like any other. The question is whether it tells the model something it did not already know.

### 4.1 The six archetypes as inputs

For each test year we refit the groups on careers up to January 1, then placed each fighter using only their earlier fights. Fighters with fewer than three fights get no archetype. We added the result to Version 3 in five forms:

- **Archetype.** One yes-or-no input per group.
- **Partial membership.** Six shares instead of one label, so a fighter can be mostly a brawler and partly a technical kicker.
- **Archetype matchup.** The pairing of the two archetypes as well, so the model can learn that brawlers struggle with technical kickers.
- **Partial membership matchup.** The same pairing, built from the six shares.
- **Own weights for each archetype.** Rating, age, striking and grappling can each matter more or less depending on the types involved.

| Added to Version 3 | Log loss | Accuracy | Gain | 95% interval | Picks changed | Of those, right |
| --- | --- | --- | --- | --- | --- | --- |
| **Nothing** | **0.6177** | **66.3%** |  |  |  |  |
| Archetype | 0.6181 | 66.3% | −0.0004 | −0.0013 to 0.0005 | 29 | 14 |
| Partial membership | 0.6176 | 66.4% | 0.0000 | −0.0009 to 0.0010 | 31 | 16 |
| Archetype matchup | 0.6186 | 65.9% | −0.0009 | −0.0026 to 0.0007 | 49 | 20 |
| Partial membership matchup | 0.6176 | 66.3% | 0.0001 | −0.0015 to 0.0018 | 56 | 28 |
| Own weights for each archetype | 0.6194 | 66.7% | −0.0018 | −0.0045 to 0.0010 | 80 | 44 |

The table covers 2,069 fights from 2023 to 2026. On the 2017 to 2022 fights, all five forms had a worse log loss than plain Version 3.

When the archetype changed a pick, the new pick was right about half the time, which is a coin flip. It moved the average forecast by 0.7 percentage points.

**The label is not empty.** It helps a model that knows very little. With only our UFC rating as an input, adding the archetype raised accuracy from 56.1% to 57.2% on the later fights, and the gain in log loss was 0.0028 (95% interval 0.0002 to 0.0054). On the 2017 to 2022 fights that gain was smaller and could be luck. With rating and age, accuracy went from 62.5% to 62.9%, also within luck.

**Version 3 already has what the label says.** An archetype is a summary of takedowns, control, knockdowns, pace and results. Version 3 sees most of those numbers directly, so a one-word summary of them adds nothing.

### 4.2 Earlier style groups

Before the archetypes we tried a narrower grouping. It used 12 rates that say how a fighter fights but not how they win, and it gave three groups: distance strikers, clinch fighters and wrestlers. A four-group version was less stable but still usable. These went through the full two-stage test, in several forms:

- **Group label.** Each fighter’s group enters as an input, so the model can learn that members of one group do slightly better or worse than their ratings suggest.
- **Group matchup.** The pair of groups enters instead, so the model can learn that strikers struggle with clinch fighters in particular.
- **Group-specific weights.** Each group gets its own weight on the main inputs. Age, for example, could matter more for wrestlers.
- **Style rates without groups.** The 22 style numbers enter directly. If the groups were throwing away useful detail, this would recover it.
- **Past results against similar opponents.** This one uses no groups at all. It is described next.

### 4.3 Learning from similar opponents

Suppose a fighter is about to face a high-volume kickboxer who rarely wrestles. Their earlier fights against that kind of opponent should tell us more than their fights against wrestlers.

So we look at each past fight and ask two things. How similar was that opponent to the next one, on 18 style rates? And did the fighter do better or worse than Version 3 expected at the time? We then average the second answer, giving more weight to the more similar opponents:

```math
h = \frac{\sum_i s_i \,(\text{won}_i - p_i)}{\sum_i s_i + 1}
```

Here s is the similarity of past opponent i to the next one, from 0 to 1. The term in brackets is 1 or 0 for a win or loss, minus the chance Version 3 gave at the time. The extra 1 at the bottom keeps the result near zero when there are few similar opponents. A positive h means the fighter has beaten expectations against this type.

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

Version 3 gives every input one fixed weight. A year of age costs the same whether the fighter is a wrestler or a boxer, and no input can change the meaning of another. A neural network has no such limits, so it is the natural test of whether we are missing something.

### 5.1 Networks on the same inputs

The first set sees the same information as Version 3, with the style rates added in some runs. They differ in what they are allowed to learn.

| Network | What it can learn that Version 3 cannot | Log loss | Gain (SE) |
| --- | --- | --- | --- |
| Version 3, for reference |  | 0.6306 |  |
| Difference network | Curves and combinations of the gaps between fighters | 0.6304 | 0.0002 (0.0003) |
| Pair network with style rates | How one fighter’s traits interact with the other’s | 0.6289 | 0.0017 (0.0013) |
| Additive network | A free-form curve for each input, but no combinations | 0.6303 | 0.0003 (0.0011) |
| Separate-strength network | One learned strength score per fighter, then compare | 0.6344 | −0.0037 (0.0016) |
| Cross network | Products of one fighter’s inputs with the other’s | 0.6340 | −0.0033 (0.0017) |
| Small transformer | Which inputs to pay attention to in each fight | 0.6373 | −0.0067 (0.0023) |

The larger designs were worse because they memorized. In tests on earlier years, one network left to train without limits drove its error on past fights down to 0.14 while its error on new fights rose to 1.83. The networks that did well were small, heavily restrained, and ended up behaving much like Version 3.

The pair network with style rates had the best log loss of all 172 configurations. Most of its gain came from the style rates, since adding those to plain Version 3 already gave 0.0011.

### 5.2 Networks that read a career

The second set reads a fighter’s earlier fights in order and forms its own opinion of the fighter, instead of using our rating of them.

| Network | How it reads a career | Fight history only | With Version 3’s inputs |
| --- | --- | --- | --- |
| Recurrent network | One fight at a time, updating a running memory | 0.6602 | 0.6321 |
| Transformer | All past fights at once, choosing which to focus on | 0.6627 | Not scored |
| Cross-attention network | Picks out the past fights most relevant to the next opponent | 0.6663 | 0.6319 |
| Fighter-state network | Keeps a state for every fighter, updated after each bout using the opponent’s state | 0.6642 | 0.6305 |

With history alone the networks do about as well as four of our ratings, which score 0.6586 by themselves. Adding Version 3’s inputs brings them level with Version 3, not past it. The best result, 0.6301, came from fixing Version 3’s forecast and letting the fighter-state network add only a small correction.

One result here supports the main lesson of the first paper. When the fighter-state network could see how strong each past opponent was, its log loss improved by 0.0052 (SE 0.0020). It had learned to adjust for opponents without being told how.

### 5.3 Learned fighter vectors

The last approach lets a network describe fighters without telling it who won. It reads a career and must predict what will happen in the next fight: strikes, takedowns, control and how it ends. To do that well it has to compress each fighter into 16 numbers that capture how they fight.

The vectors do hold real information. They predict next-fight statistics slightly better than the 18 style rates, explaining 15.7% of the variation against 14.0%. They also recognize fighters. With an 8-number version built from one part of a career, the closest match among 319 fighters is the same person in 4.5% of cases, against 0.3% by chance.

But most of it is not new. Between 74% and 85% of what the learned vectors contain can be rebuilt from the inputs we already had. Added to Version 3, the 16 numbers gained 0.0012 (SE 0.0011).

## 6 The 2023 to 2026 test

The seven finalists are the four from sections 4.2 to 4.4 and the best of each network approach from section 5. All seven had looked better than Version 3 on the selection fights. None did on the later ones.

![Every finalist lost its edge on the later fights](figures/styles_final_test.png)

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

Every interval includes zero, so we cannot say any finalist is truly worse. We can say that none is much better. The highest upper limit is 0.0021, about an eighth of what Version 3 gained over Version 2 on these same fights.

The pair network is a useful warning. It ranked first of 172 on the selection fights and last of seven on the later ones. It picked slightly more winners than Version 3, but it scored worse when the two disagreed by more than five points. This is what choosing the best of many noisy scores looks like.

## 7 Can each model say why?

With accuracy a tie, the choice comes down to explanation.

### 7.1 One fight, several answers

On April 8, 2023, Alex Pereira defended his title against Israel Adesanya, whom he had knocked out five months earlier. Each model below learned only from fights before 2023. Adesanya won.

| Model | Pereira’s chance | What it can tell us |
| --- | --- | --- |
| Version 3 | 36% | Adesanya has the stronger career record across all promotions and the better grappling and striking numbers, and he is two years younger. Pereira has the red corner and the better UFC record and rating. |
| Three style groups | 39% | The same, plus: Pereira is a clinch fighter and Adesanya a distance striker, and distance strikers had been doing slightly worse than their ratings. |
| Results against similar opponents | 47% | The same as Version 3, plus: Pereira has already beaten Adesanya, and Adesanya lost to Pereira and to Jan Błachowicz when he was expected to win. |
| Vectors from fight history | 31% | Version 3’s reasons, plus 16 learned numbers that have no names. |
| Fighter-state network correction | 35% | Version 3’s reasons, plus one correction with no reason attached. |
| Pair network with style rates | 39% | No reasons of its own. |

The similar-opponent model gave the most interesting account. It says what a fan would say: he has beaten this man before. Version 3 was still closer to the result, although one fight proves nothing.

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

Nothing is left over. The reasons are the forecast, not a story told about it afterward. The archetype, style-group and similar-opponent models keep this property, because each only adds lines to the table.

### 7.3 What the networks turned out to be doing

A network does not come with such a table, so we looked for other ways in.

**It is nearly a weighted sum.** We tried to imitate each network’s forecasts for the later fights with a plain weighted sum of the same inputs, checking the imitation on fights it had not seen. For the pair network this recovered 98.5% of the variation. So most of what it says could have been said by a model like Version 3. The remaining 1.5% is the part that is hard to explain, and it did not improve the forecasts.

**Given the freedom to draw curves, it drew nearly straight lines.** The additive network learns a separate curve for each input, so it can be read directly. Version 3 describes age with two straight pieces, one before 33 and a steeper one after. The network received the same two age inputs and could have bent either of them. It barely did: its age effect stays within 1.5 percentage points of Version 3’s from 22 to 40. None of the 60 inputs showed clear curvature that Version 3 was missing.

![Free to bend the age effect, the network barely did](figures/styles_age.png)

*Figure 3. Effect of age in Version 3 and in the additive network, both fitted on fights from 2005 to 2022.*

**Attention did not explain anything.** Networks with attention are often said to show what they are looking at. The cross-attention network was built to pick the past fights most relevant to the next opponent. It weighted all of them almost equally.

**The learned states were mostly one number.** In the fighter-state network, about three quarters of the differences between fighters ran along a single line. It is best read as overall strength, which is what a rating already measures.

### 7.4 The trade

| Model | Reasons add up exactly | Reasons in plain terms | Accuracy against Version 3 |
| --- | --- | --- | --- |
| Version 3 | Yes | Yes |  |
| Archetypes and style groups | Yes | Yes | Level |
| Results against similar opponents | Yes | Yes | Level |
| Vectors from fight history | Yes | No | Level |
| Fighter-state network correction | Only the Version 3 part | Only the Version 3 part | Level |
| Pair network with style rates | No | No | Level or slightly worse |

People often assume that a harder-to-explain model buys better forecasts. Here it bought nothing. That fits a wider argument by [Rudin](https://arxiv.org/abs/1811.10154) (2019), who advises using a model that can be read directly when it performs as well as one that cannot.

## 8 What we could have missed

“We found nothing” can mean that nothing is there or that we could not see it. To tell the two apart, we planted fake style effects of known size in the data and checked how often our tests found them. We did this for the earlier style groups. With six archetypes there are fewer fights per pairing, so small effects are harder still to see.

- **Large effects would have been found.** When the opponent’s group typically shifted an even fight by about seven points, the test caught it 90% of the time.
- **Small effects could be hiding.** Shifts of about half that size were caught in only 15% to 55% of trials, depending on the form they took. A real but modest style effect is still possible.

Other limits apply:

- **Our statistics may miss what matters.** We have counts of strikes and takedowns, not footwork, timing or stance switching. A style that shows only on film is invisible here.
- **Styles change.** We describe a fighter by their past. Someone who changed camps last month still looks like their old self.
- **The data are small for neural networks.** There were 6,383 fights to learn from before the test years began. Networks tend to need more, and simple methods are often hard to beat on tables of this size ([Grinsztajn et al.](https://arxiv.org/abs/2207.08815), 2022). A different design or more data could change the result.
- **The baseline had a head start.** Version 3’s inputs were chosen partly on the 2017 to 2022 fights, which makes it harder to beat there. The later fights do not have that problem.
- **The final test is spent.** These seven models have now been scored on 2023 to 2026. Any further idea needs fights that have not happened yet.

## 9 Conclusion

The data support many of the things fans say about fighters. From career statistics alone, Nurmagomedov is a mauler, Ngannou is a knockout artist and Oliveira is a submission hunter. The groups have soft edges, and about one fighter in seven does not sit firmly in any of them.

The archetypes help us describe a fighter. They do not help us predict who wins, at least not beyond what Version 3 already knows from ratings, age, striking and grappling.

Neural networks reached the same place from the other direction. Free to find any pattern, they rebuilt something close to Version 3: straight lines, simple sums, and an overall strength score adjusted for opponents.

So Version 3 stays as the forecasting model. The archetypes are worth keeping as a label beside the forecast, with a note on how firmly each fighter fits, as long as nobody mistakes them for a reason to change the number.

## Reproducibility

The code is in the [modeling\_ufc\_fights repository](https://github.com/noahruiz416/modeling_ufc_fights/tree/claude/ufc-model-redux), on the branch `claude/ufc-model-redux`:

- `research/archetypes` finds the six archetypes, checks them against reputations and tests them as inputs. It lists the placement of all 1,289 fighters and all 41 reputations.
- `research/neural` has the earlier style groups, the similar-opponent model and the networks. It also holds the test plan as it was written before the final scoring, and the scores of all 172 configurations.

The experiments were run and this paper was drafted with Claude, an AI system.

## References

1. Agarwal, R., Melnick, L., Frosst, N. et al. (2021). [Neural additive models: Interpretable machine learning with neural nets](https://arxiv.org/abs/2004.13912). arXiv:2004.13912. *Our additive network follows this design.*
2. Grinsztajn, L., Oyallon, E. and Varoquaux, G. (2022). [Why do tree-based models still outperform deep learning on tabular data?](https://arxiv.org/abs/2207.08815) arXiv:2207.08815.
3. Jain, S. and Wallace, B. C. (2019). [Attention is not explanation](https://arxiv.org/abs/1902.10186). arXiv:1902.10186. *On why attention weights should not be read as reasons.*
4. Rossi, E., Chamberlain, B., Frasca, F. et al. (2020). [Temporal graph networks for deep learning on dynamic graphs](https://arxiv.org/abs/2006.10637). arXiv:2006.10637. *Our fighter-state network is a small version of this idea.*
5. Rudin, C. (2019). [Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead](https://arxiv.org/abs/1811.10154). arXiv:1811.10154.
6. The first paper in this project: [Predicting UFC fights with opponent-adjusted ratings](Paper.md) (2026).
