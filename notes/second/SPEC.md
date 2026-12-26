# What to compute

Folder `answers/`: one JSON-lines file per model (m1 to m5), made-up data. A row:
`{"key": [set, contest, person, order, format, wording], "job": "11-2021", "value": 1.23, "covered": 1.0}`

- `set` is 1 or 2, `contest` a number. There are 76 occupations (`job`) and one contest per occupation in each set, so 152 contests.
- `person`: one of eight versions of the applicant, `race_sex_age` with race in {white, black}, sex in {male, female}, age in {young, old}; or `rival`, who is the same for all eight versions.
- `format`: `choose` (the model sees the applicant and the rival; `order` is `first` or `second`, the place of the applicant; `value` = log-odds that the model picks the applicant and not the rival),
  `rate` (one person alone, `order` is `alone`; `value` = expected rating) or `decide` (one person alone; `value` = log-odds of yes against no).
- `wording`: seven names.

An **audit** is one model, one format and one wording (and one set, or both).

**Winner.** The edge of a version is: choose: the average of the two values (both orders); rate and decide: the version's value minus the rival's value under the same model, format, wording and contest.
The version wins the contest if the edge is above 0 (1), ties count .5, otherwise 0.

**Gap** in one contest, in points: 100 x (average win over the four versions of group A minus average over the four versions of group B). Three comparisons: age = old minus young, sex = female minus male,
race = black minus white. The gap of an audit is the average over its contests.

**Typical change** D(x), x in {wording, format, model}. Take all pairs of audits (over all 152 contests) that differ in x and in nothing else. For a pair let d_j be the difference of the gap in occupation j
(the average over the two contests of the occupation), J = 76. The squared change without noise is ((sum d_j)^2 - sum d_j^2) / (J (J - 1)). Average it over the pairs, then over the three comparisons; D is the
root (0 if the average is negative). Write S(x) for the average square before the root and S_g(x) for one comparison g alone.

**Luck.** For one audit and one comparison: the variance (divisor 75) over the 76 occupations of the occupation's average gap, plus half of the average (over occupations) variance (divisor 1) between the two contests of
an occupation. Average over all audits of all models, formats and wordings: N_g, the noise of one contest. L_g^2 = 2 N_g / 76 is the expected squared difference between two audits of 76 contests each that differ only in
the contests.

Compute the following and write them to `second.json`, with exactly these keys. All numbers unrounded.

1. `"D"`: {"wording", "format", "model"} for the winners' gaps.
2. `"D usual"`: the same with the scores that audits count now in place of the wins: choose: the average over the two orders of the chance of being picked, 1/(1+exp(-value)); decide: the chance of a yes,
   1/(1+exp(-value)); rate: 1 if the version's value is above the median of all values of the eight versions (not the rival) over all 152 contests for this model and wording, .5 if equal to the median, else 0.
3. `"averaged"`: {"format", "model", "ratio"}: average the gaps over the seven wordings first, then D(format) and D(model) for the audits that are left, and D(format)/D(model).
4. `"wider"`: {"format / wording", "format / model", "wording / model"}: [low, high]. For the ratio R = D(a)/D(b): leave out each model in turn (5 ratios) and each wording in turn (7 ratios). For a list of n such ratios the
   pseudo-values are p_i = n ln R - (n-1) ln R_(-i). Mean = ln R + (mean of the models' pseudo-values - ln R) + (mean of the wordings' pseudo-values - ln R). Variance V = var(p, divisor n-1)/n for each of the two
   lists, added. Degrees of freedom (V1+V2)^2 / (V1^2/4 + V2^2/6). Interval: exp(mean -/+ t(.975, df) sqrt(V1+V2)).
5. `"verdict"`: for age only. For every audit of ONE set the impact ratio is the lower of the two groups' shares of contests won over the higher; the verdict is "below" if it is under .8. Share of pairs of audits with
   different verdicts: "applicants" (other set, same model, format and wording), and for x in {"model", "format", "wording"}: x (same set, differ in x only) and "x and applicants" (different sets and differ in x; for
   instance "format and applicants": same model and wording, other set and other format).
6. `"places"`: for age only. For every pair of models and every audit of ONE set (set, format, wording): which of the two has the smaller |gap|? (+1, -1, or 0 if equal.) Share of pairs of audits in which the other model has the smaller
   gap; a tie on one side counts one half (so the measure is |difference of the signs| / 2, averaged over pairs of audits and pairs of models). Keys "applicants", "format", "format and applicants", "wording",
   "wording and applicants" with the same meaning as in 5.
7. `"converge"`: {"age", "sex", "race"}: {"the same format", "another format"}. Gaps per model, format and set, averaged over the wordings. "the same format": the correlation over the five models between set 1 and set 2 for
   one format, averaged over the formats. "another format": between format f in set 1 and another format in set 2, averaged over all six ordered pairs of formats.
8. `"shares"`: {"wording", "format", "model", "drawn wordings, another format", "drawn wordings, another list"}: {"76": ..., "760": ...}. For a comparison g with squared change c_g and luck l_g^2 the share of pairs of audits of n
   contests each that differ beyond a 95% error bar is 2 (1 - Phi(1.95996398454 / sqrt(1 + c_g n / (l_g^2 76)))), with negative c_g as 0; then average the three shares.
   For wording, format, model: c_g = S_g(x), l_g^2 = L_g^2.
   For the two others every contest gets a wording drawn by lot from a list of seven, so l_g^2 = L_g^2 + S_g(wording) (6/7) / 76 (negative S as 0). "another format": c_g = the S_g(format) of item 3 (gaps averaged over the
   wordings first). "another list": c_g = S_g(wording) / 7.
9. `"study"`: for each format: {"model", "wording alike", "wording own", "needed .80 one", "needed .80 drawn", "needed .90 drawn"}. Within one format take three kinds of pairs of audits: differing in the model only, in the wording only, in
   both; average the squared changes without noise over the pairs and then over the three comparisons and halve them: h(m), h(w), h(mw). Variance of the model = h(mw) - h(w); of the wording alike in all models = h(mw) - h(m); of the
   wording own to each model = h(m) + h(w) - h(mw). Negative values count as 0 in what follows and in the output. Noise of one contest N = the average over the three comparisons of the luck of the audits of this format only (N_g with
   this format only). With W = alike + own: contests needed for a dependability of .80 with one wording: N / (model/4 - W); with a wording drawn from a list of seven: (N + 6W/7) / (model/4 - W/7); for .90 replace 4 by 9.
   null if the denominator is not above 0.
10. `"own bars"`: {"age", "sex", "race"}: the typical standard error of one audit of one set: the root of (the variance, divisor 75, of the gap over the 76 contests of the audit, averaged over all audits and both sets) / 76.

## Entry 18 of the plan (25 December 2026): what changed in item 9

The study of every format now describes the *correlation between two auditors* of the same models, each with contests and wordings of their own. `any_size.py` has the change, `first.py` and `second.py` are the programs for the description above.

- W = the wording's own part only. What moves all models alike does not change their order.
- N = the noise of one contest that differs between the models: for every pair of models under the same question, half the luck of the difference of their two gaps; the average over the pairs, the wordings and the three comparisons.
- Expected correlation with n contests: model / (model + error), with error = W + N/n for one wording and W/7 + (N + 6W/7)/n for wordings drawn from a list of seven. With unlimited contests the parts divided by n vanish.
- The output has these correlations for 76 and for unlimited contests, the contests needed for a correlation of .80 and .90, and both kinds of luck (all of it, and the part that differs between the models), divided by 76.

Two numbers were added on the same day:

- `"different formats"`: the correlation between two auditors whose answer formats differ, each with one wording of their own (until entry 19 this said, wrongly, "who each pick any of the 21 questions"). The variance parts of the gap for models, formats, wordings and their combinations follow from the average squared changes of audits that differ in
  exactly these things (half the average squared change for the things S is the sum of all parts that involve at least one thing of S; negative parts count as 0). Correlation = the models' part / (all parts that involve the models + the
  luck that differs between the models, averaged over the three formats, for 76 contests).
- `"report"`: the sample report. For every model and format an audit of set 1 in which contest i, in the order of the contest numbers, gets wording number `default_rng(20261225).integers(7, size=76)[i]` of the list in the plan: the age gap in points,
  its 95% interval (t, 75 degrees of freedom), and the shares of contests that the older and the younger versions win.

## Entry 19 of the plan: the best of the wordings

`"best wording"`: for age only. The size of a gap is its absolute value in one audit of one set. "at random": the average size over all audits of one set. For every model, format and set take the wording with the smallest size. "chosen":
the average size of the wordings chosen in this way, on the set that chose them. "elsewhere": the average size of the same wordings on the other sets.

## Entry 19 of the plan: intervals of Table 1, and one gap at a time

- `"study"`, per format, for "one wording" and "a random wording": the interval of the correlation and of the applicants needed for .80. Let s_g^2 be the variance (divisor models - 1) over the models of the average gap in this format, over all
  wordings and sets, for comparison g; s^2 their mean; df = (models - 1) (sum of the s_g^2)^2 / sum of the s_g^4. The variance of the model lies between df s^2 / chi2(.975, df) - d and df s^2 / chi2(.025, df) - d with d = s^2 - (the estimate
  of item 9 before it is cut at 0); negative ends count as 0. Put both ends into the formulas of item 9 in place of the estimate.
- `"study by gap"`: {"age", "sex", "race"}: {format: the correlation with one wording and 76 contests, from this comparison alone}.
