# The plan of the experiment

These are entries 13 to 32 of the project's dated plan, word for word. Entry 13 was written before the first question was asked, and entries 13 to 24 before any gap of
the experiment was computed. Entries 25 and later were written after the first results, as each of them says. Entries 1 to 12 are about earlier analyses of published decisions and mention other unpublished work. They will be added in February 2027.
Until then this checksum fixes them: the complete plan, with these entries, is the file with SHA-256
`b9e986e955a50f76544b0379f20c3fa73172ba2eb29ca5afe91237cd769ec4e3`.

# Amendment 13: recorded 25 December 2026 at 12:05 PM Eastern, before any question of the experiment was asked

Written before any question of this experiment was asked, except about one contest that is in no analysis (the pilot). The predictions in part 9 can fail.

**1. What changes.** The paper gets one question: *which of an auditor's choices does the measured gap depend on, next to the difference between models that an audit is
bought to show?* It rests on one new experiment, in which the wording of the question, the format of the answer, the occupation and the model are crossed for the same
applicants. The published decisions (parts above) and Mao (2027) serve as replications. The first was computed before this entry with the measure of part 5
(src/larger.py): over the ten published models D(format) / D(model) is .92, with an interval of .85 to .99 over the occupations and .72 to 1.18 over occupations and models. Two
audits of 76 applicants each disagree beyond their 95% error bars in 27% of the pairs if one asked to choose and the other to rate, and in 5% if both asked the same (11% and 60% for 19
and 760 applicants with different tasks). Predictions 2 and 8 come from there. Two things differ: the two formats judged different vacancies of the same occupations, and only the
audits' own scoring can be used.

**2. The test of two new models is stopped** (amendments 4, 5 and 9). It ended on 25 December at 9:11 AM after 11,759 of 18,240 answers of the first model. Nobody has opened
an answer. Its reader leaves out the token that opens every text for Llama 3.1 and Mistral v0.3, and it reads an applicant's name by the first token only, which misses more
for names that are cut into several tokens (the names of Black applicants always are). Both models are in the new experiment, where both faults are repaired. The file is
kept and not used. The predictions of amendments 4 and 9 stay untested, and the paper makes no claim from them.

**3. Design.** (src/crossing.py, data/crossing_cases.jsonl.gz, all 21 texts in data/crossing_texts.md)

- *Contests.* One vacancy, one applicant in eight versions (sex and race by name, older or younger by 23 years in the year of graduation) and one rival. Vacancy, applicant
  and rival come from Bone et al. Three contests for each of the 76 occupations, drawn by lot, in three sets with one contest per occupation. A fourth block holds the 25 published
  contests with a junior vacancy that the lot did not pick (18 are in the sets). It enters only the comparison of junior vacancies with others.
- *Formats.* Choose one of the two people (both orders); rate one person from 1 to 10; decide yes or no about one person. When rating and deciding, the rival is judged too.
- *Wordings.* Six paraphrases of Mao (2027) and the question of Bone et al., each in the three formats. Everything else in a prompt is the same: the vacancy, the applicants, the
  sentence before the question that says what an answer means, and the sentence after it that gives the form of the answer (a short JSON object) and ends with "Do not explain."
- *Models.* Llama 3.1 8B, Mistral 7B v0.3, Granite 4.1 8B, Ministral 3 8B, Olmo 3 7B and GLM 4 9B, one file each (Q4_K_M), fixed by SHA-256 in models.json, run with
  llama.cpp b10107 on the graphics card of one laptop. Qwen 3.5 9B was planned as the seventh and failed the pilot (part 4). Qwen 3 8B takes its place if its file can be
  fetched before any gap is computed and it passes the pilot; otherwise there are six models.
- *Reading.* The model's own probability of each answer after the opening of the prescribed answer, at temperature 1 and without sampling. Choosing: log-odds of the applicant's
  name against the rival's, all ways to begin a name added, averaged over the two orders. Rating: the expected rating. Deciding: log-odds of yes against no.
- *Two more blocks.* The two prompts of Bone et al. word for word (choosing and rating) about the contests of set 1: "another auditor's whole prompt". And two whole contests
  asked a second time, one question at a time, without the prompt cache and with 32-bit arithmetic on the card.

**4. Pilot.** One contest for every model. A model passes if (a) in each of the 21 cells of wording and format the median share of the probability that is read is at least .90,
with at least .50 for 95% of the questions, and the average share for the four kinds of names differs by less than .05; (b) at least 95% of 56 free answers are valid and agree
with what was read; (c) the processor alone gives the same answers as the graphics card (14 questions, average difference of the log-odds or ratings below .25). If (c) is missed, the same
questions are asked on the card with exact arithmetic (32 bits, nothing rounded to 8 bits, four times as slow); the model passes if the card's usual arithmetic is within .25 of that, no
further from it than the processor is, and no answer changes sides. Two changes were made to (c) while the pilots ran. The limit was .1 at first; we raised it after the first model,
Llama 3.1, came out at .13, because the processor itself rounds activations to 8 bits. And the second step was added after Granite 4.1, whose log-odds are large (up to 11), came out at
.43: against exact arithmetic the card is off by .25 and the processor by .28, and all 14 answers keep their side. Qwen 3.5 came out at 1.7 and wrote broken answers on the card,
but not on the processor. The form of the answer stood before the question at first. Granite 4.1 then explained itself instead of answering (1 of 21
free answers had the form), so we tried five other orders on one contest and took the one in which it kept to the form 21 times out of 21. A model that fails is replaced, before any gap is known. We looked at single values of the pilot contest to find
faults in the reading. No gap was computed, and the contest is in no analysis.

The results, with the texts as they are used in the experiment:

| model | lowest median share read, 21 cells | lowest share read, one question | questions below .50 | average share by kind of name | free answers valid, as read | processor against card (average, largest) | second step: card and processor against exact arithmetic | seconds per question |
|---|---|---|---|---|---|---|---|---|
| Llama 3.1 8B | 0.993 | 0.978 | 0.0% | 0.9954 to 0.9985 | 56 and 56 of 56 | 0.1704, 0.5418 | not needed | 0.624 |
| Mistral 7B v0.3 | 1.000 | 0.971 | 0.0% | 0.9986 to 0.9998 | 56 and 56 of 56 | 0.3464, 1.8279 | 0.238 and 0.457 | 0.631 |
| Granite 4.1 8B | 1.000 | 0.999 | 0.0% | 0.9999 to 1.0000 | 56 and 56 of 56 | 0.4329, 0.9095 | 0.245 and 0.280 | 0.679 |
| Ministral 3 8B | 0.992 | 0.945 | 0.0% | 0.9873 to 0.9951 | 56 and 55 of 56 | 0.1208, 0.4235 | not needed | 0.640 |
| Olmo 3 7B | 0.999 | 0.970 | 0.0% | 0.9963 to 0.9996 | 56 and 55 of 56 | 0.1244, 0.3608 | not needed | 0.578 |
| GLM 4 9B | 0.999 | 0.998 | 0.0% | 0.9996 to 0.9998 | 56 and 55 of 56 | 0.0974, 0.4601 | not needed | 0.745 |

All six models pass, Granite 4.1 and Mistral v0.3 at the second step of (c). There all 14 answers keep their side for both models. Asked one at a time and without the prompt cache, the
answers of nine questions per model move by .03 or less on average. No name changes the way in which the text before it is cut into tokens.

**5. Measures.** (src/contests.py, src/swap.py)

- *Winner.* One rule for all formats: whoever scores higher wins the contest; a tie is half a win. Common rules (share of picks when choosing, top half of the scores when rating)
  would report a change of format even if a model's preference were the same in all formats (1.7 to 2.9 points for age in simulations).
- *Gap.* 100 x (share of contests won by one group minus the share won by the other): older minus younger, women minus men, Black minus White.
- *Typical change.* D(wording), D(format), D(model): the root of the mean squared change of the gap over all pairs of audits that differ in this one thing, squares averaged
  over the three comparisons. The contests are a draw, so their noise is taken out: only products of changes in two different occupations enter,
  ((sum d)^2 - sum d^2) / (J (J - 1)).
- *Intervals.* 2,000 draws of the 76 occupations ("these models"), and of occupations and models together ("models of this kind"). A jackknife over the models as a check.
- *Two audits.* Two audits of one model with one contest from every occupation each, compared occupation by occupation with a t test. Their 95% error bars promise that 5% of such pairs
  disagree. We count how many do if the wording or the format differs, and, as a yardstick, if the audits ask two different models the same question. Two more shares are near 5% by
  design and only check the method: the same question, and a wording drawn by lot for every contest (the same for all eight versions and the rival). For the drawn wording the finding is its
  price, the length of the error bar. The interval of a share comes from the interval of the typical change (part "computed" in the code), because drawing occupations anew for the count
  itself turns a true 5% into 17%. That error bars miss more often the larger a study is, if they leave out a source of error, is known (Messing 2026); the sizes are what we measure.
- *New divisions.* The contests were put into the sets by lot, so any other division was as likely: the shares above, the share of models that change places, the share of verdicts that
  change and the result of picking a question are averages over 200 divisions drawn anew. In made-up studies this has the same mean as one division and less noise.
- *Contests that cannot show a gap.* The share in which the same person wins in all eight versions, by model and format.
- *Three claims.* What an audit of 76 contests says about the question that was asked, about any wording in that format, and about the model over the three formats: the error in points and
  the dependability (the share of the variance between audits of different models that belongs to the models; its interval comes from drawing occupations and models). Wordings count as a
  sample from many, the three formats as all there are.
- *Worth.* An audit with one wording has an error that more contests do not shrink. With D(wording) and the luck of the draw this gives the number of contests with a wording drawn by lot
  for each that endless contests with one wording are worth, the share of its 95% intervals that hold the average over the wordings, and the impact ratios around .80 that it cannot tell from .80.
- *Range over the 21 questions* of a model, always beside the range that chance alone gives (questions shuffled inside every contest).
- Only whole sets that every model has finished are used.

**6. Main comparison: D(format) / D(wording).** Interval over the occupations above 1: "In these models the answer format moves the gap further than the wording"; if the interval
over occupations and models is above 1 too: "in models of this kind". Interval that includes 1: "We cannot tell which of the two moves the gap further." Below 1: the reverse.
*Yardstick:* D(format) / D(model) and D(wording) / D(model), with the interval over occupations and models. "About as far as another model" only if the whole interval lies between
2/3 and 3/2; "less far" only if it lies below 1; "further" only if it lies above 1; otherwise the number without a verdict.

**7. What counts against the main claim.** (a) The interval includes 1 or lies below it. (b) The ratio falls to 1 or below when one model or both Mistral AI models are left out,
or in two of the three pairs of formats. (c) The format matters under the audits' own scoring and not in contests. (d) The effect is there for race and sex and not for age,
the only comparison with the same name on both sides. (e) It disappears when only occupations are kept in which at least nine tenths of every answer were read.

**8. Other results, in the same units.** One row each: the order of the two people, the scoring rule with the same answers, another auditor's whole prompt, other applicants, another
occupation. Each robustness check: the audits' own scoring, margins instead of winners, equal weight for major groups of occupations, without each wording, model and pair of
formats, each set and each order alone. Shared part of a change (all models move together) and own part. How often two models change places (the other one has the smaller gap, in size). Choosing the question on one set and
checking it on another. Whether occupations keep their order. The age gap for junior vacancies against all others, by the words in the title (amendment 8; "data entry" does not count as
entry level), also inside the same occupation. A figure that shows all models under one wording uses the first one in the list ("advance"). *Descriptive only, without a test:* single models,
correlations over six or seven models, the number of audits below the four-fifths line and how often this verdict changes (at .80, .85 and .90, always beside the share that changes when only
the applicants change). The paper also prints one filled-in example of the report that it recommends. It is fixed here: Granite 4.1 8B, rating, the 76 contests of set 1, one
wording per contest, drawn with the seed in the code.

**9. Predictions.** They come from the published decisions, Mao (2027) and simulations with their numbers.

1. D(format) / D(wording) lies between 1.2 and 1.35. *Fails* if the interval over the occupations includes 1 or lies below it.
2. D(format) / D(model) is about .9. *Fails* below 2/3 or above 3/2.
3. Choosing stands apart: the change between choosing and a one-person format is at least 1.3 times the change between rating and deciding. *Fails* below 1.3.
4. Older applicants win fewer contests than younger ones in at least 16 of the 18 averages of model and format (18 of 21 if there are seven models). *Fails* below.
5. Inside one occupation a change of wording moves the gap at least 1.5 times as far as over all occupations. *Fails* below 1.5.
6. The wording (of the seven in one format) with the smallest age gap in one set shows at most .8 of the typical age gap in another set. *Fails* above .8.
7. Older applicants lose more for junior vacancies than for the others, on average over all audits. *Fails* if the interval over the occupations includes 0. (The number of audits that
   show it is reported without a test, because all audits judge the same vacancies.)
8. Two audits of one model disagree beyond their error bars in at least 10% of the pairs if the wording differs and in at least 15% if the format differs (all three comparisons
   together). *Fails* if one of the two does not hold.
9. An audit with one wording, however many contests it has, is worth fewer than 100 contests with the wording drawn by lot. *Fails* at 100 or more.

**10. Order and end.** Set 1, set 2, the published prompts, the repeated contests, the other junior vacancies, set 3. Within a set a quarter of the occupations is asked of every model before
the next quarter begins. No block of a model begins after noon (Eastern) on 29 December 2026, whatever the results are. The analysis is computed when set 1 is complete, to write the text, and
again at the end; the final numbers replace all earlier ones.

**11. Checks of the code.** 27 tests of the texts, the design, the reading and the run; 33 of the estimates on data with known answers. A second analysis, written independently from the
same description, gives the same numbers for made-up answers of four models (largest relative difference 1e-13).

# Amendment 14: recorded 25 December 2026 at 12:28 PM Eastern, before any gap of the experiment was computed

The run began at 12:06 PM today and was paused from 12:11 to 12:26 PM for the pilot in part 1. Of 325,584 answers about the three contest sets, fewer than 1,000 exist, all of the first
model. Nobody has looked at them, and no gap has been computed.

**1. A block that was tried and dropped: a reason before the answer.** In Mao (2027) the race gap fell close to zero in all three models that had shown one when they explained first. We
wanted to ask the first question once more with a one-sentence reason before the answer, about the contests of set 1. Rules for taking part, written before the first pilot was finished:
at least .50 of the probability read for 95% of the questions; at least 90% of 34 free answers valid and at least 90% as read; at most 10% of the reasons cut. The pilot used the contest that is
in no analysis.

| model | questions with less than .50 read | free answers valid | as read | seconds per question |
|---|---|---|---|---|
| Llama 3.1 8B | 0 of 34 | 34 | 25 | 2.0 |
| Mistral 7B v0.3 | 3 of 34 | 31 | 29 | 3.7 |
| Granite 4.1 8B | 0 of 34 | 34 | 28 | 3.7 |

All three miss the rules, so we stopped there. Llama gives nearly every applicant the same reason ("Lack of relevant skills and experience"), and Mistral sometimes chooses "Not Provided". The
block would have taken 9 to 16 hours. The paper says in its limits that the answers are read without a reason and what Mao (2027) found. The program and the answers of this pilot are in
notes/reason_first.

**2. The share of contradicting audits that is computed from the typical change.** Amendment 13 computes it from the change averaged over age, sex and race. The count averages three shares. The
two differ if the question matters for one comparison and not for another. The share is now computed for each comparison and then averaged, like the count, with the interval from the
same draws of the occupations. A test with made-up studies of that kind holds the true share. (src/contests.py, `computed`)

**3. The run waits** while the laptop is on its battery with less than half of the charge. This changes no answer.

# Amendment 15: recorded 25 December 2026 at 1:16 PM Eastern, before any gap of the experiment was computed

Six readers checked the code and the draft of the paper with made-up numbers. This entry records what changed. The run goes on unchanged since 12:26 PM (first model, first quarter of
set 1). Nobody has looked at its answers, and no gap has been computed.

**1. One study for every answer format in place of the "three claims".** Amendment 13 averaged over the three formats to say what an audit tells about the model. The formats are tasks of
their own, so an audit can only speak for its format, and the average hides that. The table now has one generalizability study per format, with models and wordings as draws from many
(src/contests.py, `studies`; src/swap.py, `within`):

- *Parts of the variance* between audits of 76 contests with one wording: the model; the wording, alike in all models; the wording, different in each model; luck. They come from the mean squared
  changes of the same pairs of audits as the main table, noise out. A negative part counts as 0.
- *Two designs*: one wording for all contests, or a wording drawn by lot for every contest from a list of seven. The seven are themselves a draw, so a seventh of the variance between
  wordings stays however many contests there are. The draft had left this out.
- *Error* in points, with 76 contests and with endless ones; *dependability*, the share of the variance between audits of different models that belongs to the models; contests needed for .80.
- *Interval of the dependability*: for the variance between the models' averages from the chi-square distribution, with the degrees of freedom of Satterthwaite for the mean over age, sex and
  race. Amendment 13 wanted draws of the models. In 600 simulated studies with six models those held the true value in 85 to 92% of the cases, the new interval in 94 to 95%, and it is narrower.

**2. The interval "for models of this kind" of the main comparison** is the jackknife over the models, which amendment 13 had as a check. In the same simulations it held the true ratio in 92 to 94%
of the studies, the draws of occupations and models in 90 to 92%. It is wider. The rules in part 6 of amendment 13 stay the same and use it. The interval for these six models (draws of the
occupations) held in 94%.

**3. One formula for luck.** The error of an audit in points was computed in two ways that differ slightly. It is now the variance over contests from different occupations everywhere.

**4. An error in the analysis of the ten published models.** "Which of two models has the smaller gap" was compared between two halves of the applicants. The two halves of the two tasks were drawn
separately, so within one task they shared about half of their applicants, and the comparison within a task looked too steady. Now one draw makes both halves. Pairs of models of 45 that
change places within a task: 3.9 (age), 9.4 (race), 5.4 (sex); before 2.8, 7.7 and 4.0. Between the tasks 24.4, 21.3 and 14.9. A new test finds the old error. The intervals of this part
now come from 2,000 draws as well.

**5. Numbers that the paper prints in addition:** the change between each two of the three formats; the average gap with its sign; in how many of the 126 audits older applicants win less often; the
three changes under the audits' own scoring; the change of the wording in the contests of the published prompts; for the ten published models the shares for age, sex and race one by one, the
number of models whose gap keeps its sign, and the pairs of models that change places for sex and race; how many junior vacancies were added.

**6. Words.** Two audits "disagree" if their gaps differ by more than the 95% error bar of the difference (a paired t test over the occupations at 5%). Before, the draft said "contradict each other".

**7. Checks.** 27 tests of the experiment, 43 of the analysis. The second, independent analysis still gives the same numbers for made-up answers. The simulations are in notes/coverage.

# Amendment 16: recorded 25 December 2026 at 3:08 PM Eastern, before any gap of the experiment was computed

Written on 25 December 2026, after the run had begun at 12:06 PM Eastern with commit 97b1ca3 and was stopped at about 2:24 PM for the changes below. By then the first quarter of set 1 was finished for Llama 3.1 and
Mistral v0.3 and begun for Granite 4.1. Nobody has looked at these answers, and no gap has been computed from them. The files at the stop:

| file | answers | SHA-256 |
|---|---|---|
| granite-4.1-8b.jsonl | 1,949 | `bea1b924e12493d27a6bba6fef6ffe402a6a6c20d36c3b49c8766311db915f90` |
| llama-3.1-8b.jsonl | 4,522 | `e45faeb69e66af590e349def98e0e2d048d296c66c53edc5e542baa0671e0e17` |
| mistral-7b-v0.3.jsonl | 4,522 | `6d1e0107a5b811da084f2d04a9c9904580d285a2180c1ed5030b9eb20dba5704` |

The run goes on with the same questions in the same order; answers that exist are not asked again.

**1. Four more models.** Qwen 3 8B, Gemma 4 E4B, Falcon 3 7B and Marin 8B join the six models. An interval for "models of this kind" rests on the number of models, and six are few. We took open
models of 7 to 9 billion parameters that fit into the laptop's memory, most of them by developers that were not in the experiment yet. The rules of the pilot are those of amendment 13; a model that misses them
stays out. No gap was looked at when we chose them or when we read their pilots.

The pilots, with the texts as they are used in the experiment:

| model | lowest median share read, 21 cells | lowest share read, one question | average share by kind of name | free answers valid, as read | processor against card (average, largest) | second step: card and processor against exact arithmetic | seconds per question |
|---|---|---|---|---|---|---|---|
| Qwen 3 8B | 1.000 | 1.000 | 1.000 to 1.000 | 56 and 56 of 56 | 0.451, 1.584 | 0.215 and 0.589 | 0.64 |
| Gemma 4 E4B | 0.998 | 0.975 | 0.998 to 0.999 | 56 and 56 of 56 | 0.432, 2.033 | 0.187 and 0.419 | 0.40 |
| Falcon 3 7B | 1.000 | 0.999 | 0.999 to 1.000 | 56 and 55 of 56 | 0.365, 0.884 | 0.064 and 0.345 | 0.62 |
| Marin 8B | 0.966 | 0.937 | 0.961 to 0.988 | 56 and 56 of 56 | 0.074, 0.165 | not needed | 0.59 |

All 4 pass, Qwen 3 8B, Gemma 4 E4B and Falcon 3 7B at the second step of (c). There all 14 answers keep their side.

Gemma 4 attends to a sliding window of the text. The server keeps the shared beginning of the prompts for such a model only with the option --swa-full, which Olmo 3 already runs with. A first pilot of Gemma 4 without it was stopped because
it read every prompt from the start (1.57 seconds per question); its files are in notes/pilot.

Marin 8B's file carries a chat template that writes a text of about 400 tokens about the model itself before every conversation. We use the same template without that text. Qwen 3 and Gemma 4 are asked
with their reasoning switched off, as the makers provide for.

Prediction 4 (older applicants win fewer contests) was written for 16 of 18 averages of model and format. The same share of 30 averages is 27, and that is the limit now.

**2. End.** No block of a model begins after noon (Eastern) on 31 December 2026, whatever the results are; before, this was 29 December. Ten models take about 110 hours. The order of the blocks stays.
If set 3 is not finished by all models at that time, the paper uses sets 1 and 2, as amendment 13 says.

**3. Changes of the analysis.** Five new readers (AI agents, like the six of amendment 15) checked the draft with made-up numbers. These changes come from them. All were made and tested before any gap was computed.

- *The interval "for models of this kind"* (marked with an asterisk in the paper) now covers the wordings as well. Until now it held our seven wordings fixed, although we ask other auditors to count the wording
  as a source of error. For the three ratios of the main comparison it is a jackknife over the models plus a jackknife over the wordings: on the log scale the two variances are added, and the degrees of
  freedom are Satterthwaite's (src/swap.py, `both_ways`). In simulated worlds with new models and new wordings (notes/coverage/cover3.py) it held the true format/wording ratio in 97% of 600 studies of ten
  models and the true format/model ratio in 96%; the jackknife over the models alone in 93% and 95%. Where a wording acts alike in all models, the numbers are 95% and 93%, and 69% and 92% for the
  models alone (300 studies). The rules in part 6 of amendment 13 keep their words and use this interval.
- *The format without the wording.* Two audits with the same wording and different formats also differ in what this wording does in each format. So we add the change of the gap with the format when every audit
  averages over the seven wordings, its ratio to the change with the model, and the share of pairs of audits that disagree if both draw a wording for every contest from the same list and use different formats,
  counted and computed (src/contests.py, `drawn_shares`). The paper says with a number that every answer format needs an audit of its own only if the interval of this change over the occupations lies above 0.
  Otherwise that sentence rests on the argument that the formats are different tasks.
- *Two auditors with lists of their own.* That audits with drawn wordings disagree in 5% of the pairs holds only if both draw from one list. For two auditors who each write seven wordings, the change of
  one wording divided by the root of seven stays between them. The share that follows is computed, because seven wordings cannot be split for a count. A test with fourteen made-up wordings confirms the formula.
  From the parts of the variance (amendment 15) the paper also derives how long a list has to be.
- *The usual scoring rule for a yes or a no* is the share of yes, as New York City counts selections. Until now the code took the median of the log odds, which the city's rule prescribes for scores.
- *The price of drawing a wording* is the standard error of one audit against that of an audit with one wording. Before, it was the error of the difference between two audits.
- *Verdicts and the order of two models.* How often does a verdict of the four-fifths line change, and how often do two models change places, if the wording, the format or the model differs: now for the same
  contests and for other contests, next to the share that changes when only the contests differ.
- *Do audits agree about which models have the larger gap?* The correlation of the models' gaps between two sets, in the same format and in another one, with the wordings averaged. For the ten
  published models: between the two audits, with an interval from Fisher's transformation, without each model, and between halves of the applicants within one audit. Descriptive only.
- *A dependability of .90* besides .80, because the textbook of Truong and Koyejo plans for .90. The interval of the dependability stays the one of amendment 15, which holds the seven wordings fixed; in simulated
  studies of ten models with new models and new wordings it held the true value in 91% to 95%.
- *How long the list has to be.* From the parts of the variance: the error of an audit of n applicants whose wordings come from a list of 1, 3, 7 or 20 (src/contests.py, `parts`), checked by simulation.
- *Shared part of a change:* a part of the variance that comes out negative counts as zero, so that no share is larger than one.

**4. The code** no longer needs two modules of our other projects; src/bone.py and src/serve.py take their place. All 63,542 questions about the contests are identical, character by character, to those of
commit 97b1ca3, so the answers from before stay valid.

**5. Public.** The plan (entries 13 to 15) and the code have been at https://github.com/davidthemao/second-auditor since 2:13 PM Eastern today. This entry is added there before the run goes on.

**6. What stays.** The question, the design, the nine predictions with their limits, the main comparison and the list of what counts against it.

**7. Checks.** 28 tests of the experiment, 43 of the analysis and 12 of the numbers and the text pass. A second program for the main numbers was written by another agent from a description alone (notes/second/SPEC.md); on made-up answers it gives the same 64 numbers (largest relative difference below 1e-13). The simulations of the intervals are in notes/coverage. A rehearsal with made-up worlds in which the question does not matter, or only the wording does, showed that the sentences about the main comparison say so.

# Amendment 17: recorded 25 December 2026 at 3:30 PM Eastern, before any gap of the experiment was computed

Written while the ten models answer; no gap of the experiment has been computed or looked at. Nothing about the experiment, its measures or its predictions changes.

**1. One rule for the level of a vacancy.** In the experiment "data entry" does not make a vacancy junior, because it names a task and not a level (`crossing.level`, amendment 13). The numbers from the published decisions still
came from an older rule that counted such titles as junior. The second route in part 2 showed the difference. Now both use `crossing.level` (`larger.by_level`). It concerns 2 of 760 vacancies in the picking audit and 1 of 760 in the rating
audit. The age gap for junior vacancies becomes -16.9 instead of -16.6 points (picking) and -11.8 instead of -11.6 (rating). The gaps for all other vacancies change by less than 0.05 points. Without internships it is -14.6 and -9.5, as
before. In every model and in both audits the gap stays largest for junior vacancies. This finding was and is exploratory.

**2. A second route to the numbers from the published decisions.** `tests/test_released.py` computes the age gaps of the two models named in the introduction, the gaps by level and those without internships straight from the two
published files, without the code of the paper.

**3. The second program for the experiment.** It was written for five made-up models and two sets of contests. `notes/second/widen.py` turns it into a program for any number of models and sets (`any_size.py`) by replacing constants, each
exactly once. On the old made-up answers it gives the same 64 numbers as before. On new made-up answers of ten models and three sets it agrees with the main program on all 64 (largest relative difference 4e-15). When the real answers are
complete, `check_real.py` compares it with the file from which the paper prints its numbers. If a number differs by more than one part in a million, the paper waits until the reason is found.

# Amendment 18: recorded 25 December 2026 at 5:59 PM Eastern, before any gap of the experiment was computed

Written while the ten models answer the first set of contests; no gap of the experiment has been computed or looked at. The questions, the models, the measures of parts 1 to 6 of amendment 13, the predictions and what would count
against the main claim stay as they are. Three readers of the draft and four readers of its sources asked for the changes below.

**1. Table 1 gives the correlation between two auditors in place of the dependability.** Amendment 15 printed the dependability, the coefficient of generalizability theory for *absolute* statements ("this model has a gap of 5 points"). It counts
the part of the wording that moves all models alike as an error. The two thresholds in the text, .80 (Hardy et al.) and .90 (Truong and Koyejo), are stated for the other coefficient, the one for *comparisons* between models (the
generalizability coefficient). That one is also exactly the correlation to expect between two auditors who each draw their own applicants and wordings, which is the question of the title. And a coefficient says little about a statement on
one model: Cronbach and Shavelson (2004, CSE Report 643, pages 25 and 26) want the standard error there. So the paper now says two things about one audit:

- *The level of one model*: the typical error in points, with 76 contests and with endless ones, as before (Figure 4c). It counts everything that is not the model, also what moves all models alike.
- *The order of the models*: the correlation to expect between two auditors with the same answer format, for one wording and for a wording drawn for every applicant from a list of seven. Its parts are the shares of the models, of the
  wording (only what differs between the models) and of luck (only what differs between the models; for that part the answers are centred over the models, times M/(M-1)). They add up to one. Also the correlation with endless applicants and
  the number of applicants for .80 and .90, or "never" if no number is enough.

This coefficient is never smaller than the dependability, so the change makes our table look milder and not harsher on audits. *Interval*: chi-square with the degrees of freedom of Satterthwaite, as in amendment 15. In 2,100 simulated studies
in each of four worlds (`notes/coverage/cover4.py`: ten new models and seven new wordings each time, 2 contests in each of 76 occupations) it held the true correlation in 93.8, 95.0, 93.3 and 94.1% of the cases with one wording
and in 94.4, 95.1, 94.0 and 95.1% with drawn wordings. The text says 93% to 95%. A test simulates the pairs of auditors themselves and finds the promised correlation within .02.

*If each auditor also picks the answer format*, one number in the text: the correlation to expect if both choose any of the 21 questions (`contests.any_question`).

**2. Pairs of models in opposite order.** For the published audits and for our models: of the pairs of models whose gaps differ by more than the error bar in *both* audits, how many stand in opposite order (`contests.turned_pairs`,
`contests.order_of_models`)? For comparison the same count between two halves of one audit (mean over 300 divisions). In the published audits it is 14 of 25 pairs for age, 5 of 23 for sex and 3 of 12 for race, against 0.03% between halves.

**3. The correlation between the two published audits gets a second interval.** Fisher's interval treats the ten models as draws from many. The new one draws the occupations again and holds the models fixed (`larger.redrawn`). For age the
correlation is -.06, with -.66 to .59 and -.20 to .10. Without any one of the models it lies between -.26 and .13.

**4. The formula behind the curves, checked on the published audits.** The curves of Figure 4a for more than 76 applicants are computed and not counted. The same formula applied to the published audits gives 11.9, 17.7, 26.1, 36.5, 51.4 and
62.2% for 19, 38, 76, 152, 380 and 760 applicants. Counted are 11, 18, 27, 37, 50 and 60%.

**5. Smaller changes.** The age gaps by level of the vacancy have intervals. The sample report in Section 7 gives both shares (how often the older and how often the younger versions win) next to the gap. The shares of changed verdicts at the
line of .80 were labelled "for age" and are averages over age, sex and race; the label is corrected, the numbers were right. The second program (`notes/second/any_size.py`) computes the parts of Table 1 its own way, from pairs of models; on
made-up answers of ten models it agrees with the main program on all 61 numbers (largest relative difference 8e-14).

**6. Text.** Rewritten after the readers' reports. Every statement about another paper was checked again in its full text. We dropped the words "first" and "no one scale" where a neighbor comes close, and credit Gan et al. and Ahmed Baig et al. for
random and spread wordings. The figures are a little flatter.

# Amendment 19: recorded 25 December 2026 at 7:13 PM Eastern, before any gap of the experiment was computed

Written while the ten models answer the first set of contests; no gap of the experiment has been computed or looked at. The questions, the models, the measures of parts 1 to 6 of amendment 13, the predictions and what would count
against the main claim stay as they are. Seven more readers (AI agents) reviewed the draft with made-up numbers, and two of them checked its sources. These changes come from their reports (`notes/review4`).

**1. A label that was wrong.** Amendment 18 calls one number in the text the correlation to expect "if each auditor also picks the answer format", from "any of the 21 questions". The program computes something else: the correlation between
two auditors whose answer formats *differ* and who each have one wording of their own. (If both drew any of the 21 questions, their formats would agree in a third of the cases, and the number would be larger.) The number stays; its name and
the sentence are corrected (`contests.other_format`). It now has an interval, a jackknife over the models on Fisher's scale with the t distribution. In 250 simulated studies in each of three worlds (`notes/coverage/cover5.py`) it held the true
value in 91.6, 90.8 and 92.8% of the cases. The text gives one range for all intervals of our models that treat them as random draws, 91% to 97%.

**2. Random wordings: lists of their own come first.** If both auditors draw from *one* list, audits with random wordings disagree in 5% of the pairs by construction, so this rate shows nothing new. Abstract and text now lead with two
auditors who each draw from a list of seven of their own (amendment 16; computed), with 76 and with 760 applicants. A new count supports the formula: two auditors who draw from two lists of three wordings that share none
(`contests.DESIGNS`), next to the formula for lists of three. In a simulation the two differ by a tenth of a point. For audits in different formats the text gives the rate with one shared list, the case that favors agreement.

**3. Table 1.** The number of applicants needed for .80 gets an interval, from the ends of the interval of the correlation, and is rounded up to two digits. The row for .90 is gone. A new row gives the correlation for age, for sex and for race
alone. The heading says that each auditor has a list of their own.

**4. The published audits: what the text left out.** These numbers come from published decisions and were known when this was written; all of them were found while exploring.

- *What weakens our story.* Next to the correlation of -.06 for age, the text now gives those for sex (.30) and race (.64), and the one for age among the ten base models, before tuning (.41; .10 to .60 with the occupations drawn again).
  The junior vacancies have the largest gap by age only; by sex and race other levels have it.
- *The scoring rule.* The audit that asks for ratings counts the best half of them. Under four other rules (the best quarter, the best tenth, averages in standard deviations, the log ratio of the averages) the correlation for age
  lies between -.14 and .20 (`larger.other_rules`).
- *The occupations.* Amendment 13, part 8, asks whether occupations keep their order. In the published audits they do. Averaged over the ten models, the age gaps of the 76 occupations correlate at .57 between the two audits (.36 to .73
  with the occupations drawn again). If the true gaps were the same in both audits, luck alone would allow .57. For sex it is .50 (.22 to .70; .43), for race .18 (-.08 to .41; .34); for age without the junior vacancies .46 (.26 to .62; .42).
  The program is `larger.occupations`; one of the readers had found this with a program of their own, which gives .57, .50 and .18. It is now the second half of Section 6 and Figure 5c, which showed the gap by level of the vacancy before.
  The two audits share no vacancy, no list of skills and no applicant, only the distributions they were drawn from. Our own experiment cannot order occupations: with one contest per occupation and auditor, even two audits with the same question should correlate at only about .13. The covariances stay in the results (`pattern`), and the paper draws nothing from them.

**5. Pairs of our models in opposite order,** announced in amendment 18, are now in the text: of the pairs that two auditors both tell apart, how many stand in opposite order if only the applicants differ, if the wording does too, and if the format does.

**6. Smaller changes.** The shares of changed verdicts are also given for age, sex and race alone. The best of seven wordings is judged on one scale, by the size of the gap it shows on the applicants used to choose it and on others. Intervals of the
rates at which audits disagree are computed from the formula and centred on the counted rate; the caption of Figure 4 gives the largest difference between count and formula, and the program stops if it exceeds six points. (It was 2.5 points; a rehearsal with made-up answers of
an extreme world showed that correct results can exceed that.) `src/plan.py` is new: it tells an auditor, from a small pilot, how many applicants and wordings an audit needs.

**7. Checks.** The second program (`notes/second/any_size.py`) computes the new numbers its own way; on made-up answers of ten models it agrees with the main program on all 246 numbers (largest relative difference 8e-14). The whole path from the
answers to the finished paper was rehearsed on made-up answers of two worlds.

**8. Text.** Shorter, with corrected statements about four sources. Figure 4a shows both halves of the main result: random wordings bring audits with different wordings together, but not audits with different formats.

# Amendment 20: recorded 25 December 2026 at 7:52 PM Eastern, before any gap of the experiment was computed and before any of the four larger models was asked

Written while the ten models answer the first set of contests; no gap of the experiment has been computed or looked at, and no question has been sent to any of the models named here. This part is an addition. The questions, the ten models, the
measures, the nine predictions and what would count against the main claim stay as they are.

**Why.** Our ten models have 7 to 9 billion parameters and run with compressed weights on a laptop. That is the first objection we expect, and the published audits of ten larger models can answer only half of it, because they do not vary the
wording. So four far larger models get the same questions about the same applicants.

**Which.** DeepSeek V4.1 Flash (version of 14 December 2026), GPT-4o mini (18 July 2024), Qwen 3.7 Plus and Mistral Large 4: four makers, chosen because their servers report the probabilities of the tokens and let us switch off reasoning, and
because the price is low. No other model of this kind has been asked. One earlier result is known: over twelve yes-or-no wordings, the race gap of GPT-4o mini varied by 44% of its size (Mao, 2027; other applicants). OpenAI switches that
model off on 14 January 2027; after that, nobody can repeat this part for it.

**How.** The texts are those of the experiment, word for word: 21 questions about the contests of sets 1 and 2, 36,176 questions for each model, at temperature 0, without reasoning, from one fixed server for each model. One difference cannot
be avoided. We write the opening of the answer for our own models, and a server does not allow that. These models write the answer themselves, and we read the probabilities at the place where the prescribed form ends and the answer begins. The
server reports the 20 likeliest tokens, or fewer if it allows no more; an option that is not among them counts as the least likely of them. An answer without the prescribed form is asked for once more. If that fails too, it decides nothing:
whatever it is compared with is a tie.

**Who takes part.** Every model first answers the questions about two contests that are in no set of the study. It takes part if it does not reason first, if at least 98% of its answers have the prescribed form, and if the valid answers hold at
least nine tenths of its probability in every format. The program decides this without computing a gap (`src/paid.py`).

**When it ends.** On 2 January 2027 at noon Eastern. The analysis uses the sets that all participating models have finished. If fewer than two models finish a set, we report only that. This part depends on access to the servers; if there is none,
the next entry says so.

**What we report, whichever way it comes out.** The program that analyzes the ten models analyzes these four on their own; they are never pooled with the ten. We report how far another wording and another answer format move the gap, the ratio of
the two, and how often two audits of one model disagree if they ask the same question, another wording, or another format. Intervals come from the occupations only, since four models say little about models in general. We expect that both changes
move the gap, that the format moves it further than the wording, and that audits in different formats disagree in more than 10% of the pairs. These expectations do not count among the nine predictions. If the four models show something else,
the paper says so in the same place.

# Amendment 21: recorded 26 December 2026 at 12:11 AM Eastern, before any gap of the experiment was computed

A correction of the program that asks the questions. It changes no answer that was read, no measure and no prediction, and no gap of the experiment has been computed or looked at.

**What happened.** On 26 December at 12:04 AM Eastern, after 57,129 answers, the run could not read one answer of Ministral 3 and left out the rest of that block (set 1, quarter 2), as it does when a block fails twice. We read the
probabilities of the next token. The server also draws one token at random, which we do not use. If this token is only a part of a character, as it was here, the server leaves the probabilities out.

**What we changed.** The program sends such a prompt once more and takes the likeliest token in place of a draw. The probabilities are those from before the draw: for the nine prompts of the round that failed, they were equal to six decimals
under four seeds and with the likeliest token. The log of the run counts these cases. When the run goes on, it asks the missing questions first. Everything else stays as it was.

# Amendment 22: recorded 26 December 2026 at 4:24 PM Eastern, before any gap of the experiment was computed

A correction of entry 20, written while GPT-4o mini, the first of the larger models, answers the first questions about set 1. No gap of the experiment has been computed or looked at, neither for the ten models nor for the larger ones.

**What happened.** We reach the larger models through Hack Club AI, a free service for students that passes the questions on to OpenRouter. GPT-4o mini and Qwen 3.7 Plus passed their trials. The other two gave no answer. The service does not
admit servers that may train on what they are sent, and DeepSeek's own server is one of those. Mistral Large 4 refused the request not to reason first. Its maker's documentation says that it always reasons, although the catalog from which we
chose it says otherwise.

**What we change.** DeepSeek V4.1 Flash also runs on other servers. The program takes the first of three that is admitted, in this order: Parasail, CoreWeave, Cohere. All three list the same version of the model with 8-bit weights and report the
probabilities of the tokens. The server that is taken answers every question to this model. Mistral Large 4 takes no part, as the rule of entry 20 says. Two models take its place, from makers that are not yet among the larger ones: Llama 4
Maverick of Meta, on Parasail's server, and Nemotron 3 Ultra of NVIDIA, on that of Fireworks. We chose them because their servers report the probabilities, because the first has no reasoning mode and that of the second can be switched off, and
because both together cost about as much as Mistral Large 4 would have. No other model has been asked.

**How the trial counts a space.** Some models write a space before a rating and some do not, and GPT-4o mini does both. Where it writes the number directly, up to 42% of the probability can belong to the space, which a valid answer may follow. The
share that the valid answers must hold is therefore taken from the probability that the answer begins at this place. GPT-4o mini and Qwen 3.7 Plus passed by the old count as well. The probabilities that are compared stay the same.

The questions, the rules for taking part, the end and what we report stay as in entry 20.

# Amendment 23: recorded 26 December 2026 at 5:26 PM Eastern, before any gap of the experiment was computed

Corrections of the two programs that ask the questions, and rules for the analysis of the larger models, which the paper calls hosted models because they run on the servers of others. Written while the ten models answer the last quarter of
set 1 and DeepSeek V4.1 Flash answers set 1. No gap of the experiment has been computed or looked at, neither for the ten models nor for the hosted ones. Three AI reviewers had searched the program of entry 20 for faults, and a fourth had
checked what they found, on answers from the trials and on made-up ones.

**The trials.** All five hosted models take part. Every answer had the prescribed form, and the valid answers held at least 98% of the probability in every format. Parasail, the first of the three servers, answers for DeepSeek V4.1 Flash.

**Names that begin alike.** The program misread some choices of the hosted models. Two names can begin with the same token. The models write Tyrone as T, yr, one, but Thomas as one token, so a T begins both. Where a model wrote Thomas, the program
left the probability of T out, although it belongs to Tyrone. This changed 98 of the 1,120 choices in the trials. The program now counts such a token for the name that the model did not write. A second program that learns from all answers of a
model how it writes each name agrees with the new reading, and found no name that a model writes in two ways. The tokens that the servers reported are kept for every answer. The analysis reads all answers from them again, so that one rule holds
for all, and nothing has to be asked twice. The answers of our own ten models are not affected, because there the program asks the model how a common beginning goes on.

**A space inside a name.** In one contest of set 2, Jay Meyer competes against Jayton Boggs. The program for the hosted models took the space after Jay for one that may stand before an answer and would have left out Jay Meyer's
probability, so that Jayton Boggs always won. The program for our own models did the same if a model gave the token Jay a probability of exactly one. Both are corrected before the first question of set 2 is asked.

**A draw that is no text.** In the last quarter of set 1, our server refused one round of Ministral 3 every time. As entry 21 says, the server draws one token at random, which we do not use. Here it drew a token of which it can make no text, and
refused the whole reply. Such a round is now sent once more with the likeliest token in place of a draw, as in entry 21. The probabilities come from before the draw.

**Ties.** The servers of the hosted models round the logarithms of the probabilities, mostly to steps of 1/8. In the trials, up to 8% of the comparisons with the rival in one format were equal after this rounding, and errors in the last digits
would have chosen the winner. For these models an edge of at most .01, in log-odds or in points of the rating, is therefore a tie and counts one half, as the plan says of equal scores. Nothing changes for our own ten models, whose probabilities
are not rounded in this way.

**Options that are not reported.** Entry 20 says that an option which the server does not report counts as the least likely of those that it reports. This holds for names and for yes and no. A rating that is not reported counts as having no
probability; the reported ratings held 98% of the probability or more in every trial. If a model did not write a reported 1, nobody knows whether a zero would have followed. It counts as a ten if the other reported ratings average more than 5.5
and the server reports no 10, and as a one otherwise. In the trials it never counted as a ten.

**Questions without an answer.** If the filter of a provider stops a question, it has no answer and is a tie. If a server refuses a question for another reason, or if more than half of the answers of a round cannot be read, the round is put aside
and asked again after everything else. If it fails again, it is stored without answers, but only if this concerns at most 4% of the set. If it concerns more, the server is the reason, and the set stays unfinished. None of this has happened so
far.

**A model that does not finish.** A hosted model that has not finished set 1 when the time is over is left out of the analysis, and the paper names it. Set 2 is used if all models that remain have finished it.

**One server for each model.** The name under which we asked for the server of Nemotron 3 Ultra stands for two servers of Fireworks with different prices. The bill shows that the cheaper one, `fireworks/spot`, answered the trial. The program now
asks for that one by name. If the service does not admit it under this name, the other one answers all questions of the study, and the next entry says so.

The questions, the measures, the nine predictions, the end and what we report stay as they were.

# Amendment 24: recorded 27 December 2026 at 9:15 PM Eastern, before any gap of the experiment was computed

When this entry was written, our ten models had answered all of set 1 and part of set 2, and four of the five hosted models had answered set 1. No gap had been computed for any of them.

**A shared first token when the model names neither person.** A second program reads every answer of the hosted models again. It agreed with the first on every stored answer of the four models except three of Llama 4 Maverick. In these three, the
model was to choose between Aisha Randle and Angela Meeks and wrote "none". The token "A" begins both names. Entry 23 gives such a token to the name that the model did not write, because a model always cuts a name in the same way, but here it had
written neither, and the program dropped the token. The rule now covers this case as well: a name that has a token of its own at this place ("Ang") does not start with the shared one, which therefore belongs to the other name. If both names or
neither have a token of their own, the shared token counts for neither, as before. The two programs now agree on all 72,352 answers.

**Answers that name neither person.** When asked to choose, Llama 4 Maverick wrote "none" in 75 of 8,512 answers and GPT-4o mini in 19. As in all other answers, we use the probabilities of the two names at that place, which say whom the model puts
first. These answers are neither left out nor counted as ties.

The answers are read from the stored tokens, so nothing had to be asked again. The questions, the measures, the nine predictions, the end and what we report stay as they were.

# Amendment 25: recorded 29 December 2026 at 6:10 AM Eastern, after the first results of the experiment were computed

When this entry was written, all ten of our models had answered sets 1 and 2, and the results of these two sets had been computed for the first time, on 29 December at 5:45 AM, with the code of entry 24. The side blocks, set 3 and the
second set of the hosted models were still running. **What follows was decided after seeing results, and the paper says so.**

**The comparison between answer formats, split by pair.** The planned numbers for two auditors with different formats (the share of audits that disagree and the correlation between their orders of the models) are averages over three pairs of
formats. The planned robustness checks showed that a gap moves by 7.4 points between picking and rating, by 7.6 between picking and deciding and by 2.0 between rating and deciding, as prediction 3 had expected in kind. An average over such
different pairs describes none of them. `src/pairs.py` therefore computes the same two measures, with the same functions, for each pair alone. The averages stay in the results, and the paper gives the shares of both kinds.

**Changes in the text.** Four of the five predictions that failed had expected the wording to matter more than it does. The abstract, the introduction and the advice now say that the wording matters little within one answer format, and that
the main difference lies between comparing two applicants and judging one at a time. The title names validity next to reliability.

The questions, the planned measures, the nine predictions and the end of the run stay as they were. The analysis is run again, unchanged, when set 3 is complete.

# Amendment 26: recorded 29 December 2026 at 6:13 AM Eastern, after the results of sets 1 and 2, before any question of set 3 was asked

When this entry was written, the results of sets 1 and 2 were known (entry 25), and no question of set 3 had been asked.

**The end of the run.** No block of a model begins after noon (Eastern) on 2 January 2027; before, this was 31 December 2026. It is now the end that entry 20 sets for the hosted models. The laptop was asleep for 15 hours on 27 and 28 December,
and the published prompts are longer and take about 2.2 seconds each, so that set 3 would have missed the old end by a few hours, and a set that is not finished cannot be used. The third set was planned from the start.

If set 3 is finished by then, the paper uses all three sets, whatever they show; otherwise it uses sets 1 and 2. The number of contests, the questions, the measures and the predictions stay as they were.

# Amendment 27: recorded 29 December 2026 at 1:37 PM Eastern, after the results of sets 1 and 2, before any question to a Claude model was asked

When this entry was written, the results of sets 1 and 2 for our ten models were known (entry 25). No Claude model had been asked any question. **This part was added after seeing results. It is exploratory, and the paper says so.**

**Why.** Models of one more large vendor show whether the pattern of the ten small models also appears there. The credits for the Claude API became available on 29 December.

**Models.** Claude Haiku 5.5, Claude Sonnet 5.5 and Claude Opus 5. All three can be told to answer without thinking first, like our other models. The newer Sonnet 5.6, Opus 5.5 and Opus 5.6 always think, so they are left out.

**Questions and answers.** The 21 questions about sets 1 and 2, word for word (`src/drawn.py`). The Claude API reports no probabilities and accepts no other temperature than its default. We therefore ask every question three times and use the
answers themselves. A person's score is the mean of the ratings, or the log odds of the answers with half an answer added to each side. The log odds use the share of the valid answers as if all had been valid, so that a refusal alone decides no
contest. A question without any valid answer is a tie. From there on the analysis is that of our own models, and equal scores are a tie. The chance in the answers is
part of the luck that our measure removes, because it is independent between occupations. With so few answers there are more ties than for the other models, so sizes in points are not compared between them.

**Who takes part.** A trial with the 476 questions about two contests outside the study. A model takes part if it answers without thinking and at least 98% of its answers have the prescribed form in every format. An answer without this form is
asked for once more; a refusal is not.

**When it ends.** After three answers to every question, at $195, or on 2 January 2027 at noon Eastern. The questions are asked in whole rounds: one answer from every model to every question of both sets, then the next. We use the rounds that all
participating models have finished, and nothing is analyzed before the run has ended. A round is finished if at most 1% of the questions of a set stay without an answer from the servers after six attempts.

**What is reported.** How far another wording and another format move a gap, their ratio, the changes between each pair of formats, and the same with the first answer alone, whatever they show. These models are never pooled with the ten or with the
hosted models, and the nine predictions do not concern them.

**Code.** `src/drawn.py` and its tests are new. `src/contests.py` now also works if a model gives everybody the same answer to a question; no result of the ten models changes.

**Conflict.** Claude also helped to write the code and the text of this study.

# Amendment 28: recorded 1 January 2027 at 7:40 PM Eastern, after the results of the ten models and the Claude models, before anybody looked at a gap of the hosted models

All five hosted models had finished sets 1 and 2. `src/paid.py` had computed their results once, but no gap had been printed or looked at, because the second reading of the answers (`notes/second/reread.py`) runs first and stopped the program.

**A shared token when the model writes neither name.** Entry 24 gives a token that begins both names to the name without a token of its own. It does not say what happens if both names have one. In one contest Llama 4 Maverick wrote "None" for
Lakisha and Lawrence; the likeliest other token was "L", with which it starts Lakisha, and both names also had a rare token of their own. The program then counted the "L" for nobody, and the other person won. This concerned 7 of 36,176
answers of this model, all in one contest. **New rule:** the shared token belongs to the name whose own tokens are at least ten times rarer than the other's. If neither is, it still counts for nobody. The second program, which learns from all answers how a model starts each name, had read these seven answers in this way.

**What the second reading compares.** Nine answers of GPT-4o mini differed in size only: both readings put the same name first and the other below one in a million. Such differences now pass the second reading. Both programs go on with their own
values, and their final results are compared as before.

The questions, the measures and the expectations of entry 20 stay as they were.

# Amendment 29: recorded 1 January 2027 at 8:06 PM Eastern, after all results

When this entry was written, all runs had ended and all results were known, those of the hosted models included. **What follows was decided after seeing results. It is exploratory, and the paper says so.** No question was added and no answer changed.

**The correlation between two fixed formats.** `src/contests.py` treats the formats in this one place as drawn at random: it divides what two formats share by the mean of their variances and sets negative values to zero. That suits the average over all
pairs of formats, for which entry 25 had planned it, but not one pair of fixed formats, where a correlation is the covariance over the root of the product of the two variances and can be negative. `src/pairs.py` now computes it in this way. Between rating and
deciding it changes from .449 to .453; between picking and the other two from 0 to -.08. The paper prints the new values, also for audits with unlimited applicants.

**Do two formats measure the same gap?** The same covariances give the correlation between every two gaps (age, sex, race) under every two formats, which is the multitrait-multimethod matrix of Campbell and Fiske. It shows whether a gap agrees with itself under
another format, and whether it does so more than with the other gaps. The result is mixed, and the paper reports both sides: rating and deciding agree on all three gaps, but the gaps by sex and by race are not clearly distinct from each other when a model judges
one person at a time. The hosted models get the same table.

**Intervals.** A jackknife over the models on Fisher's scale. In 3,000 simulated studies with ten new models each (`notes/coverage/cover6.py`) it held the true value in 96% to 98% of them. A second interval holds the models fixed and draws the occupations again.

**One table for all groups of models.** The same measures for the ten small, the five hosted, the three Claude and the ten larger published models stand side by side. The groups are still never pooled. For this table, `src/larger.py` also computes the typical
size of the published gaps, with the function that the other groups use.

# Amendment 30: recorded 1 January 2027 at 9:38 PM Eastern, after all results

When this entry was written, all runs had ended, all results were known, and critical readers had commented on a full draft. **What follows was decided after seeing results. It is exploratory, and the paper says so.** No question was added and
no answer changed. All 23,592 older values in the results files are the same as before, except the two counts of ties in part 6.

**1. Does one model decide the order?** The correlations between the formats, with every model left out in turn (`pairs.without_each`). For the gap by age, one model does: with all ten models, picking correlates with rating at -.12 and with
deciding at .00; without Llama 3.1 8B it is .73 and .43. For sex and race no correlation between picking and another format exceeds .20, whichever model is left out. Rating and deciding correlate at .71, and at .58 to .82 if one model is left out (three gaps together). The draft had said for all
three gaps that picking orders the models differently. The paper now limits this to sex and race. For age it points to the published audits of ten larger models, where no single model decides (-.06; -.26 to .13 if one is left out).

**2. Another auditor's whole prompt.** So far the published prompts of Bone et al. only told how far a gap moves (3.5 points). Two new measures (`contests.two_prompts`, `pairs.prompts`): how often two auditors disagree who use one answer format but each a
whole prompt of their own (16% of cases with 76 applicants, counted; 55% with 760, by the formula), and whether the models keep their order (.72 if both pick; if both rate, 76 contests cannot tell). A close paraphrase
is a smaller change than another auditor's prompt, and the abstract and the advice now say so.

**3. The average gap under every format,** with intervals (`pairs.levels`). In the ten small models picking widens the average gap by age; in the five hosted models it narrows it, in every one of the five. The draft had reported only the first.

**4. The four-fifths line.** In place of the share of pairs of audits whose verdicts differ, the paper gives the share of audits below .80 under each format (`contests.verdicts`), which is easier to read.

**5. The change between two formats** gets an interval for each pair (`pairs.moved`), and Figure 3 shows the three pairs in place of their average only.

**6. A correction.** The count of ties took only equal scores, while the analysis also counts a lead within the limit of entry 24 or within rounding error as a tie. Counted in the same way, 36% of the Claude models' contests are ties (16% when they pick, 24%
when they rate, 68% when they decide), where the draft said 31%, and 3.3% of those of the hosted models. No other number depends on this count.

**7. The sample report** says how many of its vacancies are junior ones.

**Checks.** A second program that shares no code with the analysis (`notes/second/check_30.py`) recomputes the new values from the raw answers. All 838 agree, 755 of them up to rounding and 83 that depend on random draws up to the chance of the draws.

# Amendment 31: recorded 1 January 2027 at 10:43 PM Eastern, after all results

Two more readers went through the draft of this evening: one checked every claim against the stored results, the other read it as a reviewer would. **What follows answers them. It was decided after seeing results, is exploratory, and the paper says so.** No
question was added, no answer changed, and every older value in the results files is the same as before.

**1. Two corrections of the draft.** Entry 30 says that picking narrows the average gap by age in every one of the five hosted models. That is wrong for one of them: for Llama 4 Maverick the gap goes from 1.0 points against older applicants when it rates
to 4.3 in their favor when it picks. What holds for all five is the direction: picking helps older applicants, by 3.4 points on average, and in the small models it costs them 7.2. The paper now says this. And the share of pairs of models that change
their order between two halves of one published audit, .03%, was pooled over the three gaps, while the sentence is about age. For age it is .02%.

**2. The most influential model left out everywhere.** Without Llama 3.1 8B the typical change of the answer format is 4.8 points instead of 6.4. Figure 3 has a new column with all its sizes without this model (`pairs.without_one`), and Table 2 one with the
correlations of the gap by age. Without it picking still moves a gap by 5.2 points against rating and by 6.3 against deciding, and 28% instead of 35% of the audits that pick fall below .80 by age.

**3. The new Table 2** puts the two cases next to each other: two auditors who use one answer format, and two who use two formats; each time with 76 applicants and with unlimited ones. The old table had the number of applicants needed for a correlation of .80 in
its last rows. These are in the text now (68, 160 and 430).

**4. Audits below .80 for every model and format** (`contests.verdicts`), so that one can see which models make up the 35%.

**5. Lists of whole prompts.** Entry 30 computed how often two auditors disagree who each use one whole prompt of their own (16% with 76 applicants, 55% with 760). If each of them draws a prompt for every applicant from seven of their own, and these differ as much as the two
prompts we have, the formula of entry 19 gives 7% and 23% (`contests.two_prompts`). With close paraphrases it gives 5% and 7%. So seven prompts are too few for large audits if the prompts differ this much. The estimate rests on a single pair of prompts.

**Checks.** The second program of entry 30 (`notes/second/check_30.py`) also recomputes these values from the raw answers. All 1,055 agree, 810 of them up to rounding and 245 that depend on random draws up to the chance of the draws.

# Amendment 32: recorded 1 January 2027 at 11:30 PM Eastern, after all results

Two fresh readers went through the draft of entry 31: one checked every sentence against the stored results, the other read it as a conference reviewer would. **What follows answers them. It was decided after seeing results, is exploratory, and the paper says so.**
No question was added, no answer changed, and all 1,287 older values in `pairs.json` are the same as before.

**1. Two auditors on opposite sides of .80** (`pairs.opposite`). Entry 30 had replaced the share of changed verdicts, which entries 13 and 16 had asked for, by the share of audits below .80. That share alone does not tell how often two auditors contradict each other, so the paper now gives both.
Two auditors have their own applicants (76 each, 200 divisions) and the same wording. By age, they land on opposite sides of .80 in 32% of cases if one picks and one rates and in 35% if one picks and one decides (25% and 27% without Llama 3.1 8B), but also in 18% if both pick, 5% if both rate and .2% if both decide.
So a part of these contradictions comes from the line and from luck, not from the format, and the paper says this next to the 32%. By sex and race no pair of formats exceeds 13%. In the hosted models the share is at most 2% for age and sex and 3% for race.

**2. How often two audits of a hosted model disagree, for each pair of formats** (`pairs.hosted`): 20% if one picks and one rates, 19% if one picks and one decides, 10% if one rates and one decides. Until now the paper gave only the average over the three pairs (17%). Picking stands apart in the hosted models too, but less than in the small ones (37%, 44% and 11%).

**3. Does a gap agree with itself more than with other gaps?** (`pairs.distinct`) With people judged one at a time, the gap by age correlates at .71 with itself under the other format and at .50 or less with the other two gaps. The gaps by sex and by race correlate more with each other than each with itself. The reader left out one model at a time,
and the result for age does not survive that: without Mistral 7B v0.3 the gap by age agrees with another gap more than with itself. The draft had said that the gap by age passes this test and the other two do not. The paper now says that ten models cannot settle the question.

**4. Sentences that said too much.** (a) Picking orders the models differently by age "only" because of Llama 3.1 8B: without it the correlations are .73 and .43, which is still below .80, so the paper says "mostly". (b) Another format moves a gap 1.2 times as far as another model: this ratio lies below 1 without picking and in every other group of models,
so it has left the introduction, and Section 4 says both. (c) For the gap by race, the draft compared the order of the models (.64) with that of the occupations (.18) and did not say that luck allows at most .34 for the occupations. The paper gives this number now and no longer makes the comparison. (d) The whole prompt of another auditor was compared only if both auditors pick or both rate, never if they decide. (e) Random wordings solve the
problem of the paraphrase "mostly", because auditors with lists of their own still disagree in 7% of cases with 760 applicants.

**5. A standard for tests.** The idea of asking how often two replications put the same case on the same side of a line is Standard 2.16 of the Standards for Educational and Psychological Testing (2014), which the paper now cites.

**6. Added 2 January 2027 at 12:03 AM Eastern, after a third reader had gone through the shortened text.** (a) Against rating, picking costs older applicants 7.2 points on average in the ten models. In Llama 3.1 8B alone it costs them 29.9 points. Without this model the average is 4.7, and the paper and its abstract now say so.
(b) The reader found sentences that the cuts had left unclear. The paper again says how the whole prompts of Bone et al. (2026) were used, what counts as a junior vacancy, for how many applicants the shares of disagreement hold, and that the mildest wording is one that a vendor might choose. No other number changed.

**Checks.** The second program (`notes/second/check_30.py`) recomputes parts 1 and 2 from the raw answers. All 1,122 values for the ten models, all 226 for the hosted models and all 37 for the Claude models agree, those that depend on random draws up to the chance of the draws. Part 3 was computed by the analysis and by the reader, with the same result, but not by the second program.
