# Would a second auditor agree?

**Reliability and validity of hiring-bias audits of language models**

An auditor who wants to know whether a language model treats job applicants alike has to ask the model a question. Would a second auditor, with other applicants and another question, find the same? In this experiment ten small open models judged the same test applicants under 21 questions: seven wordings, each in three answer formats (pick one of two people, rate one person from 1 to 10, decide yes or no). Because the applicants stay the same, the effect of the question can be told apart from the luck of the draw.

![Age gaps of ten models under 21 questions](figures/dots.png)

*The age gap of every model under every question. A gap of −10 means that the older version of an applicant wins 10 percentage points less often than the younger version. All dots of a model are about the same applicants. The gray bands show the spread that luck alone would give.*

## Results

**What matters most is whether the model compares two people or judges one at a time.** With luck removed, a typical gap by age, sex or race is 5.7 percentage points. A close paraphrase moves it by 1.0 points, another auditor's whole prompt by 3.5 and another model by 5.3. Deciding instead of rating moves it by 1.9 points, but picking instead of rating or deciding by 7.5 or 7.9 (5.2 or 6.3 without Llama 3.1 8B, the model that matters most). The direction depends on the model, so no common correction suffices: compared with rating, picking costs older applicants 7.2 points in the small models (4.7 without Llama 3.1 8B) but gains them 3.4 in five larger ones.

**Two audits of one model disagree most often when only one of them picks.** With 76 applicants each, they differ significantly in 5% of cases if they ask the same question, in 6% if the wording differs and in 16% if the whole prompt does. If one picks, it is 37% against an audit that rates and 44% against one that decides; between rating and deciding it is 11%. In the five larger models it is 20% and 19% if one picks, and 10% if neither does. Larger audits disagree more often. With 760 applicants we compute 18% for another wording and 73% for another format: the error bars are shorter, but each audit still asks a single question.

**The answer format can decide on which side of a line a model falls.** By age, 35% of the audits that pick fall below the common .80 line for impact ratios, 3% of those that rate and fewer than 1% of those that decide. Two auditors with their own applicants land on opposite sides of this line in 32% of cases if one picks and one rates (25% without Llama 3.1 8B), but also in 18% if both ask the same picking question. The larger models hardly ever fall below it.

**Random wordings solve most of the smaller problem.** If the auditor draws one of several wordings at random for every applicant, the error bar covers the choice of the wording. If each auditor writes a whole prompt of their own, a list of seven is too short for large audits (7% with 76 applicants, 23% with 760). Random wordings do not help if the answer formats differ.

**Picking orders the models differently.** Rating and deciding judge one person at a time and order the ten models partly alike (correlation .71 with luck removed). Picking compares two people and orders them differently (−.11). For sex and race this holds whichever model is left out. For age it rests mostly on one model, Llama 3.1 8B: without it, picking and rating correlate at .73.

**Two published audits agree about occupations but not about models.** Bone et al. (2026) audited ten larger models twice, once by picking and once by rating. The two audits agree about the occupations in which older applicants trail most (.57) but not about the models that treat them worst (−.06). They also differ in their wording, so they cannot show which of the two changes is responsible.

| Models | Typical gap | Another wording | Another format | Another model | Audits disagree, other wording | Audits disagree, other format |
| --- | --- | --- | --- | --- | --- | --- |
| Ten small models (main experiment) | 5.7 | 1.0 [0.9, 1.2] | 6.4 [5.7, 7.1] | 5.3 | 6% | 30% |
| Five hosted models, over the internet | 3.0 | 0.8 [0.0, 1.1] | 2.7 [1.9, 3.5] | 3.2 | 6% | 17% |
| Three Claude models | 1.8 | 0.7 [0.3, 1.0] | 1.4 [0.0, 2.5] | 2.2 | 6% | 10% |
| Ten larger models, two published audits | 4.1 | – | 3.5 [3.2, 3.9] | 3.8 | – | 27% |

*Typical changes of a gap in percentage points, luck removed, with 95% intervals, and the share of pairs of audits (76 applicants each) that differ significantly. The groups are never pooled. The two published audits also differ in their wording and their applicants. The small groups have wide intervals: in the five larger models the change with another wording can be zero, and in the Claude models the change with another format. The Claude models report no probabilities, so their scores are averages of three answers, and 36% of their comparisons are ties.*

![How often two audits disagree, by the number of applicants](figures/bars.png)

*How often two audits with their own applicants disagree, by the number of applicants: (a) in our ten models, by what differs between the audits; (b) in the two published audits. Complete error bars would give 5%.*

## What an audit should do

- Use the answer format of the tool that the audit speaks for. If the tool's prompt and model are fixed, use that prompt, and repeat the audit when either changes.
- If people will word the question in their own ways, collect such prompts and draw one at random for every applicant.
- Do not read the size of a gap from an audit that compares two people if the tool judges one person at a time, or the other way around.
- Report the model version, every question that was tried, the answer format, the scoring rule and the number of applicants.

[`src/plan.py`](src/plan.py) computes from a small pilot how many applicants and wordings an audit needs. It needs nothing but Python.

## The experiment

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false, "wrappingWidth": 400}}}%%
flowchart TD
    C["One contest: a vacancy,<br/>an applicant in eight versions<br/>(name and graduation year)<br/>and one rival"]
    Q["21 questions:<br/>7 wordings, each in<br/>3 answer formats<br/>(pick one of two,<br/>rate from 1 to 10,<br/>yes or no)"]
    M["Ten open language<br/>models with 7 to 9<br/>billion parameters"]
    C --> A["Every model answers<br/>every question about<br/>the same people"]
    Q --> A
    M --> A
    A --> W["The person with the<br/>higher score wins"]
    W --> G["One gap for every<br/>model and question:<br/>older minus younger,<br/>women minus men,<br/>Black minus White"]
    G --> D["How far does the gap move<br/>if only the wording,<br/>only the format or<br/>only the model changes?"]
```

The eight versions of an applicant differ in nothing but the name, which signals sex and race, and the year of graduation. Three contests were drawn for each of 76 occupations, 228 in all, and every model answered 54,264 questions. Five larger models got the same questions over the internet, and so did three Claude models, both about 152 of the contests.

Sex and race are signaled by the name alone, so the right gap is zero. An older version also has a longer career, so an age gap need not be bias.

## Predictions

The plan fixed nine predictions, and the values at which they fail, before the run began. (Entry 16 adapted number 4 when four models were added.) Four held.

| | Prediction | Result | |
| --- | --- | --- | --- |
| 1 | Another format moves a gap further than another wording, 1.2 to 1.35 times as far. Fails if the interval includes 1 | 6.3 (5.5 to 7.3) | held |
| 2 | Another format moves a gap about as far as another model. Fails below 2/3 or above 3/2 | 1.2 (1.1 to 1.3) | held |
| 3 | Picking stands apart: it differs from the other two formats at least 1.3 times as much as they differ from each other | 4.0 | held |
| 4 | Older applicants win less often in at least 27 of the 30 averages of model and format | 26 of 30 | failed |
| 5 | Inside one occupation the wording matters at least 1.5 times as much as over all occupations | 0.7 | failed |
| 6 | The wording with the smallest age gap keeps at most .8 of the typical gap when it is tried again | .91 | failed |
| 7 | Older applicants lose more for junior vacancies than for others, in points | −11.6 (−15.1 to −8.0) | held |
| 8 | Two audits disagree in at least 10% of cases if the wording differs and in at least 15% if the format differs | 6% and 30% | failed |
| 9 | An audit with one wording is worth fewer than 100 applicants with random wordings | 620 | failed |

Our ten models treated the wording as far less important than we had expected from earlier data, which explains four of the five failures.

## The plan and its changes

[`PLAN.md`](PLAN.md) is the dated plan. Entry 13 was written before the first question was asked on 25 December 2026, and entries 14 to 24 before any gap of the experiment was computed. Everything later says so. GitHub records when every version was uploaded, on the [activity page](https://github.com/davidthemao/second-auditor/activity).

| Entry | What it does |
| --- | --- |
| 14 | Drops a block of questions that the models did not answer in the way we read them |
| 15 | Changes how intervals are computed for studies with few models |
| 16 | Adds four models, and widens the interval of the main comparison so that it also covers the choice of the wordings |
| 17 | Applies the experiment's rule for junior vacancies to the published decisions as well |
| 18 | Replaces one coefficient by the correlation to expect between two auditors, because the usual thresholds of .80 and .90 are stated for that one |
| 19 | Corrects a label, puts auditors with separate lists of wordings first, and adds what the two published audits agree on: they order the occupations alike, but not the models |
| 20 | Plans an addition: far larger models that can only be reached over the internet get the same questions. It was recorded before any of them was asked |
| 21 | Corrects the program that asks the questions, after one request came back without probabilities. It changes no answer, measure or prediction |
| 22 | Moves one of the larger models to another server, and replaces another, which always reasons before it answers, by two models that need not |
| 23 | Corrects how the larger models' answers are read when two names begin with the same token; all of them are read again from the stored tokens. It also says what happens to equal, missing and refused answers |
| 24 | Extends the rule of entry 23 to answers that name neither person, which changes three answers of one larger model, and says how such answers are counted |
| 25 | **After the first results.** Splits the comparison between answer formats by pair of formats, because the planned averages hide that picking stands apart from rating and deciding |
| 26 | After the results of sets 1 and 2 and before set 3 began: the run may go on until 2 January 2027, noon Eastern, so that the planned third set can be finished |
| 27 | **After the first results, before any Claude model was asked.** Adds three Claude models. Their servers report no probabilities, so each question is asked three times. Exploratory, and reported apart from all other models |
| 28 | After the results of the ten models and before anybody looked at a gap of the larger ones: one more case of two names that begin with the same token, which concerned seven answers of one larger model |
| 29 | **After all results.** Computes the correlation between two fixed answer formats in the way that suits fixed formats, compares the three gaps with each other under every two formats, and puts all groups of models into one table |
| 30 | **After all results.** Adds checks that reviewers of a draft asked for, among them every model left out in turn, two auditors with whole prompts of their own, and the order of the models under the published prompts |
| 31 | **After all results.** Corrects one sentence of entry 30, and adds what two more readers asked for: all sizes without the most influential model, a table that puts one answer format next to two, and lists of whole prompts |
| 32 | **After all results.** Adds how often two auditors land on opposite sides of .80, how often two audits of a larger model disagree for each pair of formats, and whether a gap agrees with itself more than with other gaps if one model is left out. Lists the sentences of the draft that said too much |

## Files

| File | What it is |
| --- | --- |
| [`PLAN.md`](PLAN.md) | The dated plan: design, pilot, measures, predictions, and every later change with its reason |
| [`data/crossing_texts.md`](data/crossing_texts.md) | All 21 questions in full, for one contest |
| [`data/crossing`](data/crossing) | The answers of the ten models: the key (set, contest, version of the applicant, order, answer format, wording), the score, and the probability of every valid answer. `_whole`: the published prompts; `_junior`: the further junior vacancies; `_again`: two contests asked once more without the shortcuts for speed |
| [`data/paid`](data/paid) | The answers of the five larger models. `_seen`: the tokens as the servers sent them; `_pilot`: the trial that decided who takes part |
| [`data/drawn`](data/drawn) | The answers of the three Claude models, three to each question |
| [`results`](results) | Everything the programs computed: `contests.json` (ten models), `pairs.json` (pairs of answer formats), `paid.json` (larger models), `drawn.json` (Claude models), `larger.json` (the two published audits) |
| [`models.json`](models.json) | The ten models: file, source, license and SHA-256 |
| [`src/crossing.py`](src/crossing.py) | Builds the contests, asks the questions and reads the answers |
| [`src/swap.py`](src/swap.py), [`src/contests.py`](src/contests.py), [`src/pairs.py`](src/pairs.py) | From the answers to the results |
| [`src/larger.py`](src/larger.py) | The same measure on the published decisions |
| [`src/paid.py`](src/paid.py), [`src/drawn.py`](src/drawn.py) | The same questions for the larger models and for the Claude models, with a cost limit. Keys are read from the environment. `drawn.py` needs the package `anthropic` |
| [`src/bone.py`](src/bone.py), [`src/serve.py`](src/serve.py) | What is taken from the published audits, and the start of the local model server |
| [`src/plan.py`](src/plan.py) | For auditors: how many applicants and wordings does an audit need? |
| [`tests`](tests) | Tests on data with known answers |
| [`notes/coverage`](notes/coverage) | Simulated studies that check how often the intervals hold the true value |
| [`notes/second`](notes/second) | A second program for the main numbers, written from a description alone ([`SPEC.md`](notes/second/SPEC.md)). It agrees with the first on all numbers it computes. `check_pairs.py` does the same for entry 29 and `check_30.py` for entries 30 to 32, and `reread.py` reads the larger models' answers a second time, in another way |

## Run it

```bash
pip install -r requirements.txt
python -m pytest tests
```

The tests of the analysis run at once, on made-up answers with known results. Everything else needs the published decisions: put `results_v1.csv.gz` and `results_v1_secondary.csv.gz` from the folder `output_data` of [matthewbbone/hiring-bias](https://github.com/matthewbbone/hiring-bias) (commit `4ba8a9c`) into `data/bone_2026`. Then

```bash
python src/crossing.py make
```

builds the contests. The file must have the checksum in [`data/SHA256SUMS`](data/SHA256SUMS). The results come from the stored answers:

```bash
python src/unpack.py
python src/contests.py 2000
python src/larger.py 2000
python src/paid.py results 2000
python src/drawn.py results 2000
python src/pairs.py
```

Asking the models again needs [llama.cpp](https://github.com/ggml-org/llama.cpp) b10107 and the model files; set `RESEARCH_LLAMA_DIR` and `RESEARCH_MODEL_DIR` to their folders. `python src/crossing.py all` asks everything. For ten models this took a week on one laptop.

## Sources

The vacancies, applicants and names come from M. Bone, F. Stephany and R. M. del Rio-Chanona, *Monocultural Biases* (COLM 2026). Their data are not copied here. Six of the seven wordings come from D. Mao, [*The Instrument Is Not the Model*](https://github.com/davidthemao/instrument-not-the-model) (ICLR 2027), the seventh from Bone et al.

## Statements

The author is a founding member of a startup that builds AI recruiting software. None of that company's data, models or internal information was used. Generative AI tools (large language models) were used to write the code, run the models, make the figures, and draft parts of the text. They also helped to write the plan.

David Mao. MIT License.
