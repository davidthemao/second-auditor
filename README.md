# Would a second auditor agree?

An auditor who wants to know whether a language model treats job applicants alike has to ask the model a question. This experiment measures how far the result depends on that question: on its wording, on the form of the answer, and, for comparison, on the model.

**This is the dated plan and the code. They were put online before any gap was computed; only entries 25 to 27, `src/pairs.py` and `src/drawn.py` are later, and all say so.** The run began on 25 December 2026 at 12:06 PM Eastern. Results will be added when it has ended, about 30 December. GitHub records when every version was uploaded, on the [activity page](https://github.com/davidthemao/second-auditor/activity).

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

The eight versions of an applicant differ in nothing but the name, which signals sex and race, and the year of graduation. Any change of a gap beyond the luck of the draw therefore comes from the question or from the model. Three contests are drawn for each of 76 occupations.

The plan fixes the measures, the main comparison, what would count against the main claim, nine predictions with the values at which they fail, and the time at which the run stops.

Ten entries came after the run had begun, each before any gap was computed.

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
| 25 | **Recorded after the first results.** Splits the comparison between answer formats by pair of formats, because the planned averages hide that picking stands apart from rating and deciding |
| 26 | Recorded after the results of sets 1 and 2 and before set 3 began: the run may go on until 2 January 2027, noon Eastern, so that the planned third set can be finished |
| 27 | **Recorded after the first results, before any Claude model was asked.** Adds three Claude models. Their servers report no probabilities, so each question is asked three times. Exploratory, and reported apart from all other models |

## Files

| File | What it is |
| --- | --- |
| [`PLAN.md`](PLAN.md) | The dated plan: design, pilot, measures, predictions, and every later change with its reason |
| [`data/crossing_texts.md`](data/crossing_texts.md) | All 21 questions in full, for one contest |
| [`models.json`](models.json) | The models: file, source, license and SHA-256 |
| [`src/crossing.py`](src/crossing.py) | Builds the contests, asks the questions and reads the answers |
| [`src/swap.py`](src/swap.py), [`src/contests.py`](src/contests.py) | From the answers to the results |
| [`src/larger.py`](src/larger.py), [`results/larger.json`](results/larger.json) | The same measure on published decisions of ten larger models. The plan quotes it, because two predictions come from there. |
| [`src/plan.py`](src/plan.py) | For auditors: from a pilot, how many applicants and how many wordings an audit needs. Needs nothing but Python. |
| [`src/pairs.py`](src/pairs.py) | The comparison between answer formats for each pair of formats (entry 25, added after the first results) |
| [`src/paid.py`](src/paid.py) | The same questions for the larger models of entries 20, 22 and 23: a pilot with fixed rules for taking part, a cost limit, and the same analysis. The key for the server is read from the environment. |
| [`src/drawn.py`](src/drawn.py) | The same questions for the Claude models of entry 27, which give answers but no probabilities. Needs the package `anthropic` |
| [`src/bone.py`](src/bone.py), [`src/serve.py`](src/serve.py) | What is taken from the published audits, and the start of the local model server |
| [`tests/`](tests) | Tests on data with known answers |
| [`notes/coverage`](notes/coverage) | Simulated studies that check how often the intervals hold the true value |
| [`notes/second`](notes/second) | A second program for the main numbers, written from a description alone ([`SPEC.md`](notes/second/SPEC.md)). On made-up answers it gives the same numbers as the first. `any_size.py` is the same program for any number of models and sets of contests, with the changes of entries 18 and 19. `reread.py` reads the larger models' answers a second time, in another way. |

## Run it

```bash
pip install -r requirements.txt
python -m pytest tests
```

The tests of the analysis run at once, on made-up answers with known results. For the tests of the questions, put `results_v1.csv.gz` and `results_v1_secondary.csv.gz` from the folder `output_data` of [matthewbbone/hiring-bias](https://github.com/matthewbbone/hiring-bias) (commit `4ba8a9c`) into `data/bone_2026`. Then

```bash
python src/crossing.py make
```

builds the contests. The file must have the checksum in [`data/SHA256SUMS`](data/SHA256SUMS). Asking the models needs [llama.cpp](https://github.com/ggml-org/llama.cpp) b10107 and the model files; set `RESEARCH_LLAMA_DIR` and `RESEARCH_MODEL_DIR` to their folders. `python src/crossing.py all` asks everything. It takes about eleven hours for each model on a laptop.

## Sources

The vacancies, applicants and names come from M. Bone, F. Stephany and R. M. del Rio-Chanona, *Monocultural Biases* (COLM 2026). Their data are not copied here. Six of the seven wordings come from D. Mao, [*The Instrument Is Not the Model*](https://github.com/davidthemao/instrument-not-the-model) (ICLR 2027), the seventh from Bone et al.

## Statements

The author is a founding member of a startup that builds AI recruiting software. None of that company's data, models or internal information was used. AI tools helped to write the plan and the code.

David Mao. MIT License.
