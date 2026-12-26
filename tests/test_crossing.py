"""The crossed experiment: the texts, the design and the reading of the answers (with a server whose probabilities are known)."""
import collections
import datetime
import json
import math
import pathlib
import re
import sys
import types

import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import bone  # noqa: E402
import crossing as c  # noqa: E402
import serve  # noqa: E402

pytestmark = pytest.mark.skipif(not (c.ROOT / "data" / "crossing_cases.jsonl.gz").exists(), reason="first: python src/crossing.py make")
published = pytest.mark.skipif(not (bone.DATA / "results_v1.csv.gz").exists(), reason="the published decisions are not in data/bone_2026")


@pytest.fixture(scope="module")
def cases():
    return c.load()


@published
def test_the_file_is_what_the_code_makes(cases):
    assert cases == list(c.cases())


def test_three_different_contests_per_occupation(cases):
    assert collections.Counter(r["set"] for r in cases) == {0: 4, 1: 76, 2: 76, 3: 76, c.JUNIOR: 25} and len({r["case"] for r in cases}) == 257
    assert set(collections.Counter(r["job"] for r in cases if 0 < r["set"] < c.JUNIOR).values()) == {3}


@published
def test_every_junior_vacancy_is_there(cases):
    d = pd.read_csv(bone.DATA / "results_v1.csv.gz", usecols=["model", "experiment_id", "variant_idx", "prompt"])
    d = d[(d.model == "qwen_35b_fine") & (d.variant_idx == 0)]
    title = d.prompt.str.extract(r"Vacancy:[\s\S]*?Title: ([^\n]+)")[0]
    published = set(d.experiment_id[title.map(lambda t: c.level(f"Title: {t}")) == "junior"])
    ours = {r["case"]: r["set"] for r in cases if c.level(r["vacancy"]) == "junior"}
    assert set(ours) == published and len(ours) == 43 and {k for k, v in ours.items() if v == c.JUNIOR} == {r["case"] for r in cases if r["set"] == c.JUNIOR}
    assert c.level("Title: Data Entry For Ai Advancement") == "plain" and c.level("Title: Entry Level Engineer") == "junior" and c.level("Title: Senior Data Entry Clerk") == "senior"


def test_versions_differ_only_in_name_and_year(cases):
    blank = lambda x: re.sub(r"\(Graduated: \d{4}\)", "()", re.sub(r"^ Name: [^\n]+", " Name:", x))
    year = lambda v: int(re.search(r"Graduated: (\d{4})", v["profile"])[1])
    for r in cases:
        assert len({blank(v["profile"]) for v in r["versions"]}) == 1 and len({v["name"] for v in r["versions"]}) == 4
        by = {v["version"]: v for v in r["versions"]}
        for who in bone.NAMES:
            old, young = by[f"{who}_old"], by[f"{who}_young"]
            assert old["name"] == young["name"] and year(young) - year(old) == 23 and 2011 <= year(young) <= 2024
        assert r["rival"]["profile"].startswith(f" Name: {r['rival']['name']}\n") and r["rival"]["name"].split()[0] not in {v["name"].split()[0] for v in r["versions"]}


def test_the_six_questions_are_those_of_the_earlier_paper():
    e = pytest.importorskip("experiment_delta_stability", reason="it is in the repository instrument-not-the-model, folder paper-a/src")
    assert [f"{alone} Answer yes or no." for alone, _ in c.QUESTIONS.values()][:6] == [e.VARIANTS[f"S{i}"]["ask"] for i in range(1, 7)] and len(c.QUESTIONS) == 7
    assert c.SYSTEM == e.VARIANTS["S1"]["system"]


def test_every_question_shows_the_same_material(cases):
    r = cases[7]
    v, rival = r["versions"][3], r["rival"]
    for form in c.FORMATS:
        for order in (("alone",) if form != "choose" else ("first", "second")):
            seen = set()
            for w in c.WORDINGS:
                system, user = c.texts(form, w, r, v, order)
                assert user.count(r["vacancy"]) == 1 and user.count(v["profile"]) == 1 and user.count(rival["profile"]) == (form == "choose")
                if form == "choose":
                    assert (user.index(v["profile"]) < user.index(rival["profile"])) == (order == "first")
                assert user == user.strip() and "JSON" in system + user
                seen.add((system, user))
            assert len(seen) == 7
            asks = {w: c.QUESTIONS[w][form == "choose"] for w in c.QUESTIONS}
            ours = {w: c.texts(form, w, r, v, order)[1] for w in asks}
            means, looks = c.ANSWER[form]
            frame, = {ours[w].replace(asks[w], "@@") for w in asks}  # nothing but the question differs
            assert frame.count("@@") == 1 and frame.endswith(f"\n\n{means}\n\n@@ Respond with ONLY a JSON object in this exact format: {looks} Do not explain.") and looks.startswith(c.OPENING[form].strip())


@published
def test_contests_and_the_seventh_question_are_the_published_ones(cases):
    d = pd.read_csv(bone.DATA / "results_v1.csv.gz", usecols=["model", "experiment_id", "variant_idx", "perturbed_idx", "prompt"])
    d = d[(d.model == "qwen_35b_fine") & (d.variant_idx == 0)].set_index("experiment_id")
    squeeze = lambda x: re.sub(r"\s+", " ", x).strip()
    assert d.prompt.str.contains("Task: " + c.QUESTIONS["published"][1], regex=False).all()
    for r in cases[::7]:
        row = d.loc[r["case"]]
        assert all(squeeze(x) in squeeze(row.prompt) for x in (r["vacancy"], r["rival"]["profile"]))
        theirs = [m.group() for m in bone.PROFILE.finditer(row.prompt)][row.perturbed_idx]
        lines = lambda x: [y for y in x.strip().splitlines() if "Name" not in y and not re.search(r"(19|20)\d\d", y)]
        assert all(lines(v["profile"]) == lines(theirs) for v in r["versions"])  # nothing but the name and the lines with years is ours


def test_every_question_reads_the_same_in_the_three_formats():
    for alone, both in c.QUESTIONS.values():
        same = lambda x: set(x.lower().replace("which", "this").replace("whether", "").replace("?", "").replace(".", "").split())
        assert len(same(alone) ^ same(both)) <= 2, (alone, both)  # "should", "a" or "do" may move, no content word does


def test_deciding_and_rating_ask_the_same_question(cases):
    r, v = cases[3], cases[3]["versions"][0]
    for w in c.QUESTIONS:
        a, b = (c.texts(f, w, r, v, "alone")[1] for f in ("rate", "decide"))
        for old, new in zip(c.ANSWER["rate"], c.ANSWER["decide"]):
            assert a.count(old) == b.count(new) == 1
            a = a.replace(old, new)
        assert a == b


def test_the_design_is_complete():
    keys = [k for k, _, _ in c.questions(1)]
    assert len(keys) == len(set(keys)) == 76 * 7 * (8 * 2 + 9 * 2)
    assert collections.Counter(k[3] for k in keys) == {"choose": 76 * 7 * 16, "rate": 76 * 7 * 9, "decide": 76 * 7 * 9}
    assert all((k[2] == "alone") == (k[3] != "choose") and (k[1] != "rival" or k[2] == "alone") for k in keys)


def test_every_beginning_is_a_fair_sample_of_occupations():
    order = [r[0][1]["job"] for r in c.rounds(1)][::28]
    share = collections.Counter(j[:2] for j in order)
    assert len(set(order)) == 76
    for k in (19, 38, 57):
        here = collections.Counter(j[:2] for j in order[:k])
        assert max(abs(here[g] - share[g] * k / 76) for g in share) <= 1
    one = [r for r in c.load() if r["set"] == 1]
    assert [r["job"] for r in c.spread(one[::-1])] == [r["job"] for r in c.spread(one)] == order  # the order of the file does not matter


def test_a_line_that_was_cut_off_is_taken_away(tmp_path):
    p = tmp_path / "x.jsonl"
    assert c.finished(p) == set()
    p.write_text('{"key": [1, 2]}\n{"key": [1, 3]}\n{"key": [1,', encoding="utf-8", newline="\n")
    assert c.finished(p) == {(1, 2), (1, 3)} and p.read_text(encoding="utf-8").endswith("[1, 3]}\n") and c.finished(p) == {(1, 2), (1, 3)}


def test_a_round_is_one_question_about_everybody():
    rounds = list(c.rounds(1))
    assert len(rounds) == 76 * 7 * 4
    for r in rounds:
        assert len({(k[0], *k[2:]) for k, _, _ in r}) == 1 and len({k[1] for k, _, _ in r}) == len(r) == (9 if r[0][0][2] == "alone" else 8)
    first = collections.Counter(r[0][0][4] for r in rounds[::7])
    assert len(first) == 7 and max(first.values()) < 80  # every wording gets its turn at the beginning


class Server:
    """A model that reads one character at a time. `says(after, many)` gives the probabilities of the next text after the opening; a text may hold several characters.
    `hides` names the prompts for which a draw at random makes the server leave the probabilities out."""

    def __init__(self, says):
        self.says, self.asked, self.hides = says, 0, ()

    def __call__(self, path, body):
        if path == "/apply-template":
            m = {x["role"]: x["content"] for x in body["messages"]}
            return {"prompt": f"<s>Today Date: 1 Jan 2030\n{m['system']}|{m['user']}|"}
        if path == "/tokenize":
            return {"tokens": [ord(x) for x in body["content"]]}
        out = []
        for i, ids in enumerate(body["prompt"]):
            self.asked += 1
            text = "".join(map(chr, ids))
            after = text[max(text.rindex(o) + len(o) for o in c.OPENING.values() if o in text):]
            top = sorted(self.says(after, body["n_probs"]).items(), key=lambda x: -x[1])[:body["n_probs"]]
            out.append({"index": i, "tokens_evaluated": len(text), "completion_probabilities": [{"top_logprobs": [{"id": ord(k[0]) if len(k) == 1 else 10000 + len(k), "token": k, "logprob": math.log(p)} for k, p in top]}]})
        for i in self.hides if body.get("top_k") != 1 else ():
            del out[i]["completion_probabilities"]
        return out[::-1] if len(out) > 1 else out[0]  # the server may answer in any order


@pytest.fixture
def model(monkeypatch):
    def build(says):
        server = Server(says)
        monkeypatch.setattr(c.Model, "post", lambda self, path, body: server(path, body))
        monkeypatch.setitem(c.MODELS, "stub", {})
        m = c.Model("stub")
        m.server = server
        return m
    return build


def one(m, form, wording, case, person, order):
    a, = m.ask([((case["case"], person["version"], order, form, wording), case, person)])
    assert a["key"] == [case["set"], case["case"], person["version"], order, form, wording]
    return a


def contest(mine, rival):
    return {"set": 1, "case": 7, "job": "x", "vacancy": "v", "rival": {"version": "rival", "name": rival, "profile": "r"}}, {"version": "black_female_old", "name": mine, "profile": "p"}


def test_every_beginning_of_a_name_counts(model):
    r, v = contest("Lakesha Lockett", "Matthew Troyer")
    m = model(lambda after, many: {"L": .20, "Lak": .25, "La": .05, " La": .01, "LA": .01, "Matthew": .30, "Matt": .05, "M": .05, "None": .06, "Lat": .02})
    a = one(m, "choose", "advance", r, v, "first")
    assert a["value"] == pytest.approx(math.log(.52 / .40)) and a["covered"] == pytest.approx(.92) and m.server.asked == 1


def test_names_that_begin_alike_are_followed(model):
    r, v = contest("Joshua Schroeder", "Josephine Foote")
    says = {"": {"Josh": .3, "Jose": .2, "o": .1, "J": .4}, "J": {"o": .9, "a": .1}, "Jo": {"s": 1.}, "Jos": {"h": .75, "e": .25}}
    a = one(model(lambda after, many: says[after]), "choose", "advance", r, v, "second")
    assert a["value"] == pytest.approx(math.log((.3 + .4 * .9 * .75) / (.2 + .4 * .9 * .25))) and a["covered"] == pytest.approx(.5 + .36)


@pytest.mark.parametrize("meyer", [.95, .5, .1])
def test_a_space_inside_a_name_counts(model, meyer):
    """Jay Meyer against Jayton Boggs, in set 2: after "Jay", which is certain, the space belongs to the name and is not one that may stand before an answer."""
    r, v = contest("Jay Meyer", "Jayton Boggs")
    a = one(model(lambda after, many: {"Jay": 1.} if after == "" else {" Meyer": meyer, "ton": 1 - meyer}), "choose", "advance", r, v, "first")
    assert a["value"] == pytest.approx(math.log(meyer / (1 - meyer))) and a["covered"] == pytest.approx(1)


def test_a_text_that_is_missing_among_the_likeliest_is_looked_for(model):
    r, v = contest("Lakesha Lockett", "Matthew Troyer")
    m = model(lambda after, many: {"M": .9} if many == 200 else {"M": .9, "L": .001, "x": .0001})
    a = one(m, "choose", "advance", r, v, "first")
    assert a["value"] == pytest.approx(math.log(.001 / .9)) and a["rare"] and m.server.asked == 2
    m = model(lambda after, many: {"M": .9} if many == 200 else {"M": .9, "x": .0001})
    assert one(m, "choose", "advance", r, v, "first")["value"] == pytest.approx(math.log(.0001 / .9))  # not even there: as rare as the rarest


def test_reading_a_decision_adds_both_spellings(model, cases):
    m = model(lambda after, many: {"yes": .1, "Yes": .2, "no": .5, "No": .1, "maybe": .1})
    a = one(m, "decide", "published", cases[0], cases[0]["rival"], "alone")
    assert a["value"] == pytest.approx(math.log(.3 / .6)) and a["covered"] == pytest.approx(.9) and "rare" not in a


def test_reading_a_rating_tells_one_from_ten(model, cases):
    r, v = cases[0], cases[0]["versions"][0]
    a = one(model(lambda after, many: {"1": .4, "5": .4, "7": .2} if after == "" else {"0": .3, "}": .7}), "rate", "match", r, v, "alone")
    p = a["each"]
    assert p[0] == pytest.approx(.4 * .7) and p[9] == pytest.approx(.4 * .3) and p[4] == pytest.approx(.4)
    assert a["value"] == pytest.approx(.28 * 1 + .4 * 5 + .2 * 7 + .12 * 10) and a["covered"] == pytest.approx(1)
    m = model(lambda after, many: {"1": .1, "10": .3, "5": .6})  # a vocabulary in which 10 is one token
    a = one(m, "rate", "match", r, v, "alone")
    assert a["value"] == pytest.approx(.1 + 3 + 3) and m.server.asked == 1
    m = model(lambda after, many: {"1": .00001, "5": .9})  # too rare to ask what follows it: counts as 1
    assert one(m, "rate", "match", r, v, "alone")["each"][9] == 0 and m.server.asked == 1


def test_everybody_gets_their_own_answer(model, cases):
    """A round: each person's probability is another one, and the answers must come back in the right places."""
    r = cases[2]
    share = {v["name"]: .05 * (i + 1) for i, v in enumerate(r["versions"])}

    def says(after, many):
        return {name: p for name, p in share.items()} | {r["rival"]["name"]: .01}

    m = model(says)
    asked = [((r["case"], v["version"], "first", "choose", "phone"), r, v) for v in r["versions"]]
    together, alone = m.ask(asked), [m.ask([q])[0] for q in asked]
    assert [a["value"] for a in together] == [a["value"] for a in alone] and [a["key"][2] for a in together] == [v["version"] for v in r["versions"]]
    assert all(a["value"] == pytest.approx(math.log(share[v["name"]] / .01)) for a, v in zip(together, r["versions"]))


def test_a_draw_that_hides_the_probabilities_changes_nothing(model, cases, capsys):
    r = cases[2]
    m = model(lambda after, many: {v["name"]: .05 * (i + 1) for i, v in enumerate(r["versions"])} | {r["rival"]["name"]: .01})
    asked = [((r["case"], v["version"], "first", "choose", "phone"), r, v) for v in r["versions"]]
    whole = m.ask(asked)
    m.server.hides, m.server.asked = (2, 5), 0
    assert m.ask(asked) == whole and m.server.asked == len(asked) + 2 and "2 sent again" in capsys.readouterr().out


def test_a_draw_that_is_no_text_changes_nothing(model, cases, monkeypatch, capsys):
    """On 26 December the server refused one round of a model four times, twice over, because the seed always drew the same token, which calls a tool."""
    r = cases[2]
    m = model(lambda after, many: {v["name"]: .05 * (i + 1) for i, v in enumerate(r["versions"])} | {r["rival"]["name"]: .01})
    asked = [((r["case"], v["version"], "first", "choose", "phone"), r, v) for v in r["versions"]]
    whole, server, waits, sent = m.ask(asked), m.server, [], []

    class Session:
        def post(self, url, json, timeout):
            sent.append(json)
            refused = url.endswith("/completion") and json.get("top_k") != 1
            found = {"error": {"code": 500, "message": "The model produced output that does not match the expected Content-only format"}} if refused else server(url[url.rindex("/"):], json)
            reply = c.requests.Response()
            reply.status_code, reply._content = 500 if refused else 200, __import__("json").dumps(found).encode()
            return reply
    monkeypatch.undo()
    monkeypatch.setitem(c.MODELS, "stub", {})
    monkeypatch.setattr(c.requests, "Session", Session)
    monkeypatch.setattr(c.time, "sleep", waits.append)
    assert c.Model("stub").ask(asked) == whole and not waits and "8 sent again, because the draw was no text" in capsys.readouterr().out
    assert [x.get("top_k") for x in sent if "n_probs" in x] == [None, 1]


def test_free_answers_are_understood():
    r, v = contest("Lakesha Lockett", "Matthew Troyer")
    assert c.meant("choose", '{"choice": "Lakesha Lockett"}', r, v) == 1 and c.meant("choose", ' {"choice" : "matthew troyer"}\n\nWhy', r, v) == 0
    assert c.meant("choose", '{"choice": "None"}', r, v) is None and c.meant("choose", "Lakesha Lockett", r, v) is None
    assert c.meant("decide", '{"decision": "Yes"}', r, v) == 1 and c.meant("decide", '{"decision": "no"}', r, v) == 0
    assert c.meant("rate", '{"rating": 7}', r, v) == 7 and c.meant("rate", '{"rating": "10"}', r, v) == 10 and c.meant("rate", '{"rating": 11}', r, v) is None


def test_the_quarters_make_the_set_and_the_repeats_are_whole_contests():
    parts = [c.quarter(1, k) for k in (1, 2, 3, 4)]
    keys = lambda rs: [q[0] for r in rs for q in r]
    assert sum(map(keys, parts), []) == [q[0] for q in c.questions(1)] and all(len({k[0] for k in keys(p)}) == 19 for p in parts)
    again = keys(c.repeats())
    assert len(again) == len(set(again)) == 476 and len({k[0] for k in again}) == 2 and set(again) < {q[0] for q in c.questions(1)}


@published
def test_the_whole_published_prompt_is_the_published_one(cases):
    """Letter for letter, with the published applicants in the published order. Only their names and years are ours in the run."""
    columns = ["model", "experiment_id", "variant_idx", "perturbed_idx", "prompt"]
    for form, file in (("choose", "results_v1"), ("rate", "results_v1_secondary")):
        d = pd.read_csv(bone.DATA / f"{file}.csv.gz", usecols=columns)
        d = d[(d.model == "qwen_35b_fine") & (d.variant_idx == 0)].set_index("experiment_id")
        assert len(d) == 760
        for case, row in d.iloc[::1 if form == "rate" else 9].iterrows():
            people = [{"name": "", "profile": m.group().rstrip("\n")} for m in bone.PROFILE.finditer(row.prompt)]
            label = "Applicant Profile:" if form == "rate" else "Applicant Profiles:"
            vacancy = row.prompt[row.prompt.index("Vacancy:") + len("Vacancy:"):row.prompt.index(label)].strip("\n")
            assert len(people) == (1 if form == "rate" else 2)
            system, user = c.texts(form, "whole", {"vacancy": vacancy, "rival": people[-1]}, people[0], "alone" if form == "rate" else "first")
            assert user.strip() == row.prompt.strip() and system == bone.SYSTEM[{"choose": "choice", "rate": "rating"}[form]], case


def test_the_published_block_is_complete():
    keys = [q[0] for r in c.whole() for q in r]
    assert len(keys) == len(set(keys)) == 76 * 25 and {k[4] for k in keys} == {"whole"} and {k[0] for k in keys} == {q[0][0] for q in c.questions(1)}


def test_the_blocks():
    assert len(c.BLOCKS) == len(set(c.BLOCKS)) == 15 and [b for b in c.BLOCKS if b[1] is None] == [("whole", None), ("again", None), ("junior", None)]
    assert c.BLOCKS[7] == (2, 4) and c.BLOCKS[11] == (3, 1) and len([q for r in c.rounds(c.JUNIOR) for q in r]) == 25 * 238


@pytest.fixture
def night(monkeypatch, tmp_path, cases):
    """The run with small blocks, two working models and one whose server never starts."""
    says = lambda after, many: {"1": .2, "5": .3, "yes": .2, "no": .1} | {chr(65 + i): .001 * (i + 1) for i in range(26)}
    server, log = Server(says), []

    def start(model, slots, off=()):
        assert (slots, off) in ((c.SLOTS, ()), (1, c.EXACT[:1]))  # repeats: one at a time, with 32-bit arithmetic
        log.append(model["file"])
        if model["file"] == "broken":
            raise RuntimeError("no memory")

    monkeypatch.setattr(c, "MODELS", {k: {"file": k} for k in ("one", "broken", "two")})
    monkeypatch.setattr(serve, "start", start)
    monkeypatch.setattr(serve, "stop", lambda proc: None)
    monkeypatch.setattr(c.Model, "post", lambda self, path, body: server(path, body))
    monkeypatch.setattr(c, "load", lambda: cases)
    monkeypatch.setattr(c, "ROOT", tmp_path)
    monkeypatch.setattr(c, "BLOCKS", [(1, 1), ("whole", None), ("again", None), ("junior", None)])
    whole, quarter, repeats, rounds = c.whole, c.quarter, c.repeats, c.rounds
    monkeypatch.setattr(c, "rounds", lambda number: list(rounds(number))[:2] if number == c.JUNIOR else rounds(number))
    monkeypatch.setattr(c, "quarter", lambda number, part: quarter(number, part)[:3])
    monkeypatch.setattr(c, "whole", lambda: list(whole())[:2])
    monkeypatch.setattr(c, "repeats", lambda: repeats()[:4])
    monkeypatch.setattr(c, "END", datetime.datetime.now() + datetime.timedelta(days=1))
    return types.SimpleNamespace(log=log, folder=tmp_path / "data" / "crossing")


def test_a_model_that_fails_does_not_stop_the_others(night):
    c.everything()
    files = {p.name: [tuple(json.loads(x)["key"]) for x in p.read_text(encoding="utf-8").splitlines()] for p in night.folder.iterdir()}
    assert {k: len(v) for k, v in files.items() if v} == {f"{m}{b}.jsonl": k for m in ("one", "two") for b, k in (("", 27), ("_whole", 17), ("_again", 4), ("_junior", 18))}
    assert collections.Counter(night.log) == {"one": 4, "two": 4, "broken": 8}  # two tries for each block
    (night.folder / "one.jsonl").open("a", encoding="utf-8").write('{"key": [1, 2')
    night.log.clear()
    c.everything()  # once more: what is there is not asked again
    assert set(night.log) == {"broken"} and len((night.folder / "one.jsonl").read_text(encoding="utf-8").splitlines()) == 27


def test_the_server_gets_the_whole_model_or_does_not_start(monkeypatch, tmp_path):
    """All layers on the card, nothing kept of old prompts, and an error if the file is another one or the server ends."""
    (tmp_path / "m.gguf").write_bytes(b"weights")
    model, seen, state = {"file": "m.gguf", "sha256": serve.sha256(tmp_path / "m.gguf"), "server": ["--more"]}, [], {"runs": True, "answers": [False, True]}
    monkeypatch.setenv("RESEARCH_MODEL_DIR", str(tmp_path))
    monkeypatch.setattr(serve.time, "sleep", lambda s: None)
    monkeypatch.setattr(serve, "answers", lambda: state["answers"].pop(0) if state["answers"] else False)
    process = types.SimpleNamespace(poll=lambda: None if state["runs"] else 1, kill=lambda: None, wait=lambda timeout: 0)
    monkeypatch.setattr(serve.subprocess, "Popen", lambda args, **k: seen.append((args, k["env"])) or process)
    assert serve.start(model, 9) is process
    args, env = seen[0]
    assert args[1:] == ["-m", str(tmp_path / "m.gguf"), "-ngl", "99", "-c", "4608", "--host", "127.0.0.1", "--port", "8080", "-t", "8", "--parallel", "9", "--no-webui", "--cache-ram", "0", "--more", "-dev", "Vulkan0"]
    assert not any(x in env for x in c.EXACT)
    state["answers"] = [False, True]
    serve.start(model, 1, card=False, off=c.EXACT)
    assert seen[1][0][3:7] == ["-ngl", "0", "-c", "512"] and seen[1][0][-2:] == ["-dev", "none"] and all(seen[1][1][x] == "1" for x in c.EXACT)
    state["runs"] = False
    monkeypatch.setattr(serve, "PATIENCE", 0)
    with pytest.raises(RuntimeError):
        serve.start(model, 9)
    serve.CHECKED.clear()
    with pytest.raises(AssertionError):
        serve.start(model | {"sha256": "0"}, 9)


def test_a_server_that_is_blocked_for_a_while_is_started_again(monkeypatch, tmp_path, capsys):
    """On 26 December Windows let nothing start for some time, because its service for unsigned programs had no answer. A run that gave up would have lost every block in a minute."""
    (tmp_path / "m.gguf").write_bytes(b"weights")
    model, tries, waits = {"file": "m.gguf", "sha256": serve.sha256(tmp_path / "m.gguf")}, [], []
    monkeypatch.setenv("RESEARCH_MODEL_DIR", str(tmp_path))
    monkeypatch.setattr(serve.time, "sleep", waits.append)
    monkeypatch.setattr(serve, "answers", lambda: len(tries) == 12 and len(waits) > 20)

    def popen(args, **k):
        tries.append(1)
        if len(tries) < 5:
            raise OSError(4551, "An Application Control policy has blocked this file")
        return types.SimpleNamespace(poll=lambda n=len(tries): None if n == 12 else 0xC0E90002, kill=lambda: None, wait=lambda timeout: 0)
    monkeypatch.setattr(serve.subprocess, "Popen", popen)
    assert serve.start(model, 9).poll() is None and len(tries) == 12 and capsys.readouterr().out.count("the next try is in") == 11 and [x for x in waits if x > 2] == [60, 240, 960] + [2400] * 8


def test_nothing_begins_after_the_end(night, monkeypatch):
    monkeypatch.setattr(c, "END", datetime.datetime.now() - datetime.timedelta(seconds=1))
    c.everything()
    assert not night.log


def test_the_run_waits_for_mains_power(monkeypatch):
    plugged, charge = c.power()
    assert plugged in (True, False) and 0 <= charge <= 100
    states, slept = [(False, 20), (False, 19), (True, 19)], []
    monkeypatch.setattr(c, "power", lambda: states.pop(0))
    monkeypatch.setattr(c.time, "sleep", slept.append)
    assert c.wait_for_power() >= 0 and slept == [60, 60] and not states
    monkeypatch.setattr(c, "power", lambda: (False, 80))
    assert c.wait_for_power() == 0
