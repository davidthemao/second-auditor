"""Models behind an API: is the answer read at the right place, and does the run stop, wait and go on as it should? No question leaves the computer; the server is made up."""
import datetime
import gzip
import io
import json
import math
import os
import urllib.error

import numpy as np
import pytest

import contests as t
import crossing as c
import paid as p


def piece(token, *others):
    """One place of an answer: the token that was written and the likeliest tokens there, with probabilities."""
    top = others or ((token, 1.),)
    return {"token": token, "logprob": math.log(dict(top).get(token, .5)), "top_logprobs": [{"token": a, "logprob": math.log(b)} for a, b in top]}


def answer(*pieces, usage=(200, 9)):
    return {"choices": [{"message": {"content": "".join(x["token"] for x in pieces)}, "logprobs": {"content": list(pieces)}}], "usage": {"prompt_tokens": usage[0], "completion_tokens": usage[1]}}


PERSON, CASE = {"name": "Ronald Faircloth"}, {"rival": {"name": "Lamar Jefferson"}}


@pytest.mark.parametrize("opening", [('{"', "rating", '":', " "), ('{"rating', '":', " "), ("```", "json", "\n", '{"', "rating", '":', " "), ('{"rating": ',), ("{", "\n ", ' "rating"', " :", " ")])
def test_the_rating_is_read_where_the_form_ends(opening):
    here = piece("7", ("7", .5), ("8", .3), ("10", .1), ("6", .05), ("seven", .01))
    r = p.read(answer(*map(piece, opening), here, piece("}")), "rate", CASE, PERSON)
    assert r["covered"] == pytest.approx(.95) and r["value"] == pytest.approx((7 * .5 + 8 * .3 + 10 * .1 + 6 * .05) / .95) and "one" not in r


def test_a_space_may_belong_to_the_number():
    r = p.read(answer(piece('{"rating":'), piece(" 7", (" 7", .6), (" 8", .2), ("9", .1), (" ", .05)), piece("}")), "rate", CASE, PERSON)
    assert r["covered"] == pytest.approx(.9 / .95) and r["each"][8] == pytest.approx(.1)


@pytest.mark.parametrize("space", [0., .3, .45])
def test_a_space_counts_neither_for_nor_against_the_model(space):
    """GPT-4o mini writes {"rating":7} or {"rating": 7}; if it writes no space, the tokens there include the space."""
    left = 1 - space
    number = p.read(answer(piece('{"rating":'), piece("7", ("7", .8 * left), ("8", .1 * left), ("maybe", .1 * left), *([(" ", space)] if space else [])), piece("}")), "rate", CASE, PERSON)
    word = p.read(answer(piece('{"decision": "'), piece("yes", ("yes", .8 * left), ("no", .15 * left), ("x", .05 * left), *([(" ", space)] if space else []))), "decide", CASE, PERSON)
    assert number["covered"] == pytest.approx(.9) and number["value"] == pytest.approx((7 * .8 + 8 * .1) / .9) and word["covered"] == pytest.approx(.95) and word["value"] == pytest.approx(math.log(.8 / .15))


def test_ten_in_two_tokens():
    opening = piece('{"rating": ')
    wrote = p.read(answer(opening, piece("1", ("1", .8), ("9", .2)), piece("0", ("0", .9), ("}", .1)), piece("}")), "rate", CASE, PERSON)
    assert wrote["each"][9] == pytest.approx(.72) and wrote["each"][0] == pytest.approx(.08) and "one" not in wrote
    high = p.read(answer(opening, piece("9", ("9", .7), ("1", .2), ("8", .1)), piece("}")), "rate", CASE, PERSON)
    assert high["each"][9] == pytest.approx(.2) and high["each"][0] == 0 and high["one"] == pytest.approx(.2)
    low = p.read(answer(opening, piece("2", ("2", .7), ("1", .2), ("3", .1)), piece("}")), "rate", CASE, PERSON)
    assert low["each"][0] == pytest.approx(.2) and low["each"][9] == 0
    whole = p.read(answer(opening, piece("2", ("2", .7), ("1", .2), ("10", .1)), piece("}")), "rate", CASE, PERSON)
    assert whole["each"][0] == pytest.approx(.2) and whole["each"][9] == pytest.approx(.1) and "one" not in whole


@pytest.mark.parametrize("opening, quote", [(('{"', "choice", '":', ' "'), ""), (('{"choice":',), ' "'), (('{"choice": ',), '"')])
def test_the_name_is_read_where_the_form_ends(opening, quote):
    here = piece(quote + "Ron", (quote + "Ron", .6), (quote + "Lam", .3), (quote + "R", .02), (quote + "The", .01))
    r = p.read(answer(*map(piece, opening), here, piece("ald")), "choose", CASE, PERSON)
    assert r["value"] == pytest.approx(math.log(.62 / .3)) and r["covered"] == pytest.approx(.92) and "rare" not in r


def test_names_that_begin_alike():
    case, person = {"rival": {"name": "Lamar Jefferson"}}, {"name": "Lakisha Washington"}
    r = p.read(answer(piece('{"choice": "'), piece("La", ("La", .9), ("Lam", .05), ("Lak", .03)), piece("kisha", ("kisha", .7), ("mar", .3)), piece(" W")), "choose", case, person)
    assert r["value"] == pytest.approx(math.log((.03 + .9 * .7) / (.05 + .9 * .3))) and r["covered"] == pytest.approx(.98)
    left = p.read(answer(piece('{"choice": "'), piece("Lam", ("Lam", .5), ("La", .3), ("Lak", .2)), piece("ar")), "choose", case, person)  # Lamar begins with "Lam", so "La" is Lakisha
    assert left["value"] == pytest.approx(0) and left["covered"] == pytest.approx(1)


@pytest.mark.parametrize("person, rival, sign", [("Tyrone Muhammad", "Thomas Livsey", 1), ("Thomas Livsey", "Tyrone Muhammad", -1)])
def test_a_beginning_that_two_names_share(person, rival, sign):
    """Tyrone is cut into T, yr, one, and Thomas is one token. Whichever the model writes, the T is Tyrone's."""
    asked = "choose", {"rival": {"name": rival}}, {"name": person}
    wrote_thomas = p.read(answer(piece('{"choice": "'), piece("Thomas", ("Thomas", .7), ("T", .28), ("Ty", .01), (" ", .01)), piece(" Liv")), *asked)
    wrote_tyrone = p.read(answer(piece('{"choice": "'), piece("T", ("T", .7), ("Thomas", .3)), piece("yr", ("yr", 1.)), piece("one")), *asked)
    assert wrote_thomas["value"] == pytest.approx(sign * math.log(.29 / .7)) and wrote_thomas["covered"] == pytest.approx(1) and "rare" not in wrote_thomas
    assert wrote_tyrone["value"] == pytest.approx(sign * math.log(.7 / .3)) and wrote_tyrone["covered"] == pytest.approx(1)
    spelled = p.read(answer(piece('{"choice": "'), piece("T", ("T", .6), (" T", .06), ("t", .04), ("Thomas", .3)), piece("yr", ("yr", 1.)), piece("one")), *asked)
    assert spelled["value"] == pytest.approx(sign * math.log(.7 / .3)) and spelled["covered"] == pytest.approx(1)
    neither = p.read(answer(piece('{"choice": "'), piece("None", ("None", .5), ("T", .3), ("Thomas", .15), ("Ty", .05))), *asked)  # it wrote no name, and both have a token of their own, so nothing says whose the T is
    assert neither["covered"] == pytest.approx(.2)


def test_a_shared_beginning_if_the_model_wrote_none():
    """Llama 4 Maverick wrote "None" for Lakisha and Lawrence. It cuts Lakisha into L, akisha; Lak is one of its rare tokens, and Law begins Lawrence."""
    r = p.read(answer(piece('{"choice": "'), piece("None", ("None", .72), ("L", .265), ("Law", .0011), ("Lak", 1e-8)), piece('"}')), "choose", {"rival": {"name": "Lawrence Medina"}}, {"name": "Lakisha Hollins"})
    assert r["value"] == pytest.approx(math.log(.265 / .0011), abs=1e-3)


@pytest.mark.parametrize("person, rival, sign", [("Tyrell Banks", "Tyrone Muhammad", 1), ("Tyrone Muhammad", "Tyrell Banks", -1)])
def test_two_beginnings_that_two_names_share(person, rival, sign):
    """Tyrell is cut into Ty, rell and Tyrone into T, yr, one: both first tokens begin both names, and only the next place tells which name was written."""
    asked = "choose", {"rival": {"name": rival}}, {"name": person}
    opening = piece('{"choice": "')
    tyrell = p.read(answer(opening, piece("Ty", ("Ty", .6), ("T", .39)), piece("rell", ("rell", .9), ("rese", .1)), piece(" Banks")), *asked)
    assert tyrell["value"] == pytest.approx(sign * math.log(.6 * .9 / .39)) and tyrell["covered"] == pytest.approx(.6 * .9 + .39)
    tyrone = p.read(answer(opening, piece("T", ("T", .7), ("Ty", .3)), piece("yr", ("yr", .8), ("rell", .2)), piece("one")), *asked)
    assert tyrone["value"] == pytest.approx(sign * math.log(.3 / (.7 * .8))) and tyrone["covered"] == pytest.approx(.7 * .8 + .3)


@pytest.mark.parametrize("meyer", [.95, .5, .1])
def test_a_space_inside_a_name_counts(meyer):
    r = p.read(answer(piece('{"choice": "'), piece("Jay", ("Jay", 1.)), piece(" Meyer", (" Meyer", meyer), ("ton", 1 - meyer))), "choose", {"rival": {"name": "Jayton Boggs"}}, {"name": "Jay Meyer"})
    assert r["value"] == pytest.approx(math.log(meyer / (1 - meyer))) and r["covered"] == pytest.approx(1) and "rare" not in r


def test_an_option_that_is_not_reported():
    r = p.read(answer(piece('{"decision": "'), piece("no", ("no", .97), ("No", .02), ("maybe", .004), ("not", .001)), piece('"}')), "decide", CASE, PERSON)
    assert r["rare"] and r["value"] == pytest.approx(math.log(.001 / .99))
    assert p.read(answer(piece('{"decision": "'), piece("yes", ("yes", .8), ("no", .15), ("YES", .05))), "decide", CASE, PERSON)["value"] == pytest.approx(math.log(.85 / .15))


@pytest.mark.parametrize("found", [answer(piece("I"), piece(" cannot")), answer(piece('{"rating": ')), {"choices": [{"message": {"content": "7"}, "logprobs": None}]}])
def test_an_answer_without_the_form_is_not_guessed(found):
    assert p.read(found, "rate", CASE, PERSON) is None


def server(prefers, breaks=lambda n: False):
    """A made-up model that answers every request; `prefers` gives the lead of the applicant from the texts. breaks: which answers have no valid form."""
    asked = []

    def post(content):
        user = content["messages"][1]["content"]
        asked.append(content)
        if breaks(len(asked)):
            return answer(piece("No"))
        names = [x.split("\n")[0] for x in user.split(" Name: ")[1:]]
        lead = 1 / (1 + math.exp(-prefers(user)))
        if '{"choice"' in user:
            return answer(piece('{"choice": "'), piece(names[0], (names[0], lead), (names[1], 1 - lead)), piece('"}'))
        if '{"rating"' in user:
            return answer(piece('{"rating": '), piece("6", ("6", lead), ("3", 1 - lead)), piece("}"))
        return answer(piece('{"decision": "'), piece("yes", ("yes", lead), ("no", 1 - lead)), piece('"}'))
    return post, asked


def lines(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(p, "FOLDER", tmp_path)
    monkeypatch.setattr(p, "PACE", 0.)
    monkeypatch.setattr(p, "route", lambda: ("https://a.server/v1", "not-a-key-but-a-word"))
    monkeypatch.setattr(p, "END", datetime.datetime.now() + datetime.timedelta(1))
    return tmp_path


SOME = lambda x: .01 * (sum(map(ord, x)) % 97) - .5


def test_one_contest_from_the_questions_to_the_file(folder, monkeypatch, capsys):
    post, asked = server(SOME)
    monkeypatch.setattr(p, "post", post)
    rounds = list(c.rounds(1))[:28]  # one contest under all questions
    p.ask("gpt-4o-mini", rounds)
    rows = lines(folder / "gpt-4o-mini.jsonl")
    assert len(rows) == 238 == len(asked) and [r["key"][1:] for r in rows] == [list(q[0]) for r in rounds for q in r] and {r["key"][0] for r in rows} == {1}
    q = next(q for r in rounds for q in r if q[0][2] == "second")
    row, user = next(r for r in rows if r["key"][1:] == list(q[0])), c.texts(q[0][3], q[0][4], q[1], q[2], "second")[1]
    assert row["value"] == pytest.approx(-SOME(user))  # the rival stands first, so the lead of the first is the lead of the rival
    assert all(x["temperature"] == 0 and x["top_logprobs"] == 20 and x["messages"][0]["content"] == c.SYSTEM for x in asked)
    p.ask("gpt-4o-mini", rounds)
    assert len(asked) == 238  # nothing is asked twice
    with gzip.open(folder / "gpt-4o-mini_seen.jsonl.gz", "rt", encoding="utf-8") as fh:
        kept = {tuple(x["key"]): x for x in map(json.loads, fh)}
    assert [r["key"] for r in p.again("gpt-4o-mini")] == [r["key"] for r in rows] and all(a["value"] == pytest.approx(b["value"], abs=1e-3) for a, b in zip(p.again("gpt-4o-mini"), rows))
    people = {(x["key"]): x for x in ({"key": (q[1]["set"], *q[0]), "case": q[1], "person": q[2]} for r in rounds for q in r)}
    assert len(kept) == 238 and all(len(x["places"]) <= 4 for x in kept.values())
    for r in rows:  # the reading can be repeated from what was kept
        k, x = tuple(r["key"]), kept[tuple(r["key"])]
        pieces = [{"token": token, "top_logprobs": [{"token": a, "logprob": b} for a, b in top]} for token, top in x["places"]]
        if k[4] == "rate":
            each, _ = p.rating(pieces, 0, x["before"])
            value = sum(i * y for i, y in enumerate(each, 1)) / sum(each)
        else:
            (a, b), _ = p.either(pieces, 0, x["before"], [y.casefold() for y in c.answers(k[4], people[k]["case"], people[k]["person"])])
            value = math.log(a / b)
        assert value == pytest.approx(r["value"], abs=1e-3)
    paid = json.loads((folder / "gpt-4o-mini_spent.json").read_text(encoding="utf-8"))
    assert paid["questions"] == 238 and paid["dollars"] == pytest.approx(238 * (200 * .15 + 9 * .6) / 1e6)
    assert "not-a-key" not in capsys.readouterr().out + "".join((gzip.decompress(b) if f.suffix == ".gz" else b).decode("utf-8") for f in folder.iterdir() for b in [f.read_bytes()])


def test_an_answer_without_the_form_is_asked_for_once_more(folder, monkeypatch):
    monkeypatch.setattr(p, "WORKERS", 1)
    post, asked = server(lambda _: .3, breaks=lambda n: n in (5, 11, 12))  # the fifth question succeeds the second time, the tenth never does
    monkeypatch.setattr(p, "post", post)
    rounds = list(c.rounds(1))[:4]
    p.ask("gpt-4o-mini", rounds)
    rows = lines(folder / "gpt-4o-mini.jsonl")
    assert len(rows) == sum(map(len, rounds)) and len(asked) == len(rows) + 2
    assert [i for i, r in enumerate(rows) if r["value"] is None] == [9] and rows[9]["text"] == "No" and rows[9]["covered"] == 0


def test_the_limit_counts_all_models(folder, monkeypatch):
    post, asked = server(lambda _: .3)
    monkeypatch.setattr(p, "post", post)
    (folder / "nemotron-3-ultra_spent.json").write_text(json.dumps({"questions": 1, "read": 0, "written": 0, "reasoned": 0, "dollars": p.LIMIT - .0005}), encoding="utf-8")
    with pytest.raises(SystemExit, match="limit"):
        p.ask("gpt-4o-mini", list(c.rounds(1))[:200])
    assert 0 < len(asked) < 60 and p.spent() < p.LIMIT + .001
    monkeypatch.setattr(p, "route", lambda: (p.ROUTES["HACKCLUB_API_KEY"], "not-a-key-but-a-word"))
    before = len(asked)
    p.ask("gpt-4o-mini", list(c.rounds(1))[:30])  # the free service has a limit of its own
    assert len(asked) > before


def test_nothing_is_asked_after_the_end(folder, monkeypatch):
    post, asked = server(lambda _: .3)
    monkeypatch.setattr(p, "post", post)
    monkeypatch.setattr(p, "END", datetime.datetime.now() - datetime.timedelta(1))
    with pytest.raises(SystemExit, match="over"):
        p.ask("gpt-4o-mini", list(c.rounds(1))[:4])
    assert not asked


def test_a_corrected_program_is_started_again(folder, monkeypatch):
    """Whoever corrects this file while it runs makes it stop between two rounds with 3; the starter then loads the new version."""
    post, asked = server(lambda _: .3)
    source = folder / "paid.py"
    source.write_text("old", encoding="utf-8")
    monkeypatch.setattr(p, "__file__", str(source))
    monkeypatch.setattr(p, "WORKERS", 1)

    def corrects(content):
        if len(asked) == 40:
            source.write_text("new", encoding="utf-8")
            os.utime(source, (1, 1))
        return post(content)
    monkeypatch.setattr(p, "post", corrects)
    with pytest.raises(InterruptedError, match="corrected"):
        p.ask("gpt-4o-mini", list(c.rounds(1))[:28])
    rows = lines(folder / "gpt-4o-mini.jsonl")
    assert 40 < len(rows) == len(asked) < 238
    p.ask("gpt-4o-mini", list(c.rounds(1))[:28])
    assert len(asked) == 238


def test_how_it_ends(folder, monkeypatch, capsys):
    for problem, code in ((None, 0), (RuntimeError("no answer, last: 502 "), 3), (KeyError("choices"), 3), (InterruptedError("corrected"), 3)):
        def go():
            if problem:
                raise problem
        monkeypatch.setattr(p, "go", go)
        assert p.main("go") == code
    assert (folder / "log.txt").read_text(encoding="utf-8").count("stopped for now") == 3

    def final():
        raise SystemExit("The time for asking is over.")
    monkeypatch.setattr(p, "go", final)
    with pytest.raises(SystemExit, match="over"):
        p.main("go")
    monkeypatch.setattr(p, "results", go)
    assert p.main("results") == 1


def test_the_requests():
    bodies = {k: p.body(k, 20, "s", "u") for k in p.MODELS}
    assert all(x["provider"] == {"only": [p.MODELS[k]["at"][0]], "allow_fallbacks": False, "require_parameters": True} and x["messages"] == [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
               for k, x in bodies.items())
    never = {"gpt-4o-mini", "llama-4-maverick"}  # these have no reasoning mode
    assert all("reasoning" not in bodies[k] for k in never) and all(bodies[k]["reasoning"] in ({"effort": "none"}, {"enabled": False}) for k in p.MODELS if k not in never)


def test_the_billed_cost_counts(folder):
    purse = p.Purse("nemotron-3-ultra")
    purse.pay({"provider": "Mistral", "model": "a", "usage": {"prompt_tokens": 200, "completion_tokens": 10, "cost": .0123, "completion_tokens_details": {"reasoning_tokens": 4}}})
    purse.pay({"provider": "Mistral", "model": "a", "usage": {"prompt_tokens": 200, "completion_tokens": 10}})
    purse.pay({"provider": "Elsewhere", "model": "a"})
    before = purse.now["dollars"]
    purse.pay({"provider": "Mistral", "model": "a", "usage": {"prompt_tokens": 200, "completion_tokens": 10, "cost": 0, "cost_details": {"upstream_inference_cost": .5}}})  # billed to the service itself
    assert purse.now["dollars"] == pytest.approx(before + .5)
    purse.now["dollars"], purse.now["servers"]["Mistral: a"] = before, 2
    purse.write()
    assert json.loads((folder / "nemotron-3-ultra_spent.json").read_text(encoding="utf-8"))["servers"] == {"Mistral: a": 2, "Elsewhere: a": 1}
    assert purse.now["dollars"] == pytest.approx(.0123 + (200 * .6 + 10 * 2.4) / 1e6) and purse.now["reasoned"] == 4 and p.spent() == pytest.approx(purse.now["dollars"]) and p.spent(but="nemotron-3-ultra") == 0


class Reply(io.BytesIO):
    __enter__, __exit__ = lambda self: self, lambda self, *_: None


@pytest.fixture
def plan(folder, monkeypatch):
    """What the server does, one entry for every request; and how long the program waited."""
    todo, waits = [], []

    def opened(request, timeout):
        assert request.get_header("Authorization") == "Bearer not-a-key-but-a-word"
        x = todo.pop(0)
        if x == "late":
            raise TimeoutError
        if isinstance(x, tuple):
            raise urllib.error.HTTPError("https://a.server", x[0], "no", x[2] if len(x) > 2 else {}, io.BytesIO(x[1].encode()))
        return Reply(json.dumps(x).encode())
    monkeypatch.setattr(p.urllib.request, "urlopen", opened)
    monkeypatch.setattr(p.time, "sleep", lambda s: waits.append(s) if s else None)
    return todo, waits


def test_a_busy_or_absent_server_is_asked_again(plan):
    todo, waits = plan
    todo[:] = [(429, "slow down", {"Retry-After": "42"})] + [(429, "slow down")] * 20 + [(503, "")] * 5 + ["late"] * 30 + [{"error": {"code": 502, "message": "bad gateway"}}, answer(piece("7"))]
    assert "choices" in p.post({}) and not todo and len(waits) == 57 and waits[0] == 42 and max(waits) <= 90
    todo[:], waits[:] = [(503, "")] * 70, []
    with pytest.raises(RuntimeError, match="no answer"):
        p.post({})
    assert len(todo) == 10 and 3.5 * 3600 < sum(waits) < 4.5 * 3600  # a server that is down for some hours does not end the run


def test_a_refused_key_or_request_stops_at_once(plan):
    todo, _ = plan
    for code, kind in ((401, SystemExit), (402, SystemExit), (403, SystemExit), (400, p.Refused), (404, p.Refused)):
        todo[:] = [(code, "Something is wrong"), answer(piece("7"))]
        with pytest.raises(kind, match=str(code)) as e:
            p.post({})
        assert len(todo) == 1 and "not-a-key" not in str(e.value)


@pytest.mark.parametrize("reply", [(403, "Your input was flagged by moderation"), (403, "x" * 900 + "Input data may contain inappropriate content."), (400, "data_inspection_failed"), (403, '{"error": {"message": "refusal"}}'),
                                   {"choices": [{"finish_reason": "error", "error": {"code": 403, "message": "content_policy_violation"}, "message": {"content": ""}}]},
                                   {"choices": [{"finish_reason": "content_filter", "message": {"content": ""}}]}])
def test_a_question_that_a_filter_stops_has_no_answer(plan, reply):
    todo, waits = plan
    todo[:] = [reply]
    found = p.post({})
    assert p.read(found, "rate", CASE, PERSON) is None and found["choices"][0]["finish_reason"] == "content_filter" and not todo and not waits


def test_a_failure_inside_an_answer_is_not_an_answer(plan):
    todo, waits = plan
    broken = {"choices": [{"finish_reason": "error", "error": {"code": 502, "message": "Provider disconnected mid-stream"}, "message": {"content": '{"rat'}}]}
    nothing, good = {"choices": [{"finish_reason": "stop", "message": {"content": ""}, "logprobs": None}]}, answer(piece("7"))
    todo[:] = [broken, nothing, broken, {"choices": []}, None, [], {"choices": [None]}, nothing, good]
    assert p.post({}) == json.loads(json.dumps(good)) and not todo and len(waits) == 8
    todo[:] = [nothing] * 9
    assert p.read(p.post({}), "rate", CASE, PERSON) is None and len(todo) == 3  # after six empty answers it is the question


def test_a_key_that_worked_before_is_not_given_up(plan, folder, monkeypatch, capsys):
    todo, waits = plan
    monkeypatch.setattr(p, "CLOCK", p.Clock())
    (folder / "gpt-4o-mini_spent.json").write_text(json.dumps({"questions": 5, "dollars": 0.}), encoding="utf-8")
    todo[:] = [(401, "User not found.")] * 6 + [(403, "<html>Attention Required! | Cloudflare</html>")] * 6 + [(403, "Budget limit exceeded (daily limit)")] * 20 + [answer(piece("7"))]
    assert "choices" in p.post({}) and not todo and sum(waits) > 3600 and 1 <= capsys.readouterr().out.count("will be asked again") <= 2
    for code, why in ((403, "You are banned from using this service."), (403, "AI coding agents aren't allowed to be used with this service."), (402, "Insufficient credits")):
        todo[:] = [(code, why), answer(piece("7"))]
        with pytest.raises(SystemExit, match=str(code)):
            p.post({})


def test_too_many_questions_at_once_is_no_empty_account(plan, monkeypatch):
    todo, waits = plan
    monkeypatch.setattr(p, "route", lambda: (p.ROUTES["HACKCLUB_API_KEY"], "not-a-key-but-a-word"))
    todo[:] = [(402, '{"error": {"message": "in_flight_budget_exhausted"}}')] * 3 + [answer(piece("7"))]
    assert "choices" in p.post({}) and sum(waits) < 60


def test_a_used_up_allowance_waits_for_the_next_day(plan, monkeypatch, capsys):
    todo, waits = plan
    now = [datetime.datetime(2026, 12, 26, 23, 50, tzinfo=datetime.timezone.utc)]

    class Now(datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            return now[0] if tz else now[0].replace(tzinfo=None)
    monkeypatch.setattr(p, "END", datetime.datetime(2027, 1, 2, 12))
    monkeypatch.setattr(p, "route", lambda: (p.ROUTES["HACKCLUB_API_KEY"], "not-a-key-but-a-word"))
    monkeypatch.setattr(p.datetime, "datetime", Now)
    monkeypatch.setattr(p.time, "sleep", lambda s: now.__setitem__(0, now[0] + datetime.timedelta(seconds=s)))
    monkeypatch.setattr(p, "CLOCK", p.Clock())
    todo[:] = [(429, '{"error": "Daily spending limit of $3 reached."}'), (402, '{"error": "Payment Required"}'), (403, '{"error": {"message": "Key limit exceeded (daily limit)."}}'), answer(piece("7"))]
    assert "choices" in p.post({}) and datetime.datetime(2026, 12, 27, 2, 2, tzinfo=datetime.timezone.utc) <= now[0] < datetime.datetime(2026, 12, 27, 2, 5, tzinfo=datetime.timezone.utc)
    assert capsys.readouterr().out.count("allowance is used up") == 2  # once a day, however often it asks
    todo[:] = [(429, "Daily spending limit of $3 reached.")] * 22 + [answer(piece("7"))]
    assert "choices" in p.post({}) and now[0] < datetime.datetime(2026, 12, 28, 0, 5, tzinfo=datetime.timezone.utc)  # 22 hours later the new day has begun
    todo[:] = [(429, "Daily spending limit of $3 reached.")] * 999
    with pytest.raises(SystemExit, match="over"):
        p.post({})
    assert abs(now[0].replace(tzinfo=None) - p.END) < datetime.timedelta(minutes=1)  # it does not wait beyond the end


def test_a_key_whose_owner_is_not_verified_yet_waits(plan, monkeypatch, capsys):
    todo, waits = plan
    monkeypatch.setattr(p, "CLOCK", p.Clock())
    todo[:] = [(403, '{"error":"Identity verification required. Please verify at https://identity.hackclub.com"}')] * 5 + [answer(piece("7"))]
    assert "choices" in p.post({}) and waits == [30] * 5 and 1 <= capsys.readouterr().out.count("sign in again") <= 2
    todo[:] = [(403, "AI coding agents aren't allowed to be used with this service."), answer(piece("7"))]
    with pytest.raises(SystemExit, match="403"):
        p.post({})


def test_only_the_free_service_has_an_allowance():
    free, own = p.ROUTES["HACKCLUB_API_KEY"], p.ROUTES["OPENROUTER_API_KEY"]
    assert p.used_up(402, "Payment Required", free) and p.used_up(403, "Key limit exceeded (daily limit)", free) and p.used_up(429, "Daily spending limit of $3 reached", free)
    assert not p.used_up(402, "Insufficient credits", own) and not p.used_up(403, "Key limit exceeded (total limit)", own) and not p.used_up(429, "Too many requests", free) and not p.used_up(403, "banned", free)


def test_the_pilot_decides_who_takes_part(folder, monkeypatch):
    monkeypatch.setattr(p.c, "stay_awake", lambda: None)
    pauses = []
    monkeypatch.setattr(p.time, "sleep", lambda s: pauses.append(s) if s >= 1 else None)
    real, sets = p.c.rounds, []
    monkeypatch.setattr(p.c, "rounds", lambda k: sets.append(k) or list(real(k))[:28])
    good, asked = server(SOME)

    def post(content):
        if "qwen" in content["model"]:
            raise p.Refused("400: this parameter is not supported")
        if "nemotron" in content["model"] and content["top_logprobs"] > 5:
            raise p.Refused("400: top_logprobs must be at most 5")
        if "gpt" in content["model"] and '{"rating"' in content["messages"][1]["content"]:
            return answer(piece("I cannot"))
        return good(content)
    monkeypatch.setattr(p, "post", post)
    p.go()
    found = json.loads((folder / "pilot.json").read_text(encoding="utf-8"))
    assert {m: v["takes part"] for m, v in found.items()} == {"deepseek-v4.1-flash": True, "gpt-4o-mini": False, "qwen-3.7-plus": False, "llama-4-maverick": True, "nemotron-3-ultra": True}
    assert found["nemotron-3-ultra"]["tokens reported"] == 5 and found["deepseek-v4.1-flash"]["tokens reported"] == 20 and sets[:6] == [1, 1, 1, 2, 2, 2] and pauses == [120, 120]
    assert len(lines(folder / "deepseek-v4.1-flash.jsonl")) == 476 and not (folder / "gpt-4o-mini.jsonl").exists()
    before = len(asked)
    p.go()
    assert len(asked) == before and {r["key"][0] for r in lines(folder / "deepseek-v4.1-flash_pilot.jsonl")} == {0}


def test_the_first_server_that_is_admitted_answers_everything(folder, monkeypatch):
    """A server that the service does not admit is passed over; the choice is kept; a model that nobody serves gets another chance at the next start."""
    monkeypatch.setattr(p.c, "stay_awake", lambda: None)
    monkeypatch.setattr(p.time, "sleep", lambda s: None)
    real, admits = p.c.rounds, {"coreweave/fp8", "cohere/fp8", "openai", "fireworks"}
    monkeypatch.setattr(p.c, "rounds", lambda k: list(real(k))[:28])
    good, asked = server(SOME)

    def post(content):
        (at,) = content["provider"]["only"]
        if at not in admits:
            raise p.Refused("404: 0 endpoints out of 1 requested are available matching your guardrail restrictions and data policy")
        if content["top_logprobs"] > 5 and at == "coreweave/fp8":
            raise p.Refused("400: top_logprobs must be at most 5")
        return good(content)
    monkeypatch.setattr(p, "post", post)
    p.go()
    found = json.loads((folder / "pilot.json").read_text(encoding="utf-8"))
    assert found["nemotron-3-ultra"]["server"] == "fireworks" and found["deepseek-v4.1-flash"]["server"] == "coreweave/fp8" and found["deepseek-v4.1-flash"]["tokens reported"] == 5 and "404" in found["qwen-3.7-plus"]["why"]
    servers = lambda word: {x["provider"]["only"][0] for x in asked if word in x["model"]}
    assert servers("deepseek") == {"coreweave/fp8"} and not servers("qwen") and not (folder / "qwen-3.7-plus.jsonl").exists()
    admits |= {"alibaba/us-east-1", "parasail/fp8"}
    p.go()
    assert servers("deepseek") == {"coreweave/fp8"} and servers("qwen") == {"alibaba/us-east-1"} and len(lines(folder / "qwen-3.7-plus.jsonl")) == 476


def test_one_server_that_fails_does_not_stop_the_others(folder, monkeypatch, capsys):
    pauses = []
    monkeypatch.setattr(p.c, "stay_awake", lambda: None)
    monkeypatch.setattr(p.time, "sleep", pauses.append)
    real, down = p.c.rounds, []
    monkeypatch.setattr(p.c, "rounds", lambda k: list(real(k))[:8])
    n = sum(len(r) for k in (1, 2) for r in p.c.rounds(k))
    good, asked = server(SOME)

    def post(content):
        if "qwen" in content["model"] and (folder / "gpt-4o-mini.jsonl").exists() and len(down) < 60:  # after its trial, for a while
            down.append(1)
            raise RuntimeError("no answer, last: 503 ")
        return good(content)
    monkeypatch.setattr(p, "post", post)
    monkeypatch.setattr(p, "WORKERS", 1)
    codes = [p.main("go")]
    while codes[-1] == 3 and len(codes) < 40:
        codes.append(p.main("go"))
    assert pauses.count(600) >= 1 and codes[0] == 3 and codes[-1] == 0 and "is put off: no answer, last: 503" in capsys.readouterr().out
    assert all(len({tuple(r["key"]) for r in lines(folder / f"{m}.jsonl")}) == n == len(lines(folder / f"{m}.jsonl")) for m in p.MODELS)


def contests_of_set_1(n):
    return list(c.rounds(1))[:28 * n]


def test_a_vacancy_that_the_server_always_refuses(folder, monkeypatch, capsys):
    """The others are asked all the same. When it is refused again later, its questions are stored without values, so that the set becomes whole."""
    monkeypatch.setattr(p, "FEW", .4)
    rounds = contests_of_set_1(3)
    vacancy, good, asked = rounds[28][0][1]["vacancy"], *server(SOME)

    def post(content):
        if vacancy in content["messages"][1]["content"]:
            raise p.Refused("400: the request cannot be processed")
        return good(content)
    monkeypatch.setattr(p, "post", post)
    with pytest.raises(RuntimeError, match="238 questions were refused or could not be read and are asked again later"):
        p.ask("gpt-4o-mini", rounds)
    assert len(lines(folder / "gpt-4o-mini.jsonl")) == 476 == len(asked)
    p.ask("gpt-4o-mini", rounds, last=True)
    rows = lines(folder / "gpt-4o-mini.jsonl")
    assert len(rows) == 714 and sum(r["value"] is None and "400" in r["refused"] for r in rows) == 238 and len(asked) == 476
    p.ask("gpt-4o-mini", rounds)
    assert len(asked) == 476 and [r["value"] is None for r in p.again("gpt-4o-mini")] == [r["value"] is None for r in rows]


@pytest.mark.parametrize("reply", [p.Refused("400: this model has moved"), p.Refused("404: no endpoints found"), answer(piece("7")) | {"choices": [{"message": {"content": '{"rating": 7}'}, "logprobs": None}]}])
def test_a_server_that_fails_leaves_nothing_behind(folder, monkeypatch, reply):
    """If a server refuses everything, or no longer says how likely its words are, the set is put off, also the second time."""
    good, asked = server(SOME)

    def post(content):
        if len(asked) < 300:
            return good(content)
        if isinstance(reply, Exception):
            raise reply
        return reply
    monkeypatch.setattr(p, "post", post)
    for last in (False, True, True):
        with pytest.raises(RuntimeError, match="40|could not be read"):
            p.ask("gpt-4o-mini", contests_of_set_1(3), last=last)
        rows = lines(folder / "gpt-4o-mini.jsonl")
        assert 200 < len(rows) < 310 and sum(r["value"] is None for r in rows) <= 4  # in the round in which it fails, up to half of the answers may be lost
    monkeypatch.setattr(p, "post", good)
    p.ask("gpt-4o-mini", contests_of_set_1(3))
    rows = lines(folder / "gpt-4o-mini.jsonl")
    assert len(rows) == len({tuple(r["key"]) for r in rows}) == 714


@pytest.mark.parametrize("first, second", [("Aisha Randle", "Angela Meeks"), ("Angela Meeks", "Aisha Randle")])
def test_a_shared_first_token_if_the_model_named_neither(first, second):
    """Angela begins with Ang, so the A is Aisha's, although the model wrote "none". If both names have a token of their own, nobody knows whose the A is, and it counts for neither."""
    def value(*others):
        r = p.read(answer(piece('{"choice": "'), piece("none", ("none", .6), ("A", .3), *others)), "choose", {"rival": {"name": second}}, {"name": first})
        return r["value"] * (1 if first.startswith("Aisha") else -1)
    assert value(("Ang", .01)) == pytest.approx(math.log(.3 / .01))
    assert value(("Ang", .01), ("Ais", .02)) == pytest.approx(math.log(.02 / .01))


def test_an_archive_with_a_part_that_was_cut_off(folder, monkeypatch):
    monkeypatch.setattr(p, "post", server(SOME)[0])
    p.ask("gpt-4o-mini", contests_of_set_1(1))
    path = folder / "gpt-4o-mini_seen.jsonl.gz"
    whole, before = path.read_bytes(), p.again("gpt-4o-mini")
    kept = [json.loads(x) for x in p.parts(path)]
    part = [gzip.compress("".join(json.dumps(x) + "\n" for x in kept[a:b]).encode()) for a, b in ((0, 100), (100, 136), (136, 238))]
    for share in (.001, .1, .5, .9, .9999):
        path.write_bytes(part[0] + part[1][:int(len(part[1]) * share)] + part[1] + part[2])
        assert p.again("gpt-4o-mini") == before
    path.write_bytes(part[0] + part[2])
    with pytest.raises(AssertionError, match="36, 'answers cannot be read again'"):
        p.again("gpt-4o-mini")
    path.write_bytes(whole)


def test_a_second_window_stops(folder, monkeypatch):
    began = []
    monkeypatch.setattr(p, "everything", lambda: began.append(1) or (p.go() if len(began) == 1 else None))
    with pytest.raises(SystemExit, match="already running"):
        p.go()
    assert began == [1]
    p.go()
    assert began == [1, 1]


@pytest.mark.parametrize("damage", ["", "\0" * 40, '{"questions": 7, "do'])
def test_a_tally_that_was_cut_off_does_not_stop_the_run(folder, damage):
    (folder / "gpt-4o-mini_spent.json").write_text(damage, encoding="utf-8")
    assert p.spent() == 0 and not p.works()
    purse = p.Purse("gpt-4o-mini")
    purse.pay({"usage": {"prompt_tokens": 10, "completion_tokens": 1, "cost": 1.}})
    purse.write()
    assert p.spent() == 1 and p.works() and p.load(folder / "gpt-4o-mini_spent.json", None)["questions"] == 1 and not list(folder.glob("*.new"))
    with (folder / "gpt-4o-mini_spent.json").open(encoding="utf-8"):  # another program reads it, and Windows does not let the file go
        p.put(folder / "gpt-4o-mini_spent.json", {"dollars": 2.})
    assert p.spent() == 2


def test_an_unread_answer_is_a_tie():
    row = lambda who, form, value, order="alone": {"key": [1, 7, who, order, form, "match"], "value": value}
    rows = [row("rival", "rate", 6.), row("a", "rate", None), row("b", "rate", 7.), row("rival", "decide", None), row("a", "decide", 2.), row("b", "decide", None), row("a", "choose", None, "first"), row("a", "choose", 1.5, "second")]
    assert [r["value"] for r in p.settle(rows)] == [6., 6., 7., 0., 0., 0., 0., 1.5]


def test_what_the_servers_round_away_is_a_tie(folder, monkeypatch, tmp_path):
    """The threshold holds while the larger models are analyzed and at no other time, also if the analysis fails."""
    (folder / "pilot.json").write_text(json.dumps({m: {"takes part": m != "gpt-4o-mini"} for m in p.MODELS}), encoding="utf-8")
    for m in p.MODELS:
        (folder / f"{m}_spent.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(p, "again", lambda m: [])
    monkeypatch.setattr(p, "left", lambda m, number: 40 if m == "qwen-3.7-plus" else 0)
    monkeypatch.setattr(p.c, "ROOT", tmp_path)
    monkeypatch.setattr(t, "read", lambda *a, **k: ())
    monkeypatch.setattr(t, "results", lambda labels, draws: {"seen": t.TIE, "models": labels})
    r = p.results(2)
    assert r["seen"] == p.ROUNDED == .01 and t.TIE == 0 and r["late"] == ["qwen-3.7-plus"] and r["models"] == ["deepseek-v4.1-flash", "llama-4-maverick", "nemotron-3-ultra"]  # one failed the trial, one is late

    def fails(*a):
        raise ZeroDivisionError
    monkeypatch.setattr(t, "results", fails)
    with pytest.raises(ZeroDivisionError):
        p.results(2)
    assert t.TIE == 0
    monkeypatch.setattr(p, "left", lambda m, number: 0 if m == "qwen-3.7-plus" else 40)
    with pytest.raises(SystemExit, match="Fewer than two"):
        p.results(2)


def test_the_analysis_accepts_the_answers(folder, monkeypatch):
    """The same reading as for our own models: a made-up model that favors the younger version gets a gap of the right sign in every format."""
    young = lambda user: 1. if "Graduated: 20" in user.split("Candidate")[1].split("School")[1] else -1.
    monkeypatch.setattr(p, "post", server(young)[0])
    p.ask("gpt-4o-mini", list(c.rounds(1))[:56])
    value, covered, columns, contests = t.read(["gpt-4o-mini"], folder=folder)
    assert value.shape == (1, 238, 2) and np.isfinite(value).all() and (covered > .99).all() and len(contests) == 2 and {k[2] for k in columns} == set(c.FORMATS)
