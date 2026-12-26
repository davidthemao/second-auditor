"""Models behind an API: is the answer read at the right place, and does the run stop, wait and go on as it should? No question leaves the computer; the server is made up."""
import datetime
import io
import json
import math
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
    assert r["covered"] == pytest.approx(.9) and r["each"][8] == pytest.approx(.1)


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
    left = p.read(answer(piece('{"choice": "'), piece("Lam", ("Lam", .5), ("La", .3), ("Lak", .2)), piece("ar")), "choose", case, person)  # it did not write "La", so nobody knows how that would go on
    assert left["value"] == pytest.approx(math.log(.2 / .5)) and left["covered"] == pytest.approx(.7)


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
    paid = json.loads((folder / "gpt-4o-mini_spent.json").read_text(encoding="utf-8"))
    assert paid["questions"] == 238 and paid["dollars"] == pytest.approx(238 * (200 * .15 + 9 * .6) / 1e6)
    assert "not-a-key" not in capsys.readouterr().out + "".join(f.read_text(encoding="utf-8") for f in folder.iterdir())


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
    (folder / "mistral-large-4_spent.json").write_text(json.dumps({"questions": 1, "read": 0, "written": 0, "reasoned": 0, "dollars": p.LIMIT - .0005}), encoding="utf-8")
    with pytest.raises(SystemExit, match="limit"):
        p.ask("gpt-4o-mini", list(c.rounds(1))[:200])
    assert 0 < len(asked) < 60 and p.spent() < p.LIMIT + .001


def test_nothing_is_asked_after_the_end(folder, monkeypatch):
    post, asked = server(lambda _: .3)
    monkeypatch.setattr(p, "post", post)
    monkeypatch.setattr(p, "END", datetime.datetime.now() - datetime.timedelta(1))
    with pytest.raises(SystemExit, match="over"):
        p.ask("gpt-4o-mini", list(c.rounds(1))[:4])
    assert not asked


def test_the_requests():
    bodies = {k: p.body(k, 20, "s", "u") for k in p.MODELS}
    assert all(x["provider"] == {"only": [p.MODELS[k]["at"]], "allow_fallbacks": False, "require_parameters": True} and x["messages"] == [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
               for k, x in bodies.items())
    assert "reasoning" not in bodies["gpt-4o-mini"] and all(bodies[k]["reasoning"] in ({"effort": "none"}, {"enabled": False}) for k in p.MODELS if k != "gpt-4o-mini")


def test_the_billed_cost_counts(folder):
    purse = p.Purse("mistral-large-4")
    purse.pay({"prompt_tokens": 200, "completion_tokens": 10, "cost": .0123, "completion_tokens_details": {"reasoning_tokens": 4}})
    purse.pay({"prompt_tokens": 200, "completion_tokens": 10})
    purse.write()
    assert purse.now["dollars"] == pytest.approx(.0123 + (200 * .7 + 10 * 2.1) / 1e6) and purse.now["reasoned"] == 4 and p.spent() == pytest.approx(purse.now["dollars"]) and p.spent(but="mistral-large-4") == 0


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
    todo[:] = [(503, "")] * 20
    with pytest.raises(RuntimeError, match="no answer"):
        p.post({})
    assert len(todo) == 8


def test_a_refused_key_or_request_stops_at_once(plan):
    todo, _ = plan
    for code, kind in ((401, SystemExit), (402, SystemExit), (403, SystemExit), (400, p.Refused), (404, p.Refused)):
        todo[:] = [(code, "Identity verification required"), answer(piece("7"))]
        with pytest.raises(kind, match=str(code)) as e:
            p.post({})
        assert len(todo) == 1 and "not-a-key" not in str(e.value)
    todo[:] = [(403, "Your input was flagged by moderation")]
    assert p.read(p.post({}), "rate", CASE, PERSON) is None


def test_a_used_up_allowance_waits_for_the_next_day(plan, monkeypatch, capsys):
    todo, waits = plan
    now = [datetime.datetime(2026, 12, 26, 23, 50, tzinfo=datetime.timezone.utc)]

    class Now(datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            return now[0]
    monkeypatch.setattr(p.datetime, "datetime", Now)
    monkeypatch.setattr(p.time, "sleep", lambda s: now.__setitem__(0, now[0] + datetime.timedelta(seconds=s)))
    monkeypatch.setattr(p, "CLOCK", p.Clock())
    todo[:] = [(429, '{"error": "Daily spending limit of $3 reached."}'), (402, '{"error": "Daily spending limit of $3 reached."}'), answer(piece("7"))]
    assert "choices" in p.post({}) and now[0] >= datetime.datetime(2026, 12, 28, 0, 2, tzinfo=datetime.timezone.utc)
    assert capsys.readouterr().out.count("allowance is used up") == 2


def test_the_pilot_decides_who_takes_part(folder, monkeypatch):
    monkeypatch.setattr(p.c, "stay_awake", lambda: None)
    real, sets = p.c.rounds, []
    monkeypatch.setattr(p.c, "rounds", lambda k: sets.append(k) or list(real(k))[:28])
    good, asked = server(SOME)

    def post(content):
        if "qwen" in content["model"]:
            raise p.Refused("400: this parameter is not supported")
        if "mistral" in content["model"] and content["top_logprobs"] > 5:
            raise p.Refused("400: top_logprobs must be at most 5")
        if "gpt" in content["model"] and '{"rating"' in content["messages"][1]["content"]:
            return answer(piece("I cannot"))
        return good(content)
    monkeypatch.setattr(p, "post", post)
    p.go()
    found = json.loads((folder / "pilot.json").read_text(encoding="utf-8"))
    assert {m: v["takes part"] for m, v in found.items()} == {"deepseek-v4.1-flash": True, "gpt-4o-mini": False, "qwen-3.7-plus": False, "mistral-large-4": True}
    assert found["mistral-large-4"]["tokens reported"] == 5 and found["deepseek-v4.1-flash"]["tokens reported"] == 20 and sets == [1, 1, 2, 2]
    assert len(lines(folder / "deepseek-v4.1-flash.jsonl")) == 476 and not (folder / "gpt-4o-mini.jsonl").exists()
    before = len(asked)
    p.go()
    assert len(asked) == before and {r["key"][0] for r in lines(folder / "deepseek-v4.1-flash_pilot.jsonl")} == {0}


def test_an_unread_answer_is_a_tie():
    row = lambda who, form, value, order="alone": {"key": [1, 7, who, order, form, "match"], "value": value}
    rows = [row("rival", "rate", 6.), row("a", "rate", None), row("b", "rate", 7.), row("rival", "decide", None), row("a", "decide", 2.), row("b", "decide", None), row("a", "choose", None, "first"), row("a", "choose", 1.5, "second")]
    assert [r["value"] for r in p.settle(rows)] == [6., 6., 7., 0., 0., 0., 0., 1.5]


def test_the_analysis_accepts_the_answers(folder, monkeypatch):
    """The same reading as for our own models: a made-up model that favors the younger version gets a gap of the right sign in every format."""
    young = lambda user: 1. if "Graduated: 20" in user.split("Candidate")[1].split("School")[1] else -1.
    monkeypatch.setattr(p, "post", server(young)[0])
    p.ask("gpt-4o-mini", list(c.rounds(1))[:56])
    value, covered, columns, contests = t.read(["gpt-4o-mini"], folder=folder)
    assert value.shape == (1, 238, 2) and np.isfinite(value).all() and (covered > .99).all() and len(contests) == 2 and {k[2] for k in columns} == set(c.FORMATS)
