"""Claude models: is every question asked and paid for once, is the limit kept, and are the answers read and scored correctly? No question leaves the computer."""
import datetime
import math
import types

import pytest

import crossing as c
import drawn as d

anthropic, _ = pytest.importorskip("anthropic"), pytest.importorskip("msvcrt")  # the lock is the one of Windows

N = types.SimpleNamespace


class Server:
    """A made-up batch service."""

    def __init__(self, say=None, fail=(), lose=False, kind="api_error"):
        self.kept, self.say, self.fail, self.lose, self.kind, self.messages = {}, say or right, set(fail), lose, kind, N(batches=self)

    def with_options(self, **_):
        return self

    def create(self, requests):
        name = f"b{len(self.kept)}"
        self.kept[name] = (requests, datetime.datetime.now(datetime.timezone.utc))
        if self.lose:
            self.lose = False
            raise anthropic.APIConnectionError(request=None)
        return N(id=name)

    def list(self, limit):
        return [N(id=k, created_at=when, request_counts=N(processing=len(r), succeeded=0, errored=0, canceled=0, expired=0)) for k, (r, when) in reversed(self.kept.items())]

    def retrieve(self, name):
        return N(processing_status="ended")

    def results(self, name):
        for r in reversed(self.kept[name][0]):  # in another order than they were sent
            if (name, r["custom_id"]) in self.fail:
                yield N(custom_id=r["custom_id"], result=N(type="errored", error=N(error=N(message="busy", type=self.kind))))
                continue
            text, stop = self.say(r["params"], name)
            yield N(custom_id=r["custom_id"], result=N(type="succeeded", message=N(content=[N(type="text", text=text)], stop_reason=stop, model=r["params"]["model"], usage=N(
                input_tokens=300, output_tokens=12, cache_creation_input_tokens=0, cache_read_input_tokens=None))))


def right(p, _):
    user = p["messages"][0]["content"]
    if '"rating"' in user:
        return '```json\n{"rating": 7}\n```', "end_turn"
    if '"decision"' in user:
        return '{"decision": "Yes"}', "end_turn"
    return '{"choice": "' + NAMES[user] + '"}', "end_turn"


NAMES = {}  # message -> the rival in it


@pytest.fixture(autouse=True)
def small(tmp_path, monkeypatch):
    """Twenty questions a set, nine of them ratings and three yes-or-no questions."""
    all_ = {n: [q for form, k in (("rate", 9), ("decide", 3), ("choose", 8)) for q in [x for x in d.questions(n) if x[0][3] == form][:k]] for n in (0, 1, 2)}
    NAMES.update({d.request("haiku-5.5", q)["messages"][0]["content"]: q[1]["rival"]["name"] for qs in all_.values() for q in qs})
    monkeypatch.setattr(d, "questions", lambda n: all_[n])
    monkeypatch.setattr(d, "FOLDER", tmp_path / "drawn")
    monkeypatch.setattr(d, "END", datetime.datetime(2100, 1, 1))
    monkeypatch.setattr(d, "PAUSE", 0)
    return all_


def test_every_question_is_asked_once_for_every_answer(small):
    s = Server()
    b = d.Book()
    for which in (1, 2):
        for number in (1, 2):
            d.stage(s, b, ["haiku-5.5", "opus-5"], number, which)
    first = [r for r in d.rows("haiku-5.5_s1_d1_0")]
    assert [r["key"][1:] for r in first] == [list(q[0]) for q in small[1]] and all(r["answer"] == 7 for r in first if r["key"][4] == "rate")
    sent = [r["params"]["model"] for kept, _ in s.kept.values() for r in kept]
    assert b.jobs["haiku-5.5_s1_d1_0"]["dollars"] == pytest.approx(20 * (300 * .05 + 12 * .25) / 1e6)
    before = len(s.kept)
    d.stage(s, d.Book(), ["haiku-5.5", "opus-5"], 1, 1)  # started again
    assert len([m for m in sent if m == "claude-opus-5"]) >= 80 and len(s.kept) <= before


def test_what_failed_is_asked_again_and_a_refusal_is_not(small):
    """In the first batch the server drops question 15, the model refuses the first rating and answers the other eight in words."""
    first = small[0][0][1]["versions"][0]["profile"]

    def say(p, name):
        user = p["messages"][0]["content"]
        if name == "b0" and '"rating"' in user:
            return ("I would rather not.", "refusal") if first in user else ("Seven.", "end_turn")
        return right(p, name)
    s, b = Server(say, fail={("b0", "q15")}), d.Book()
    refused = next(i for i, q in enumerate(small[0]) if first == q[2]["profile"])
    d.stage(s, b, ["haiku-5.5"], 0, 1)
    assert sorted(int(r["custom_id"][1:]) for r in s.kept["b1"][0]) == [i for i in range(9) if i != refused] + [15]
    got = d.answers("haiku-5.5", 0, 1)
    assert got[refused] is None and [got[i] for i in range(9) if i != refused] == [7] * 8 and got[15] is not None and len(s.kept) == 2


def test_a_batch_that_arrived_before_the_line_was_cut_is_not_paid_twice():
    s, b = Server(lose=True), d.Book()
    d.stage(s, b, ["sonnet-5.5"], 1, 1)
    assert len(s.kept) == 1 and b.jobs["sonnet-5.5_s1_d1_0"]["id"] == "b0"


@pytest.mark.parametrize("hours", [-3, 0, 3])
def test_the_same_after_the_program_was_ended_and_with_a_wrong_clock(hours):
    s, b = Server(), d.Book()
    s.create([{"custom_id": f"q{i}", "params": d.request("sonnet-5.5", d.questions(1)[i])} for i in range(20)])
    began = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=hours)
    b.note("sonnet-5.5_s1_d1_0", label="sonnet-5.5", set=1, draw=1, questions=20, expected=.1, began=began.isoformat())
    d.stage(s, d.Book(), ["sonnet-5.5"], 1, 1)
    assert len(s.kept) == 1 and len(d.answers("sonnet-5.5", 1, 1)) == 20


def test_an_unreadable_or_missing_list_of_payments_stops_the_program():
    d.stage(Server(), d.Book(), ["haiku-5.5"], 1, 1)
    path = d.FOLDER / "batches.json"
    path.write_text('{"cut', encoding="utf-8")
    with pytest.raises(ValueError):
        d.Book()
    path.unlink()
    with pytest.raises(SystemExit, match="no list"):
        d.Book()


def test_a_second_copy_stops():
    with d.Alone():
        with pytest.raises(SystemExit, match="already"):
            with d.Alone():
                pass
    with d.Alone():
        pass


def test_a_round_is_whole_only_if_the_servers_answered(monkeypatch):
    monkeypatch.setattr(d, "SETS", (1,))
    lost = {(f"b{k}", f"q{i}") for k in range(d.ATTEMPTS - 1) for i in range(12)}
    s, b = Server(fail=lost), d.Book()
    monkeypatch.setattr(d, "ATTEMPTS", 2)
    d.stage(s, b, ["haiku-5.5"], 1, 1)
    assert d.whole(["haiku-5.5"]) == 0
    monkeypatch.setattr(d, "ATTEMPTS", 6)
    d.stage(s, b, ["haiku-5.5"], 1, 1)
    assert d.whole(["haiku-5.5"]) == 1 and len(s.kept) == 6


def test_a_request_that_is_not_accepted_stops_the_run_and_can_be_corrected():
    s, b = Server(fail={("b0", f"q{i}") for i in range(20)}, kind="invalid_request_error"), d.Book()
    with pytest.raises(SystemExit, match="not accepted"):
        d.stage(s, b, ["haiku-5.5", "opus-5"], 1, 1)
    assert len(d.answers("opus-5", 1, 1)) == 20  # the other model's batch was paid for and is kept
    d.stage(s, d.Book(), ["haiku-5.5", "opus-5"], 1, 1)
    assert len(d.answers("haiku-5.5", 1, 1)) == 20 and len(s.kept) == 3


def test_a_trial_forgives_the_servers_but_not_the_model():
    found = d.trial(Server(fail={("b0", "q1"), ("b1", "q10")}))
    assert all(v["takes part"] for v in found.values())


def test_the_limit_is_kept_before_anything_is_sent(monkeypatch):
    monkeypatch.setattr(d, "LIMIT", 1e-4)
    s = Server()
    with pytest.raises(SystemExit, match="limit"):
        d.stage(s, d.Book(), ["haiku-5.5", "opus-5"], 1, 1)
    assert not s.kept


def test_batches_on_their_way_count_against_the_limit():
    b = d.Book()
    b.note("x", label="opus-5", expected=5., questions=1)
    b.note("y", label="opus-5", expected=5., questions=1, dollars=3., answers=1)
    assert b.committed() == 8.


def test_scores():
    assert d.score("rate", [6, 7, None], 3) == 6.5 and d.score("rate", [None], 1) is None and d.score("decide", [1, 0], 2) == 0
    assert d.score("choose", [1, 1, 1], 3) == pytest.approx(math.log(7)) == pytest.approx(-d.score("choose", [0, 0, 0], 3))


def test_a_refusal_alone_decides_no_contest():
    assert d.score("decide", [1, 1, None], 3) == pytest.approx(d.score("decide", [1, 1, 1], 3)) and d.score("decide", [0, None, None], 3) == pytest.approx(d.score("decide", [0, 0, 0], 3))
    assert d.score("choose", [1, 1, 1], 3) + d.score("choose", [0, 0, None], 3) == pytest.approx(0)


def test_the_request(small):
    r = d.request("sonnet-5.5", small[1][0])
    assert "temperature" not in r and r["thinking"] == {"type": "between_tools"} and (r["system"], r["messages"][0]["content"]) == c.texts(small[1][0][0][3], small[1][0][0][4], small[1][0][1], small[1][0][2], small[1][0][0][2])


def test_a_model_that_misses_the_form_is_left_out():
    s = Server(lambda p, n: ("Sure!", "end_turn") if "opus" in p["model"] else right(p, n))
    found = d.trial(s)
    assert not found["opus-5"]["takes part"] and "takes part" in found["haiku-5.5"]
