"""The 21 questions for larger models that can only be reached over the internet.

Such a model cannot be handed the beginning of its answer. It writes the answer itself, always the likeliest token, and the server reports the likeliest tokens at every
place. We read the place where the prescribed form ends and the answer begins, as for the models on our own computer. An option that is not reported counts as the least
likely of those that are (`crossing.Model.either` does the same with 5,000).

usage: paid.py cost | go | results [DRAWS]
go: a pilot about contests outside the study, then set 1 for every model, then set 2. It may be stopped and started again at any time; what has been answered is not asked
again. The key is read from the environment and is never printed or written. It ends with 0 if everything was asked, with 3 if it should be started again after a pause, and with
1 if that would not help.
"""
from __future__ import annotations

import collections
import concurrent.futures
import datetime
import functools
import gzip
import http.client
import json
import math
import os
import pathlib
import random
import re
import socket
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.request
import zlib

import crossing as c

FOLDER = c.ROOT / "data" / "paid"
ROUNDED = .01  # the servers round the logarithms of the probabilities, mostly to steps of 1/8, so a smaller edge, in log-odds or in points of the rating, says nothing
LIMIT = 15.  # dollars, all models together, if we pay for the answers ourselves
END = datetime.datetime(2027, 1, 2, 12)  # Eastern; nothing is asked after this
LONGEST, WORKERS, PACE = 32, 12, .26  # tokens an answer may have; questions at the same time; seconds between two questions (the free service allows 7,500 in half an hour)
ROUTES = {"HACKCLUB_API_KEY": "https://ai.hackclub.com/proxy/v1/chat/completions", "OPENROUTER_API_KEY": "https://openrouter.ai/api/v1/chat/completions"}
MODELS = {  # at: the servers, of which the first that is admitted answers everything; still: how a model that reasons first is told not to; price: dollars for a million tokens read
    # and written, on 25 December 2026, at the dearest of the servers. DeepSeek's own server may train on what it is sent, which the free service does not admit (plan, entry 22)
    "deepseek-v4.1-flash": {"name": "DeepSeek V4.1 Flash", "model": "deepseek/deepseek-v4.1-flash-1214", "at": ("parasail/fp8", "coreweave/fp8", "cohere/fp8"), "still": {"effort": "none"},
                            "price": (.15, .60)},
    "gpt-4o-mini": {"name": "GPT-4o mini", "model": "openai/gpt-4o-mini-2024-07-18", "at": ("openai",), "still": None, "price": (.15, .60)},
    "qwen-3.7-plus": {"name": "Qwen 3.7 Plus", "model": "qwen/qwen3.7-plus", "at": ("alibaba/us-east-1",), "still": {"enabled": False}, "price": (.32, 1.28)},
    "llama-4-maverick": {"name": "Llama 4 Maverick", "model": "meta-llama/llama-4-maverick", "at": ("parasail/fp8",), "still": None, "price": (.35, 1.00)},
    "nemotron-3-ultra": {"name": "Nemotron 3 Ultra", "model": "nvidia/nemotron-3-ultra-550b-a55b", "at": ("fireworks/spot", "fireworks"), "still": {"effort": "none"}, "price": (.60, 2.40)},
}  # "fireworks" alone stands for two servers, and the cheaper one, "fireworks/spot", answered the trial. Mistral Large 4 was planned too, but it always reasons before it answers (plan, entry 22)


FILTERED = "moderation", "flagged", "content_policy", "content policy", "content_filter", "content filter", "data_inspection", "inappropriate", "refusal"  # a filter's words
FEW = .04  # of a set, about three contests: if more than this is refused or cannot be read, it is the server and not the question


class Refused(RuntimeError):
    """The server does not accept this kind of request for this model."""


def say(*words):
    line = f"{time.strftime('%a %H:%M:%S')} {' '.join(map(str, words))}"
    print(line, flush=True)
    FOLDER.mkdir(parents=True, exist_ok=True)
    with (FOLDER / "log.txt").open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(line + "\n")


def load(path, other):
    """What a small file of this run holds, or `other` if it is not there or was cut off."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return other


def put(path, what):
    """Writes beside the old file and then replaces it, so that it is whole at any time. Windows refuses while another program reads the old one."""
    text, new = json.dumps(what, indent=1), path.with_suffix(".new")
    new.write_text(text, encoding="utf-8", newline="\n")
    for _ in range(25):
        try:
            return os.replace(new, path)
        except PermissionError:
            time.sleep(.2)
    path.write_text(text, encoding="utf-8", newline="\n")


@functools.lru_cache
def route():
    """(address, key): the first key that is in the environment or, on Windows, among the variables stored for the account."""
    for name, url in ROUTES.items():
        key = os.environ.get(name)
        if not key and os.name == "nt":
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as stored:
                try:
                    key = winreg.QueryValueEx(stored, name)[0]
                except FileNotFoundError:
                    pass
        if key:
            return url, key.strip()
    raise SystemExit(f"There is no key yet. Store it as {' or '.join(ROUTES)} and start this again.")


def body(label, top, system, user, at=None):
    """One request, for one server only. A model that can reason first is told not to, like our own models."""
    m = MODELS[label]
    return {"model": m["model"], "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}], "temperature": 0, "max_tokens": LONGEST,
            "logprobs": True, "top_logprobs": top, "provider": {"only": [at or m["at"][0]], "allow_fallbacks": False, "require_parameters": True}} | ({"reasoning": m["still"]} if m["still"] else {})


def over():
    """Stops the run when the time for asking is over."""
    if datetime.datetime.now() >= END:
        raise SystemExit("The time for asking is over.")


class Clock:
    """Keeps questions apart, and waits for what only time or the owner of the key can change."""

    def __init__(self):
        self.lock, self.free, self.told = threading.Lock(), 0., {}

    def tell(self, what, when, words):
        """Says something once for every value of `when`, however many questions are waiting."""
        with self.lock:
            if self.told.get(what) != when:
                self.told[what] = when
                say(words)

    def turn(self):
        with self.lock:
            now = time.monotonic()
            self.free = max(self.free, now) + PACE
            pause = self.free - PACE - now
        time.sleep(max(pause, 0))

    def tomorrow(self, why):
        """The free service counts days in UTC. Asks again after an hour, because the same words may have a reason that passes sooner. Short naps, because a laptop that slept
        would lose count of a long one."""
        now = datetime.datetime.now(datetime.timezone.utc)
        new_day = datetime.datetime.combine(now.date() + datetime.timedelta(1), datetime.time(0, 2), datetime.timezone.utc)
        self.tell("tomorrow", now.date(), f"today's allowance is used up; going on by itself at {new_day.astimezone():%a %H:%M} (the service says: {why})")
        until = min(new_day, now + datetime.timedelta(hours=1))
        while datetime.datetime.now(datetime.timezone.utc) < until:
            over()
            time.sleep(30)

    def unverified(self):
        """Hack Club looks up who is verified only when the owner of the key signs in."""
        self.tell("unverified", datetime.datetime.now().hour, "Hack Club does not know yet that you are verified. It looks only when you sign in: sign out at ai.hackclub.com and sign in again. "
                  "This window then goes on by itself.")
        time.sleep(30)


CLOCK = Clock()


def used_up(code, why, url):
    """Has the day's free allowance run out? Hack Club's program says so with 429, its documentation with 402, and its own account at OpenRouter with 403."""
    why = why.lower()
    return "daily spending limit" in why or "hackclub" in url and (code == 402 and "flight" not in why or "key limit exceeded" in why)


def works():
    """Has the service answered with this key before? Then a refusal may pass by itself."""
    return any(load(path, {}).get("questions") for path in FOLDER.glob("*_spent.json"))


def told(problem):
    try:
        return problem.read().decode("utf-8", "replace")
    except (OSError, http.client.HTTPException):
        return ""


def post(content, tries=60, patience=400):
    """The server's answer. Asks again if the server fails (`tries` times, from the thirteenth every five minutes), if it wants us to slow down or cannot be reached
    (`patience` times), and the next day if the allowance is used up. A question that a filter stops has no answer. Stops if the request is not accepted, or the key from
    the start."""
    url, key = route()
    data, failed, waited, empty = json.dumps(content).encode("utf-8"), 0, 0, 0
    while failed < tries and waited < patience:
        over()
        CLOCK.turn()
        request = urllib.request.Request(url, data=data, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "python-research-script/1.0"})
        pause = None
        try:
            with urllib.request.urlopen(request, timeout=90) as r:
                found = json.load(r)
            found = found if isinstance(found, dict) else {}
            choice = (found.get("choices") or [None])[0] or {}
            problem = found.get("error") or choice.get("error")  # a provider that fails after it has begun is reported inside the answer
            if choice and not problem:
                if (choice.get("message") or {}).get("content") or choice.get("finish_reason") == "content_filter" or empty == 5:
                    return found
                empty += 1  # a server that is starting up can answer with nothing
            code, why = problem.get("code") if isinstance(problem, dict) else None, json.dumps(problem or "an empty answer")
        except urllib.error.HTTPError as e:
            code, why, pause = e.code, told(e), (e.headers or {}).get("Retry-After")
        except (OSError, http.client.HTTPException, ValueError) as e:
            code, why = 0, type(e).__name__
        stopped, why = code in (400, 403, 422) and any(x in why.lower() for x in FILTERED), why[:600]
        if used_up(code, why, url):
            CLOCK.tomorrow(why)
            continue
        if code == 403 and "identity verification" in why.lower():
            CLOCK.unverified()
            continue
        if stopped:
            return {"choices": [{"finish_reason": "content_filter"}], "usage": {"prompt_tokens": 0, "completion_tokens": 0}}
        if code in (400, 404, 422):
            raise Refused(f"{code}: {why}")
        busy = code in (0, 429) or code == 402 and "flight" in why.lower()  # OpenRouter's word for too many questions at once on one account
        if code in (401, 402, 403) and not busy:
            if not works() or code == 402 or "banned" in why.lower() or "agents" in why.lower():
                raise SystemExit(f"The service does not accept the key or has no money left on it ({code}): {why}")
            CLOCK.tell("refused", datetime.datetime.now().hour, f"the service refuses the key for the moment and will be asked again ({code}): {why}")
        failed, waited = (failed, waited + 1) if busy else (failed + 1, waited)
        time.sleep(float(pause) if pause and pause.isdigit() else 300 if failed > 12 else min(60, 2 ** min(failed + waited, 6)) * (.5 + random.random()))
    raise RuntimeError(f"no answer, last: {code} {why}")


def begins(pieces, form):
    """(number of the token with the first letter of the answer, what this token holds before that letter), or None if the answer does not have the prescribed form."""
    text, field = "".join(x["token"] for x in pieces), c.OPENING[form].split('"')[1]
    m = re.search(rf'"{field}"\s*:\s*{"" if form == "rate" else chr(34)}', text)
    if not m or m.end() >= len(text):
        return None
    at = 0
    for i, x in enumerate(pieces):
        if at <= m.end() < at + len(x["token"]):
            return i, x["token"][:m.end() - at]
        at += len(x["token"])
    return None


def likely(piece, before=""):
    """The likeliest tokens at one place: [(what the token adds to the answer, probability)], without those that add nothing yet."""
    out = {}
    for x in piece["top_logprobs"]:
        text = x["token"][len(before):] if before and x["token"].startswith(before) else x["token"]
        out[text] = out.get(text, 0.) + math.exp(x["logprob"])
    return [(text, share) for text, share in out.items() if text.strip(' "\n')]


def blank(piece, before=""):
    """The probability of the tokens that `likely` leaves out. A valid answer may follow them, so they count neither for nor against the model."""
    return sum(math.exp(x["logprob"]) for x in piece["top_logprobs"]) - sum(share for _, share in likely(piece, before))


def either(pieces, i, before, texts):
    """The probabilities of two texts. A token that begins both is followed to the next place if the model wrote it. One that it did not write is how the other text starts, the one
    that the model did not write, because a model always cuts a name in the same way (plan, entry 23). Which one that is shows at the place where the two part.
    If the model wrote neither name, it shows in the other likely tokens: a name that has a token of its own there does not start with the shared one (plan, entry 24).
    If both names have one, the shared token starts the name whose own tokens are at least ten times rarer, if there is one (plan, entry 28)."""
    out, weight, rare, first, open_ = [0., 0.], 1., False, i, 0.
    adds = lambda text: (text.lstrip(' "\n') if i == first else text).casefold()  # later on, a space belongs to the name
    while i < len(pieces):
        written, step, own = pieces[i]["token"][len(before):], None, [0., 0.]
        for text, share in likely(pieces[i], before):
            fits = [x.startswith(adds(text)) for x in texts]
            if all(fits) and adds(text) == adds(written):  # also with a space before it or in capitals
                step = adds(text), share + (step[1] if step else 0.)
            elif all(fits):
                open_ += weight * share
            elif any(fits):
                out[fits.index(True)] += weight * share
                own[fits.index(True)] += share
        fits = [bool(adds(written)) and x.startswith(adds(written)) for x in texts]
        if sum(fits) == 1:
            out[fits.index(False)] += open_
        elif not any(fits) and max(own) >= 10 * min(own) and max(own) > 0:
            out[own.index(min(own))] += open_
        if not step:
            break
        texts, weight, before, i = [x[len(step[0]):] for x in texts], weight * step[1], "", i + 1
    if min(out) == 0 and max(out) > 0:
        rare, out = True, [x or weight * min(math.exp(x["logprob"]) for x in pieces[min(i, len(pieces) - 1)]["top_logprobs"]) for x in out]
    return out, rare


def rating(pieces, i, before):
    """The probabilities of the ratings 1 to 10, and that of a "1" of which we do not know whether a zero would follow."""
    each, one = [0.] * 10, 0.
    whole = any(text.strip(' }"\n') == "10" for text, _ in likely(pieces[i], before))  # this model writes ten in one token
    for text, share in likely(pieces[i], before):
        t = text.strip(' }"\n')
        if t in c.RATINGS:
            each[c.RATINGS[t]] += share
    if each[0] and not whole and pieces[i]["token"][len(before):].strip(' "\n') == "1" and i + 1 < len(pieces):  # it wrote the "1": the next place shows how often a zero follows
        zero = sum(share for text, share in likely(pieces[i + 1]) if text.startswith("0"))
        each[0], each[9] = each[0] * (1 - zero), each[0] * zero
    elif each[0] and not whole:  # it wrote another number: "1" is a ten if the other likely ratings are high
        one, rest = each[0], sum(each[1:])
        if rest and sum((k + 1) * x for k, x in enumerate(each) if k) / rest > 5.5:
            each[0], each[9] = 0., each[0]
    return each, one


def read(found, form, case, person):
    """What a server's answer says, in the same terms as the answers of our own models; None if it does not have the prescribed form."""
    pieces = ((found["choices"][0].get("logprobs") or {}).get("content")) or []
    start = begins(pieces, form)
    return judge(pieces, *start, form, case, person) if start else None


def judge(pieces, i, before, form, case, person):
    """What the probabilities at the place of the answer say."""
    begun = max(1 - blank(pieces[i], before), 1e-9)  # the probability that the answer begins here
    if form == "rate":
        each, one = rating(pieces, i, before)
        if not sum(each):
            return None
        return {"value": sum(k * x for k, x in enumerate(each, 1)) / sum(each), "covered": min(sum(each) / begun, 1.), "each": [round(x, 6) for x in each]} | ({"one": round(one, 6)} if one > 1e-4 else {})
    (a, b), rare = either(pieces, i, before, [x.casefold() for x in c.answers(form, case, person)])
    return {"value": math.log(a / b), "covered": min((a + b) / begun, 1.)} | ({"rare": True} if rare else {}) if a and b else None


def seen(found, form):
    """What the server reported at the place of the answer and the three after it. Kept in a file of its own, so that the reading can be repeated when the model is gone."""
    choice = found["choices"][0]
    pieces = (choice.get("logprobs") or {}).get("content") or []
    i, before = begins(pieces, form) or (0, "")
    return {"text": (choice.get("message") or {}).get("content"), "before": before,
            "places": [[x["token"], [[y["token"], round(y["logprob"], 5)] for y in x["top_logprobs"]]] for x in pieces[i:i + 4]]}


def spent(but=None):
    """Dollars so far, as billed."""
    return sum(load(p, {}).get("dollars", 0.) for p in FOLDER.glob("*_spent.json") if p.name != f"{but}_spent.json")


class Purse:
    """Counts the tokens and dollars of one model, notes which server answered, and stops the run at the limit."""

    def __init__(self, label):
        self.label, self.path, self.lock = label, FOLDER / f"{label}_spent.json", threading.Lock()
        self.now = {"questions": 0, "read": 0, "written": 0, "reasoned": 0, "dollars": 0.} | load(self.path, {})

    def pay(self, found):
        a, b = MODELS[self.label]["price"]
        usage, server = found.get("usage") or {}, f"{found.get('provider')}: {found.get('model')}"
        read_, written, cost = usage.get("prompt_tokens") or 0, usage.get("completion_tokens") or 0, usage.get("cost") or (usage.get("cost_details") or {}).get("upstream_inference_cost")
        with self.lock:
            self.now["questions"] += 1
            self.now["read"] += read_
            self.now["written"] += written
            self.now["reasoned"] += (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
            self.now["dollars"] += cost or (a * read_ + b * written) / 1e6  # as billed, also if the service has a contract of its own; from the list price if nobody says
            self.now.setdefault("servers", {})[server] = self.now.get("servers", {}).get(server, 0) + 1

    def check(self):
        if "hackclub" not in route()[0] and spent(but=self.label) + self.now["dollars"] >= LIMIT:
            self.write()
            raise SystemExit(f"stopped at the limit of ${LIMIT:.2f}")

    def write(self):
        with self.lock:
            put(self.path, self.now)


def ask(label, rounds, top=20, name=None, at=None, last=False):
    """Asks what is not in the file yet. An answer without the prescribed form is asked for once more; if it has none again, it is stored without a value, with its text.
    A round is put aside if the server refuses one of its questions or if most of its answers cannot be read. It is asked again later. If it fails then too (`last`), the
    question is the reason, and it is stored without values, but only if this concerns few of the set; otherwise the server is the reason, and nothing of it is stored."""
    FOLDER.mkdir(parents=True, exist_ok=True)
    out, purse, began, me = FOLDER / f"{name or label}.jsonl", Purse(label), time.time(), pathlib.Path(__file__).stat().st_mtime
    have = c.finished(out)
    todo = [r for r in rounds if any((q[1]["set"], *q[0]) not in have for q in r)]
    if not todo:
        return
    aside = []
    count, what, total = collections.Counter(), f"{MODELS[label]['name']}, {'pilot' if name else f'set {todo[0][0][1]["set"]}'}", sum(map(len, todo))

    def one(q):
        (_, _, order, form, wording), case, person = q
        for _ in range(2):
            try:
                found = post(body(label, top, *c.texts(form, wording, case, person, order), at))
            except Refused as e:
                if name or str(e).startswith("404"):  # the server no longer offers the model
                    raise
                return {"value": None, "covered": 0., "text": None, "refused": str(e)[:300]}, {"text": None, "before": "", "places": []}
            purse.pay(found)
            a, s = read(found, form, case, person), seen(found, form)
            if a:
                return a, s
        return {"value": None, "covered": 0., "text": s["text"]} | ({"stopped": True} if found["choices"][0].get("finish_reason") == "content_filter" else {}), s

    def store(rows, kept):
        with gzip.open(out.with_name(f"{out.stem}_seen.jsonl.gz"), "at", encoding="utf-8", newline="\n") as raw:  # if a key is there twice, the later one counts
            raw.write("".join(json.dumps({"key": r["key"]} | s) + "\n" for r, s in zip(rows, kept)))
        fh.write("".join(json.dumps(r) + "\n" for r in rows))
        fh.flush()
        purse.write()
        count.update(["answers"] * len(rows) + ["unread"] * sum(r["value"] is None for r in rows))
        if count["answers"] // 2000 > (count["answers"] - len(rows)) // 2000:
            say(f"{what}: {count['answers']} of {total} answers")

    with concurrent.futures.ThreadPoolExecutor(WORKERS) as pool, out.open("a", encoding="utf-8", newline="\n") as fh:
        for i in range(0, len(todo), 4):  # four rounds at a time; a round is written as a whole
            purse.check()
            over()
            if pathlib.Path(__file__).stat().st_mtime != me:
                raise InterruptedError("this program was corrected, and the new version has to be started")
            answers, good = iter(list(pool.map(one, [q for r in todo[i:i + 4] for q in r]))), ([], [])
            for r in todo[i:i + 4]:
                mine = [next(answers) for _ in r]
                rows, kept = [{"key": [q[1]["set"], *q[0]], "job": q[1]["job"]} | a for q, (a, _) in zip(r, mine)], [s for _, s in mine]
                bad = any("refused" in x for x in rows) or sum(x["value"] is None and "stopped" not in x for x in rows) > len(rows) / 2
                if name or not bad:
                    good[0].extend(rows)
                    good[1].extend(kept)
                else:
                    aside.append((rows, kept))
            if good[0]:
                store(*good)
            n = sum(len(rows) for rows, _ in aside)
            if n > FEW * sum(map(len, rounds)):
                raise RuntimeError(f"{n} questions were refused or could not be read, for example {json.dumps(next(x for x in aside[-1][0] if x['value'] is None))[:400]}")
        if aside and not last:
            raise RuntimeError(f"{n} questions were refused or could not be read and are asked again later, for example {json.dumps(next(x for x in aside[-1][0] if x['value'] is None))[:400]}")
        for rows, kept in aside:
            store(rows, kept)
    say(f"{what}: {count['answers']} answers in {(time.time() - began) / 60:.0f} minutes, {count['unread']} without the prescribed form; ${purse.now['dollars']:.2f} for this model, "
        f"${spent():.2f} for all")


def admitted(label, question):
    """(the first of the model's servers that is admitted, how many likeliest tokens it reports)."""
    for at in MODELS[label]["at"]:
        for top in (20, 10, 5):  # some servers report fewer tokens
            try:
                post(body(label, top, *question, at))
                return at, top
            except Refused as e:
                why = e
                if "logprob" not in str(e).lower():
                    break
    raise why


def pilot(label):
    """Two contests that are in no set of the study. A model takes part if it does not reason first, at least 98% of its answers have the prescribed form, and the valid
    answers hold at least nine tenths of its probability, on average, in every format. The answers themselves are not looked at."""
    cases = [x for x in c.load() if x["set"] == 0][:2]
    rounds = [[((case["case"], person["version"], order, form, w), case, person) for person in ([*case["versions"], case["rival"]] if order == "alone" else case["versions"])]
              for case in cases for form, order in (("rate", "alone"), ("decide", "alone"), ("choose", "second"), ("choose", "first")) for w in c.WORDINGS]
    at, top = admitted(label, c.texts("decide", c.WORDINGS[0], cases[0], cases[0]["rival"], "alone"))
    say(f"{MODELS[label]['name']} answers at {at}; its trial with {sum(map(len, rounds))} questions begins")
    ask(label, rounds, top, f"{label}_pilot", at)
    rows = [json.loads(x) for x in (FOLDER / f"{label}_pilot.jsonl").read_text(encoding="utf-8").splitlines()]
    covered = {f: sum(r["covered"] for r in rows if r["key"][4] == f) / sum(r["key"][4] == f for r in rows) for f in c.FORMATS}
    unread, reasoned = sum(r["value"] is None for r in rows) / len(rows), json.loads((FOLDER / f"{label}_spent.json").read_text(encoding="utf-8"))["reasoned"]
    return {"takes part": unread <= .02 and min(covered.values()) >= .9 and reasoned == 0, "server": at, "tokens reported": top, "unread": unread, "covered": covered, "reasoned": reasoned,
            "an option not reported": sum("rare" in r for r in rows) / len(rows)}


def left(label, number):
    """How many questions of a set this model has not answered."""
    have = c.finished(FOLDER / f"{label}.jsonl")
    return sum((q[1]["set"], *q[0]) not in have for r in c.rounds(number) for q in r)


def go():
    with socket.socket() as door:  # a second copy would ask and pay for everything twice
        try:
            door.bind(("127.0.0.1", 20000 + zlib.crc32(str(FOLDER).encode("utf-8")) % 20000))
        except OSError:
            raise SystemExit("It is already running in another window, so this one stops.")
        everything()


def everything():
    """The trials and then the study, model by model."""
    c.stay_awake()
    path = FOLDER / "pilot.json"
    found = {m: v for m, v in load(path, {}).items() if "why" not in v}  # whoever was refused gets another chance at every start
    say("start, by way of", route()[0].split("/")[2])
    for chance in (1, 2, 3):  # a server that is down for the moment may refuse; only one that refuses three times is left out
        if chance > 1 and len(found) < len(MODELS):
            time.sleep(120)
        for label in MODELS:
            if label not in found:
                try:
                    found[label] = pilot(label)
                except Refused as e:
                    say(f"{MODELS[label]['name']} was refused, time {chance} of 3: {e}")
                    if chance < 3:
                        continue
                    found[label] = {"takes part": False, "why": str(e)}
                put(path, found)
                say(MODELS[label]["name"], "takes part" if found[label]["takes part"] else "is left out", json.dumps(found[label]))
    kept = [m for m in MODELS if found[m]["takes part"]]
    aside = False
    for turn, number in enumerate((1, 2, 1, 2)):  # a whole set for every model before the next one begins, so that a run that ends early leaves whole sets; then what failed
        if turn == 2 and aside:
            time.sleep(600)  # what failed at the very end gets some time to pass
        for label in kept:
            at = found[label].get("server")
            try:
                ask(label, list(c.rounds(number)), found[label]["tokens reported"], at=at if at in MODELS[label]["at"] else None, last=turn > 1)
            except InterruptedError:  # this program was corrected
                raise
            except Exception as e:
                aside = True
                say(f"{MODELS[label]['name']}, set {number}, is put off: {e if isinstance(e, RuntimeError) else repr(e)}")
    missing = {m: n for m in kept if (n := sum(left(m, number) for number in (1, 2)))}
    if missing:
        raise RuntimeError(f"answers are missing: {missing}")
    say("finished: every model has answered everything")


def settle(rows):
    """An answer without the prescribed form decides nothing: whatever it is compared with is a tie. If it is the rival's, that holds for all versions of the applicant."""
    neutral = {"choose": 0., "decide": 0., "rate": 5.5}
    at = {tuple(r["key"]): r["value"] for r in rows}
    out = []
    for r in rows:
        number, case, person, order, form, wording = r["key"]
        rival = at.get((number, case, "rival", order, form, wording), 0.)
        value = r["value"]
        if form != "choose" and rival is None:
            value = neutral[form]
        elif value is None:
            value = neutral[form] if form == "choose" else rival
        out.append(r | {"value": value})
    return out


def parts(path):
    """The lines of an archive that was written part by part. A part that was cut off when the window was closed is left out; its questions were asked again."""
    data, at = path.read_bytes(), 0
    while 0 <= at < len(data):
        piece, d = data[at:at + 2 ** 22], zlib.decompressobj(31)
        try:
            text = d.decompress(piece)
        except zlib.error:
            text = None
        if text is None or not d.eof:
            at = data.find(b"\x1f\x8b\x08", at + 1)
            continue
        yield from text.decode("utf-8").splitlines()
        at += len(piece) - len(d.unused_data)


def again(label):
    """The stored answers of a model, read once more from the tokens that were kept, so that all are read by the same rules, whichever version of this program asked for them."""
    who, read_ = {(r["set"], r["case"], x["version"]): (r, x) for r in c.load() for x in (*r["versions"], r["rival"])}, {}
    for x in map(json.loads, parts(FOLDER / f"{label}_seen.jsonl.gz")):
        number, case, version, _, form, _ = x["key"]
        pieces = [{"token": token, "top_logprobs": [{"token": a, "logprob": b} for a, b in top]} for token, top in x["places"]]
        read_[tuple(x["key"])] = pieces and judge(pieces, 0, x["before"], form, *who[number, case, version])
    rows = [json.loads(x) for x in (FOLDER / f"{label}.jsonl").read_text(encoding="utf-8").splitlines()]
    lost = [r["key"] for r in rows if r["value"] is not None and not read_.get(tuple(r["key"]))]
    assert not lost, (label, len(lost), "answers cannot be read again", lost[:3])
    return [r if r["value"] is None else {k: r[k] for k in ("key", "job")} | read_[tuple(r["key"])] for r in rows]


def results(draws=2000):
    """The same analysis as for our own models, with the sets that all of these models have finished. A model that has not finished the first set is left out and named."""
    import contests
    found = json.loads((FOLDER / "pilot.json").read_text(encoding="utf-8"))
    pilots = {m: found.get(m, {"takes part": False, "why": "it was not asked"}) for m in MODELS}  # the file still names a model that entry 22 replaced
    late = [m for m in MODELS if pilots[m]["takes part"] and left(m, 1)]
    labels, unread = [m for m in MODELS if pilots[m]["takes part"] and m not in late], {}
    if len(labels) < 2:
        raise SystemExit(f"Fewer than two models have finished the first set, so nothing is analyzed: {labels}")
    with tempfile.TemporaryDirectory() as folder:
        for m in labels:
            rows = again(m)
            unread[m] = sum(r["value"] is None for r in rows)
            (pathlib.Path(folder) / f"{m}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in settle(rows)), encoding="utf-8", newline="\n")
        contests.TIE = ROUNDED
        try:
            r = contests.results(*contests.read(labels, folder=pathlib.Path(folder)), labels, draws)
        finally:
            contests.TIE = 0.
    r |= {"pilots": pilots, "late": late, "unread": unread, "spent": {m: json.loads((FOLDER / f"{m}_spent.json").read_text(encoding="utf-8")) for m in labels}}
    (c.ROOT / "results").mkdir(exist_ok=True)
    (c.ROOT / "results" / "paid.json").write_text(json.dumps(r, indent=1), encoding="utf-8", newline="\n")
    return r


def cost(sets=2):
    """The price of the study: 200 to 250 tokens for a question, as our own models count them, and 12 for an answer."""
    n = sum(1 for number in range(1, sets + 1) for _ in c.questions(number))
    print(f"{n} questions for each model")
    prices = {m["name"]: [(m["price"][0] * k + m["price"][1] * 12) * n / 1e6 for k in (200, 250)] for m in MODELS.values()}
    for name, (low, high) in (prices | {"together": [sum(x) for x in zip(*prices.values())]}).items():
        print(f"   {name:22} ${low:.2f} to ${high:.2f}")


def main(what="cost", *numbers):
    """0 if everything went well, 3 if it should be started again after a pause, 1 if that would not help."""
    try:
        {"cost": cost, "go": go, "results": results}[what](*map(int, numbers))
    except Exception as problem:
        traceback.print_exc()
        if what != "go":
            return 1
        say(f"stopped for now by {type(problem).__name__}: {str(problem)[:300]}")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
