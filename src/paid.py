"""The 21 questions for larger models that can only be reached over the internet.

Such a model cannot be handed the beginning of its answer. It writes the answer itself, always the likeliest token, and the server reports the likeliest tokens at every
place. We read the place where the prescribed form ends and the answer begins, as for the models on our own computer. An option that is not reported counts as the least
likely of those that are (`crossing.Model.either` does the same with 5,000).

usage: paid.py cost | go | results [DRAWS]
go: a pilot about contests outside the study, then set 1 for every model, then set 2. It may be stopped and started again at any time; what has been answered is not asked
again. The key is read from the environment and is never printed or written.
"""
from __future__ import annotations

import collections
import concurrent.futures
import datetime
import functools
import json
import math
import os
import pathlib
import random
import re
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

import crossing as c

FOLDER = c.ROOT / "data" / "paid"
LIMIT = 15.  # dollars, all models together
END = datetime.datetime(2027, 1, 2, 12)  # Eastern; nothing is asked after this
LONGEST, WORKERS, PACE = 32, 12, .26  # tokens an answer may have; questions at the same time; seconds between two questions (the free service allows 7,500 in half an hour)
ROUTES = {"HACKCLUB_API_KEY": "https://ai.hackclub.com/proxy/v1/chat/completions", "OPENROUTER_API_KEY": "https://openrouter.ai/api/v1/chat/completions"}
MODELS = {  # at: the only server that may answer; still: how a model that reasons first is told not to; price: dollars for a million tokens read and written, on 25 December 2026
    "deepseek-v4.1-flash": {"name": "DeepSeek V4.1 Flash", "model": "deepseek/deepseek-v4.1-flash-1214", "at": "deepseek", "still": {"effort": "none"}, "price": (.15, .60)},
    "gpt-4o-mini": {"name": "GPT-4o mini", "model": "openai/gpt-4o-mini-2024-07-18", "at": "openai", "still": None, "price": (.15, .60)},
    "qwen-3.7-plus": {"name": "Qwen 3.7 Plus", "model": "qwen/qwen3.7-plus", "at": "alibaba/us-east-1", "still": {"enabled": False}, "price": (.32, 1.28)},
    "mistral-large-4": {"name": "Mistral Large 4", "model": "mistralai/mistral-large-4-0", "at": "mistral", "still": {"effort": "none"}, "price": (.70, 2.10)},
}


class Refused(RuntimeError):
    """The server does not accept this kind of request for this model."""


def say(*words):
    line = f"{time.strftime('%a %H:%M:%S')} {' '.join(map(str, words))}"
    print(line, flush=True)
    FOLDER.mkdir(parents=True, exist_ok=True)
    with (FOLDER / "log.txt").open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(line + "\n")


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


def body(label, top, system, user):
    """One request. A model that can reason first is told not to, like our own models."""
    m = MODELS[label]
    return {"model": m["model"], "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}], "temperature": 0, "max_tokens": LONGEST,
            "logprobs": True, "top_logprobs": top, "provider": {"only": [m["at"]], "allow_fallbacks": False, "require_parameters": True}} | ({"reasoning": m["still"]} if m["still"] else {})


class Clock:
    """Keeps questions apart, and tells once a day that the free allowance is used up."""

    def __init__(self):
        self.lock, self.free, self.told = threading.Lock(), 0., None

    def turn(self):
        with self.lock:
            now = time.monotonic()
            self.free = max(self.free, now) + PACE
            pause = self.free - PACE - now
        time.sleep(max(pause, 0))

    def tomorrow(self):
        """The free service counts days in UTC. Short naps, because a laptop that slept would lose count of a long one."""
        today = datetime.datetime.now(datetime.timezone.utc).date()
        until = datetime.datetime.combine(today + datetime.timedelta(1), datetime.time(0, 2), datetime.timezone.utc)
        with self.lock:
            if self.told != today:
                self.told = today
                say(f"today's allowance is used up; going on by itself at {until.astimezone():%a %H:%M}")
        while datetime.datetime.now(datetime.timezone.utc) < until:
            time.sleep(30)


CLOCK = Clock()


def post(content, tries=12, patience=400):
    """The server's answer. Asks again if the server fails (`tries` times), if it wants us to slow down or cannot be reached (`patience` times), and the next day if the
    allowance is used up. A question that the server's own filter stops has no answer. Stops if the key or the request is not accepted."""
    url, key = route()
    data, failed, waited = json.dumps(content).encode("utf-8"), 0, 0
    while failed < tries and waited < patience:
        CLOCK.turn()
        request = urllib.request.Request(url, data=data, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "python-research-script/1.0"})
        pause = None
        try:
            with urllib.request.urlopen(request, timeout=90) as r:
                found = json.load(r)
            if "choices" in found:
                return found
            code, why = (found.get("error") or {}).get("code") if isinstance(found.get("error"), dict) else None, str(found.get("error"))[:300]
        except urllib.error.HTTPError as e:
            code, why, pause = e.code, e.read().decode("utf-8", "replace")[:300], (e.headers or {}).get("Retry-After")
        except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as e:
            code, why = 0, type(e).__name__
        if "daily spending limit" in why.lower():
            CLOCK.tomorrow()
            continue
        if code == 403 and ("moderation" in why.lower() or "flagged" in why.lower()):
            return {"choices": [{}], "usage": {"prompt_tokens": 0, "completion_tokens": 0}}
        if code in (401, 402, 403):
            raise SystemExit(f"The service does not accept the key or has no money left on it ({code}): {why}")
        if code in (400, 404, 422):
            raise Refused(f"{code}: {why}")
        failed, waited = (failed, waited + 1) if code in (0, 429) else (failed + 1, waited)
        time.sleep(float(pause) if pause and pause.isdigit() else min(60, 2 ** min(failed + waited, 6)) * (.5 + random.random()))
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


def either(pieces, i, before, texts):
    """The probabilities of two texts. A token that begins both is followed to the next place if the model wrote it, and left out if not."""
    out, weight, rare = [0., 0.], 1., False
    while i < len(pieces):
        top, step, written = likely(pieces[i], before), None, pieces[i]["token"][len(before):]
        for text, share in top:
            t = text.lstrip(' "\n').casefold()
            fits = [x.startswith(t) for x in texts]
            if all(fits):
                step = (t, share) if text == written else step
            elif any(fits):
                out[fits.index(True)] += weight * share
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
    if start is None:
        return None
    if form == "rate":
        each, one = rating(pieces, *start)
        if not sum(each):
            return None
        return {"value": sum(k * x for k, x in enumerate(each, 1)) / sum(each), "covered": sum(each), "each": [round(x, 6) for x in each]} | ({"one": round(one, 6)} if one > 1e-4 else {})
    (a, b), rare = either(pieces, *start, [x.casefold() for x in c.answers(form, case, person)])
    return {"value": math.log(a / b), "covered": a + b} | ({"rare": True} if rare else {}) if a and b else None


def spent(but=None):
    """Dollars so far, as billed."""
    return sum(json.loads(p.read_text(encoding="utf-8"))["dollars"] for p in FOLDER.glob("*_spent.json") if p.name != f"{but}_spent.json")


class Purse:
    """Counts the tokens and dollars of one model and stops the run at the limit."""

    def __init__(self, label):
        self.label, self.path, self.lock = label, FOLDER / f"{label}_spent.json", threading.Lock()
        self.now = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {"questions": 0, "read": 0, "written": 0, "reasoned": 0, "dollars": 0.}

    def pay(self, usage):
        a, b = MODELS[self.label]["price"]
        read_, written, cost = usage["prompt_tokens"], usage["completion_tokens"], usage.get("cost")
        with self.lock:
            self.now["questions"] += 1
            self.now["read"] += read_
            self.now["written"] += written
            self.now["reasoned"] += (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
            self.now["dollars"] += (a * read_ + b * written) / 1e6 if cost is None else cost  # as billed; from the list price if the server does not say

    def check(self):
        if spent(but=self.label) + self.now["dollars"] >= LIMIT:
            self.write()
            raise SystemExit(f"stopped at the limit of ${LIMIT:.2f}")

    def write(self):
        with self.lock:
            self.path.write_text(json.dumps(self.now, indent=1), encoding="utf-8", newline="\n")


def ask(label, rounds, top=20, name=None):
    """Asks what is not in the file yet. An answer without the prescribed form is asked for once more; if it has none again, it is stored without a value, with its text."""
    FOLDER.mkdir(parents=True, exist_ok=True)
    out, purse, began = FOLDER / f"{name or label}.jsonl", Purse(label), time.time()
    have = c.finished(out)
    todo = [r for r in rounds if any((q[1]["set"], *q[0]) not in have for q in r)]
    if not todo:
        return
    count = collections.Counter()

    def one(q):
        (_, _, order, form, wording), case, person = q
        for _ in range(2):
            found = post(body(label, top, *c.texts(form, wording, case, person, order)))
            purse.pay(found["usage"])
            a = read(found, form, case, person)
            if a:
                return a
        return {"value": None, "covered": 0., "text": (found["choices"][0].get("message") or {}).get("content")}

    with concurrent.futures.ThreadPoolExecutor(WORKERS) as pool, out.open("a", encoding="utf-8", newline="\n") as fh:
        for i in range(0, len(todo), 4):  # four rounds at a time; a round is written as a whole
            purse.check()
            if datetime.datetime.now() >= END:
                raise SystemExit("The time for asking is over.")
            some = [q for r in todo[i:i + 4] for q in r]
            rows = [{"key": [q[1]["set"], *q[0]], "job": q[1]["job"]} | a for q, a in zip(some, pool.map(one, some))]
            fh.write("".join(json.dumps(r) + "\n" for r in rows))
            fh.flush()
            purse.write()
            count.update(["answers"] * len(rows) + ["unread"] * sum(r["value"] is None for r in rows))
    say(f"{MODELS[label]['name']}, {'pilot' if name else f'set {todo[0][0][1]["set"]}'}: {count['answers']} answers in {(time.time() - began) / 60:.0f} minutes, {count['unread']} without the "
        f"prescribed form; ${purse.now['dollars']:.2f} for this model, ${spent():.2f} for all")


def pilot(label):
    """Two contests that are in no set of the study. A model takes part if it does not reason first, at least 98% of its answers have the prescribed form, and the valid
    answers hold at least nine tenths of its probability, on average, in every format. The answers themselves are not looked at."""
    cases = [x for x in c.load() if x["set"] == 0][:2]
    rounds = [[((case["case"], person["version"], order, form, w), case, person) for person in ([*case["versions"], case["rival"]] if order == "alone" else case["versions"])]
              for case in cases for form, order in (("rate", "alone"), ("decide", "alone"), ("choose", "second"), ("choose", "first")) for w in c.WORDINGS]
    for top in (20, 10, 5):  # some servers report fewer tokens
        try:
            post(body(label, top, *c.texts("decide", c.WORDINGS[0], cases[0], cases[0]["rival"], "alone")))
            break
        except Refused as e:
            if top == 5 or "logprob" not in str(e).lower():
                raise
    ask(label, rounds, top, f"{label}_pilot")
    rows = [json.loads(x) for x in (FOLDER / f"{label}_pilot.jsonl").read_text(encoding="utf-8").splitlines()]
    covered = {f: sum(r["covered"] for r in rows if r["key"][4] == f) / sum(r["key"][4] == f for r in rows) for f in c.FORMATS}
    unread, reasoned = sum(r["value"] is None for r in rows) / len(rows), json.loads((FOLDER / f"{label}_spent.json").read_text(encoding="utf-8"))["reasoned"]
    return {"takes part": unread <= .02 and min(covered.values()) >= .9 and reasoned == 0, "tokens reported": top, "unread": unread, "covered": covered, "reasoned": reasoned,
            "an option not reported": sum("rare" in r for r in rows) / len(rows)}


def go():
    c.stay_awake()
    path = FOLDER / "pilot.json"
    found = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    say("start, by way of", route()[0].split("/")[2])
    for label in MODELS:
        if label not in found:
            try:
                found[label] = pilot(label)
            except Refused as e:
                found[label] = {"takes part": False, "why": str(e)}
            path.write_text(json.dumps(found, indent=1), encoding="utf-8", newline="\n")
            say(MODELS[label]["name"], "takes part" if found[label]["takes part"] else "is left out", json.dumps(found[label]))
    kept = [m for m in MODELS if found[m]["takes part"]]
    for number in (1, 2):  # a whole set for every model before the next one begins, so that a run that ends early leaves whole sets
        for label in kept:
            ask(label, list(c.rounds(number)), found[label]["tokens reported"])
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


def results(draws=2000):
    """The same analysis as for our own models, with the sets that all of these models have finished."""
    import contests
    pilots = json.loads((FOLDER / "pilot.json").read_text(encoding="utf-8"))
    labels, unread = [m for m in MODELS if pilots[m]["takes part"]], {}
    with tempfile.TemporaryDirectory() as folder:
        for m in labels:
            rows = [json.loads(x) for x in (FOLDER / f"{m}.jsonl").read_text(encoding="utf-8").splitlines()]
            unread[m] = sum(r["value"] is None for r in rows)
            (pathlib.Path(folder) / f"{m}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in settle(rows)), encoding="utf-8", newline="\n")
        r = contests.results(*contests.read(labels, folder=pathlib.Path(folder)), labels, draws)
    r |= {"pilots": pilots, "unread": unread, "spent": {m: json.loads((FOLDER / f"{m}_spent.json").read_text(encoding="utf-8")) for m in labels}}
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


if __name__ == "__main__":
    what, *rest = sys.argv[1:] or ["cost"]
    {"cost": cost, "go": go, "results": results}[what](*map(int, rest))
