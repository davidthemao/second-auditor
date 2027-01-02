"""The 21 questions for three Claude models, whose servers report no probabilities. Rules: the plan, entry 27,
written after the first results of the other models and before any question to these.

We ask every question several times and use the answers themselves. A person's score is the mean rating, or the log odds of the answers with half an answer added to each
side. All requests go through the Message Batches API at half price. A batch is written down before it is sent, so nothing is paid for twice after an interruption.

usage: drawn.py cost | trial | go | results [DRAWS]
The key is read from the environment or the Windows account under the name in KEY and is never printed or written. It has a name of its own because other programs would use
one that is called ANTHROPIC_API_KEY. Ends with 0 if everything was asked, 1 if it stopped.
"""
from __future__ import annotations

import collections
import datetime
import gzip
import json
import math
import os
import pathlib
import sys
import tempfile
import time

import crossing as c
import paid

FOLDER = c.ROOT / "data" / "drawn"
KEY = "SECOND_AUDITOR_CLAUDE_KEY"
LIMIT = 195.  # dollars, all models together
END = datetime.datetime(2027, 1, 2, 12)  # Eastern; nothing is sent after this
DRAWS, SETS, LONGEST, PAUSE = 3, (1, 2), 64, 60  # answers to every question; sets of contests; tokens an answer may have; seconds between two looks at a batch
ATTEMPTS, FEW = 6, .01  # how often a question is sent if the servers do not answer; the share of a set that may stay without an answer after that
MODELS = {  # still: how the model is told to answer without thinking first; price: dollars for a million tokens read and written, in batches, on 29 December 2026
    "haiku-5.5": {"name": "Claude Haiku 5.5", "model": "claude-haiku-5-5", "still": {"type": "disabled"}, "price": (.05, .25)},
    "sonnet-5.5": {"name": "Claude Sonnet 5.5", "model": "claude-sonnet-5-5", "still": {"type": "between_tools"}, "price": (1., 5.)},
    "opus-5": {"name": "Claude Opus 5", "model": "claude-opus-5", "still": {"type": "disabled"}, "price": (2.5, 12.5)},
}  # the newer Sonnet 5.6, Opus 5.5 and Opus 5.6 always think before they answer


def say(*words):
    line = f"{time.strftime('%a %H:%M:%S')} {' '.join(map(str, words))}"
    print(line, flush=True)
    FOLDER.mkdir(parents=True, exist_ok=True)
    with (FOLDER / "log.txt").open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(line + "\n")


def key():
    found = os.environ.get(KEY)
    if not found and os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as stored:
            try:
                found = winreg.QueryValueEx(stored, KEY)[0]
            except FileNotFoundError:
                pass
    if not found:
        raise SystemExit("There is no key yet. Start claude-key.cmd first.")
    return found.strip()


def client():
    import anthropic
    return anthropic.Anthropic(api_key=key(), timeout=900., max_retries=4)


def request(label, question):
    """One question. The temperature is left at its default, the only value that these models accept, so an answer is a draw from the model's own distribution."""
    (_, _, order, form, wording), case, person = question
    system, user = c.texts(form, wording, case, person, order)
    m = MODELS[label]
    return {"model": m["model"], "max_tokens": LONGEST, "system": system, "messages": [{"role": "user", "content": user}], "thinking": m["still"], "output_config": {"effort": "medium"}}


def questions(number):
    """The questions of a set; set 0 is the trial, about two contests outside the study."""
    if number:
        return c.questions(number)
    return [((case["case"], person["version"], order, form, w), case, person) for case in [x for x in c.load() if x["set"] == 0][:2]
            for form, order in (("rate", "alone"), ("decide", "alone"), ("choose", "second"), ("choose", "first")) for w in c.WORDINGS
            for person in ([*case["versions"], case["rival"]] if order == "alone" else case["versions"])]


class Book:
    """What was sent, what it cost, and what is still on its way. Every change is on disk before the next step."""

    def __init__(self):
        self.path = FOLDER / "batches.json"
        if not self.path.exists() and any(FOLDER.glob("*.jsonl.gz")):
            raise SystemExit("There are answers but no list of what was paid. Nothing is sent before that is cleared up.")
        self.jobs = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}  # an unreadable list stops the program; an empty one would pay for everything again

    def note(self, job, **what):
        self.jobs[job] = self.jobs.get(job, {}) | what
        FOLDER.mkdir(parents=True, exist_ok=True)
        paid.put(self.path, self.jobs)

    def committed(self):
        """Dollars paid, and for batches without a result what they are expected to cost."""
        return sum(j.get("dollars", j["expected"]) for j in self.jobs.values())

    def each(self, label):
        """What a question to this model has cost on average, with a margin; before the trial, a high guess."""
        done = [j for j in self.jobs.values() if j["label"] == label and j.get("answers")]
        a, b = MODELS[label]["price"]
        return 1.05 * sum(j["dollars"] for j in done) / sum(j["answers"] for j in done) if done else (a * 450 + b * LONGEST) / 1e6


def rows(job):
    path = FOLDER / f"{job}.jsonl.gz"
    if not path.exists():
        return []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def patient(call):
    """The server's answer to a question that costs nothing, also if the line is down for hours."""
    import anthropic
    import httpx2
    for _ in range(2000):
        try:
            return call()
        except (anthropic.APIConnectionError, anthropic.InternalServerError, anthropic.RateLimitError, httpx2.TransportError):
            time.sleep(PAUSE)
    raise RuntimeError("the service could not be reached")


def arrived(api, book, job, size):
    """The batch of an attempt that was cut off before the server's answer came, if the server has it. The margin is wide because the clock of a laptop may be wrong."""
    since = datetime.datetime.fromisoformat(book.jobs[job]["began"]) - datetime.timedelta(hours=6)
    ours = {j.get("id") for j in book.jobs.values()}
    for b in api.messages.batches.list(limit=20):
        if b.created_at < since:
            return None
        n = b.request_counts
        if b.id not in ours and n.processing + n.succeeded + n.errored + n.canceled + n.expired == size:
            return b.id


def send(api, book, job, label, number, which, todo):
    """Sends some questions of a set as one batch. If an attempt was cut off, first waits and looks whether the batch arrived."""
    import anthropic
    if book.jobs.get(job, {}).get("id"):
        return
    asked = questions(number)
    for _ in range(200):
        if job in book.jobs:
            time.sleep(5 * PAUSE)
            if found := patient(lambda: arrived(api, book, job, len(todo))):
                say(f"{job}: the batch had arrived")
                return book.note(job, id=found)
        if datetime.datetime.now() >= END:
            raise SystemExit("The time for asking is over.")
        expected = len(todo) * book.each(label)
        if book.committed() - book.jobs.get(job, {}).get("expected", 0.) + expected > LIMIT:
            raise SystemExit(f"{job} would cost about ${expected:.2f} and go beyond the limit of ${LIMIT:.0f}")
        book.note(job, label=label, set=number, draw=which, questions=len(todo), expected=expected, began=datetime.datetime.now(datetime.timezone.utc).isoformat())
        try:
            made = api.with_options(max_retries=0).messages.batches.create(requests=[{"custom_id": f"q{i}", "params": request(label, asked[i])} for i in todo])
        except (anthropic.APIConnectionError, anthropic.InternalServerError, anthropic.RateLimitError) as e:
            say(f"{job}: not sent yet, {type(e).__name__}; trying again")
            continue
        book.note(job, id=made.id)
        return say(f"{job}: {len(todo)} questions sent, about ${expected:.2f}")
    raise RuntimeError(f"{job} could not be sent")


def fetch(api, book, job):
    """Waits for a batch and stores its answers and what they cost."""
    j = book.jobs[job]
    if "dollars" in j:
        return
    while patient(lambda: api.messages.batches.retrieve(j["id"])).processing_status != "ended":
        time.sleep(PAUSE)
    asked, (a, w) = questions(j["set"]), MODELS[j["label"]]["price"]
    out, read, written, thought = [], 0, 0, 0
    for x in patient(lambda: list(api.messages.batches.results(j["id"]))):
        i = int(x.custom_id[1:])
        q, case, person = asked[i]
        row = {"question": i, "key": [j["set"], *q], "job": case["job"], "draw": j["draw"], "result": x.result.type}
        if x.result.type == "succeeded":
            m = x.result.message
            if not m.model.startswith(MODELS[j["label"]]["model"]):
                raise RuntimeError(f"{job}: answered by {m.model}")
            text = "".join(t.text for t in m.content if t.type == "text")
            u = m.usage
            read, written = read + u.input_tokens + (u.cache_creation_input_tokens or 0) + (u.cache_read_input_tokens or 0), written + u.output_tokens
            thought += any(t.type == "thinking" for t in m.content)
            row |= {"text": text, "stop": m.stop_reason, "model": m.model, "answer": None if m.stop_reason == "refusal" else c.meant(q[3], text, case, person)}
        elif x.result.type == "errored":
            row |= {"kind": getattr(x.result.error.error, "type", ""), "why": str(getattr(x.result.error.error, "message", ""))[:200]}
        out.append(row)
    if len({r["question"] for r in out}) != j["questions"] or len(out) != j["questions"]:
        raise RuntimeError(f"{job}: {len(out)} results for {j['questions']} questions")
    path = FOLDER / f"{job}.jsonl.gz"
    new = path.with_suffix(".new")
    with gzip.open(new, "wt", encoding="utf-8", newline="\n") as fh:
        fh.write("".join(json.dumps(r) + "\n" for r in sorted(out, key=lambda r: r["question"])))
    os.replace(new, path)
    count = collections.Counter(r["result"] for r in out)
    unread = sum(r["result"] == "succeeded" and r["answer"] is None for r in out)
    book.note(job, dollars=(a * read + w * written) / 1e6, read=read, written=written, thought=thought, answers=count["succeeded"], unread=unread, refused=sum(r.get("stop") == "refusal" for r in out))
    say(f"{job}: {dict(count)}, {unread} without the prescribed form, ${book.jobs[job]['dollars']:.2f}; ${book.committed():.2f} for all so far")


def given(label, number, which):
    """question -> its rows in the order of the attempts."""
    out = {}
    for k in range(ATTEMPTS):
        for r in rows(f"{label}_s{number}_d{which}_{k}"):
            out.setdefault(r["question"], []).append(r)
    return out


def missing(label, number, which):
    """What still has to be asked: whatever the servers did not answer, and once more what was answered without the prescribed form. A refusal is an answer."""
    have, todo = given(label, number, which), []
    for i in range(len(questions(number))):
        good = [r for r in have.get(i, []) if r["result"] == "succeeded"]
        if not good or len(good) == 1 and good[0]["answer"] is None and good[0]["stop"] != "refusal":
            todo.append(i)
    return todo


def stage(api, book, labels, number, which):
    """One answer of every model to every question of a set: the batches of all models at once, and then what is missing."""
    need = sum(len(questions(number)) * book.each(m) for m in labels if f"{m}_s{number}_d{which}_0" not in book.jobs)
    if need and book.committed() + need > LIMIT:
        raise SystemExit(f"set {number}, answer {which} would cost about ${need:.2f} for all models and go beyond the limit of ${LIMIT:.0f}")
    for attempt in range(ATTEMPTS):
        jobs = []
        for m in labels:
            job = f"{m}_s{number}_d{which}_{attempt}"
            if job not in book.jobs and (todo := missing(m, number, which)):
                send(api, book, job, m, number, which, todo)
                jobs.append(job)
            elif job in book.jobs and "dollars" not in book.jobs[job]:  # from an earlier start
                if not book.jobs[job].get("id"):
                    send(api, book, job, m, number, which, missing(m, number, which))
                jobs.append(job)
        for job in jobs:
            fetch(api, book, job)
        for job in jobs:
            if bad := [r for r in rows(job) if r.get("kind") == "invalid_request_error"]:  # our mistake, so somebody has to look; the next start asks these again
                raise SystemExit(f"{job}: {len(bad)} questions were not accepted, for example: {bad[0]['why']}")


def trial(api=None):
    """A model takes part if it answers without thinking and at least 98% of its answers have the prescribed form in every format. The answers are not looked at otherwise."""
    api, book, found = api or client(), Book(), {}
    stage(api, book, list(MODELS), 0, 1)
    for m in MODELS:
        got = [good[0] for r in given(m, 0, 1).values() if (good := [x for x in r if x["result"] == "succeeded"])]
        shares = {f: sum(r.get("answer") is not None for r in got if r["key"][4] == f) / sum(r["key"][4] == f for r in got) for f in c.FORMATS}
        mine = [j for j in book.jobs.values() if j["label"] == m and j["set"] == 0]
        j = {k: sum(x[k] for x in mine) for k in ("thought", "refused", "read", "written", "answers")}
        found[m] = {"takes part": len(got) >= .98 * len(questions(0)) and min(shares.values()) >= .98 and not j["thought"], "valid": shares, "thought": j["thought"], "refused": j["refused"], "tokens": [j["read"] / j["answers"], j["written"] / j["answers"]],
                    "dollars for a full answer": book.each(m) * len(questions(1)) * len(SETS)}
        say(MODELS[m]["name"], "takes part" if found[m]["takes part"] else "is left out", json.dumps(found[m]))
    paid.put(FOLDER / "trial.json", found)
    say(f"all {DRAWS} answers of those that take part would cost about ${DRAWS * sum(v['dollars for a full answer'] for v in found.values() if v['takes part']):.2f}")
    return found


class Alone:
    """Only one copy may send: two would pay for everything twice."""

    def __enter__(self):
        import msvcrt
        FOLDER.mkdir(parents=True, exist_ok=True)
        self.file = (FOLDER / "lock").open("a+")
        self.file.seek(0)
        try:
            msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            self.file.close()
            raise SystemExit("It is already running, so this copy stops.")

    def __exit__(self, *_):
        self.file.close()


def alone(do):
    with Alone():
        do()


def go(api=None):
    api, book = api or client(), Book()
    found = paid.load(FOLDER / "trial.json", None) or trial(api)
    book = Book()
    labels = [m for m in MODELS if found[m]["takes part"]]
    for which in range(1, DRAWS + 1):  # whole answers one after the other, so that a run that ends early leaves whole ones
        for number in SETS:
            stage(api, book, labels, number, which)
    say("finished: every model has answered everything")


def answers(label, number, which):
    """question -> answer; of several attempts the last one that the servers answered counts."""
    return {i: good[-1]["answer"] for i, r in given(label, number, which).items() if (good := [x for x in r if x["result"] == "succeeded"])}


def score(form, said, n):
    """The score of one person from up to n answers. The log odds use the share at n answers, whatever the number of valid ones, so that a refusal alone decides no contest."""
    said = [x for x in said if x is not None]
    if not said:
        return None
    return sum(said) / len(said) if form == "rate" else math.log((n * sum(said) / len(said) + .5) / (n - n * sum(said) / len(said) + .5))


def whole(labels):
    """How many answers to every question, of both sets, all of these models have given."""
    n, jobs = 0, Book().jobs

    def done(m, number, which):
        mine, size = {k: j for k, j in jobs.items() if k.startswith(f"{m}_s{number}_d{which}_")}, len(questions(number))
        if not mine or any("dollars" not in j for j in mine.values()):
            return False
        return not missing(m, number, which) or len(mine) == ATTEMPTS and size - len(answers(m, number, which)) <= FEW * size
    while n < DRAWS and all(done(m, number, n + 1) for m in labels for number in SETS):
        n += 1
    return n


def results(draws=2000):
    """The analysis of our own models, with all whole answers and, for comparison, with the first alone."""
    import contests
    found = json.loads((FOLDER / "trial.json").read_text(encoding="utf-8"))
    labels = [m for m in MODELS if found[m]["takes part"]]
    n = whole(labels)
    if not n or len(labels) < 2:
        raise SystemExit(f"{n} whole answers of {len(labels)} models: nothing is analyzed")
    out, contests.TIE = {}, 1e-9  # means of a few answers that are equal but for rounding
    try:
        for name, k, times in (("all", n, draws), ("one answer", 1, min(draws, 500))):
            with tempfile.TemporaryDirectory() as folder:
                for m in labels:
                    lines = []
                    for number in SETS:
                        got = [answers(m, number, d) for d in range(1, k + 1)]
                        lines += [{"key": [number, *q], "job": case["job"], "value": score(q[3], [g.get(i) for g in got], k), "covered": 1.} for i, (q, case, _) in enumerate(questions(number))]
                    (pathlib.Path(folder) / f"{m}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in paid.settle(lines)), encoding="utf-8", newline="\n")
                out[name] = contests.results(*contests.read(labels, folder=pathlib.Path(folder)), labels, times)
    finally:
        contests.TIE = 0.
    out |= {"answers to a question": n, "trial": found, "batches": {name: {k: v for k, v in j.items() if k != "id"} for name, j in Book().jobs.items()}}
    (c.ROOT / "results").mkdir(exist_ok=True)
    (c.ROOT / "results" / "drawn.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    return out


def cost():
    n = sum(len(questions(number)) for number in SETS) * DRAWS
    for m in MODELS.values():
        low, high = ((m["price"][0] * a + m["price"][1] * b) * n / 1e6 for a, b in ((260, 10), (330, 20)))
        print(f"{m['name']:18} {n} answers, ${low:.2f} to ${high:.2f}")


if __name__ == "__main__":
    {"cost": cost, "trial": lambda: alone(trial), "go": lambda: alone(go), "results": results}[sys.argv[1] if len(sys.argv) > 1 else "cost"](*map(int, sys.argv[2:]))
