"""Reads the hosted models' answers a second time, from the tokens and probabilities that the servers reported, and compares with what paid.again() makes of them.

The two readings do not share the step that went wrong once. If a reported token begins both names ("T" for Tyrone and for Thomas), paid.py asks which name the written token
of the same answer begins. This program instead learns from all answers of the model in which way it writes each name, and gives the token to the name that starts with it.
Three checks: (1) the value, unless both readings put the same option first and the other below one in a million; (2) the words that the model wrote name the option, or the rating, that the probabilities put first; (3) every name is always cut in one way.
If a token begins both names and the model has never written the name to which it might belong, both possibilities are computed, and paid.py must lie between them.
usage: reread.py X PAID_FOLDER [NAME ...]     NAME: a file without .jsonl, for example gpt-4o-mini or gpt-4o-mini_pilot; all files if none is given. Prints no gap.
If the environment names a folder WRITE, this program's own values are written there, for the second analysis (prepare_paid.py).
"""
import collections
import json
import math
import os
import pathlib
import re
import shutil
import sys
import tempfile

x, paid = map(pathlib.Path, sys.argv[1:3])
sys.path.insert(0, str(x / "src"))
import crossing as c  # the names of the people
import paid as p  # the reading that is checked

people = {(case["set"], case["case"], person["version"]): person["name"] for case in c.load() for person in [*case["versions"], case["rival"]]}


def clean(token, before=""):
    return (token[len(before):] if before and token.startswith(before) else token).lstrip(' "\n').lower()


def two(row, options, own):
    """[probability of each option], and the probability of tokens of which this program cannot say to whom they belong. own: option -> the first pieces with which it is written."""
    found, unknown, places = [0., 0.], 0., row["places"]
    written, top = places[0]
    shared = 0.
    for token, logprob in top:
        text, share = clean(token, row["before"]), math.exp(logprob)
        fits = [bool(text) and o.lower().startswith(text) for o in options]
        if fits[0] != fits[1]:
            found[fits.index(True)] += share
        elif all(fits):
            mine = [text in own.get(o, ()) for o in options]
            if text == clean(written, row["before"]):
                shared += share
            elif mine[0] != mine[1]:
                found[mine.index(True)] += share
            else:
                unknown += share
    if shared:  # it wrote the common beginning: the next places tell which name it is
        rest, weight = [o.lower()[len(clean(written, row["before"])):] for o in options], shared
        for token_written, top in places[1:]:
            on = 0.
            for token, logprob in top:
                text, share = token.lower(), weight * math.exp(logprob)
                fits = [bool(text) and r.startswith(text) for r in rest]
                if fits[0] != fits[1]:
                    found[fits.index(True)] += share
                elif all(fits):
                    on += share if token == token_written else 0.
                    unknown += 0. if token == token_written else share
            if not on:
                break
            weight, rest = on, [r[len(token_written):] for r in rest]
    if 0 in found and max(found) > 0:
        rarest = min(math.exp(q) for _, q in top) * (weight if shared else 1.)
        found = [q or rarest for q in found]
    return found, unknown


def ten(row):
    """[probability of each rating from 1 to 10]."""
    (written, top), share = row["places"][0], collections.Counter()
    for token, logprob in top:
        digits = clean(token, row["before"]).strip(' }"\n')
        if digits.isdigit() and digits.isascii() and 1 <= int(digits) <= 10 and digits[0] != "0":
            share[int(digits)] += math.exp(logprob)
    if share[1] and not share[10]:  # the "1" may be the beginning of a ten
        if clean(written, row["before"]).strip(' }"\n') == "1" and len(row["places"]) > 1:
            zero = sum(math.exp(q) for t, q in row["places"][1][1] if t[:1] == "0")
            share[1], share[10] = share[1] * (1 - zero), share[1] * zero
        else:
            others = [(k, v) for k, v in share.items() if k > 1]
            if others and sum(k * v for k, v in others) / sum(v for _, v in others) > 5.5:
                share[1], share[10] = 0., share[1]
    return [share[k] for k in range(1, 11)]


names, bad = sys.argv[3:] or sorted(f.stem for f in paid.glob("*.jsonl")), 0
with tempfile.TemporaryDirectory() as folder:
    p.FOLDER = pathlib.Path(folder)
    for f in {f"{n}{tail}" for n in names for m in [n.replace("_pilot", "")] for n in (m, m + "_pilot") for tail in (".jsonl",)}:  # first the answers, then the tokens, which are written first
        if (paid / f).exists():
            text = (paid / f).read_bytes()
            (p.FOLDER / f).write_bytes(text[:text.rfind(b"\n") + 1])
            shutil.copy(paid / f.replace(".jsonl", "_seen.jsonl.gz"), p.FOLDER)
    kept = {f.name.replace("_seen.jsonl.gz", ""): {tuple(r["key"]): r for r in map(json.loads, p.parts(f))} for f in p.FOLDER.glob("*.gz")}
    for name in names:
        own, cuts = collections.defaultdict(set), collections.defaultdict(collections.Counter)
        for part in {name.replace("_pilot", ""), name.replace("_pilot", "") + "_pilot"} & set(kept):
            for key, row in kept[part].items():
                if key[4] == "choose" and row["places"]:
                    said = re.search(r'"choice"\s*:\s*"([^"]*)', row["text"] or "")
                    who = [people[(*key[:2], v)] for v in (key[2], "rival")]
                    if said and said.group(1).strip().lower() in [w.lower() for w in who]:
                        first = clean(row["places"][0][0], row["before"])
                        cuts[said.group(1).strip().lower()][first] += 1
        for who, seen in cuts.items():
            own[who] = set(seen)
        several = {who: dict(seen) for who, seen in cuts.items() if len(seen) > 1}
        old = {tuple(r["key"]): r["value"] for r in map(json.loads, (p.FOLDER / f"{name}.jsonl").read_text(encoding="utf-8").splitlines())}
        n, worst, words, unread, open_, neither, moved, out, tiny = 0, 0., [], 0, 0, 0, collections.Counter(), [], 0
        for a in p.again(name):
            key = tuple(a["key"])
            number, case, person, order, form, wording = key
            n += 1
            out.append({"key": a["key"], "job": a["job"], "value": None})
            if a["value"] is None:
                unread += 1
                continue
            moved[form] += abs(a["value"] - old[key]) > .5
            row = kept[name][key]
            if form == "rate":
                share, unknown = ten(row), 0.
                value = sum(k * q for k, q in enumerate(share, 1)) / sum(share)
                said = re.search(r'"rating"\s*:\s*"?(\d+)', row["text"])
                agrees = said and share[int(said.group(1)) - 1] >= .99 * max(share)
            else:
                pair = (people[(number, case, person)], people[(number, case, "rival")]) if form == "choose" else ("yes", "no")
                share, unknown = two(row, pair, {o: own[o.lower()] for o in pair})
                value = math.log(share[0] / share[1]) if min(share) > 0 else math.nan
                said = re.search(r'"(?:choice|decision)"\s*:\s*"([^"]*)', row["text"])
                fits = [said and said.group(1).strip().lower() == o.lower() for o in pair]
                neither += not any(fits)  # it wrote "none": its probabilities still say which of the two it puts first
                agrees = not any(fits) or sum(map(bool, fits)) == 1 and share[[bool(f) for f in fits].index(True)] >= .99 * max(share)
            low, high = (math.log(share[0] / (share[1] + unknown)), math.log((share[0] + unknown) / share[1])) if unknown else (value, value)
            open_ += low < 0 < high  # the model has never written the name to which a token would belong, and the winner depends on it
            value = min(max(a["value"], low), high)  # between the two possible readings nothing can be said against the program
            out[-1]["value"] = value
            certain = min(abs(value), abs(a["value"])) > math.log(1e6) and value * a["value"] > 0 and form != "rate"  # the same winner in both readings, and the other option below one in a million
            tiny += certain and abs(value - a["value"]) > 2e-3
            worst = max(worst, 0. if certain else abs(value - a["value"])) if value == value else math.inf
            if abs(value - a["value"]) > 2e-3 and "LOOK" in os.environ:
                print("   ", key[1:], pair if form != "rate" else "", "| wrote", repr(row["text"][:44]), "| main", round(a["value"], 4), "second", round(value, 4), "| places", [(w, [(t, round(math.exp(q), 4)) for t, q in top[:7]]) for w, top in row["places"][:2]])
            if not agrees:
                words.append((key, row["text"][:60], [round(q, 4) for q in share]))
        if "WRITE" in os.environ:
            folder_ = pathlib.Path(os.environ["WRITE"])
            folder_.mkdir(parents=True, exist_ok=True)
            (folder_ / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out), encoding="utf-8", newline="\n")
        ok = worst < 2e-3 and len(words) <= .002 * n and open_ <= .005 * n and neither <= .01 * n
        bad += not ok
        print(f"{'right' if ok else 'LOOK '} {name}: {n} answers read twice, largest difference {worst:.1e}, except {tiny} with the same winner and the other option below one in a million; {unread} without the form; {neither} name neither option; {open_} whose winner this program cannot decide; "
              f"{len(words)} whose words do not fit {words[:2] if words else ''}; names cut in more than one way: {len(several)} of {len(cuts)} {list(several.items())[:3] if several else ''}; "
              f"moved by more than .5 since the asking: {dict(moved)}", flush=True)
sys.exit(bool(bad))
