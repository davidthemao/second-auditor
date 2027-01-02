"""A second program for plan entries 30 to 32. It shares no code with src/: it reads the raw answers, decides every contest itself and recomputes what the entries added.

    python check_30.py ten ANSWERS PAIRS.json CONTESTS.json       the ten models, with the published prompts (files ending in _whole)
    python check_30.py hosted ANSWERS PAIRS.json PAID.json        TIE=.01: a lead of at most this size is a tie
    python check_30.py claude ANSWERS DRAWN.json                  TIE=.000000001

Values must agree up to rounding. Intervals, and rates over random divisions of the contests, use other random numbers here and may differ by the chance of the draws."""
import collections
import itertools
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from scipy import stats

MODE, ANSWERS, FILES, TIE = sys.argv[1], Path(sys.argv[2]), [json.loads(Path(p).read_text(encoding="utf-8")) for p in sys.argv[3:]], float(os.environ.get("TIE", 0))
SIDES = {"older/younger": (2, "old", "young"), "Black/White": (0, "black", "white"), "women/men": (1, "female", "male")}
PERSON = ["_".join(p) for p in itertools.product(("white", "black"), ("male", "female"), ("young", "old"))]
FORMATS = ("choose", "rate", "decide")
rng, bad, seen, far = np.random.default_rng(24681357), [], collections.Counter(), collections.defaultdict(float)


def same(name, mine, theirs, tolerance=None):
    for a, b in zip(np.ravel(np.array(mine, float)), np.ravel(np.array(theirs, float)), strict=True):
        seen["drawn" if tolerance else "exact"] += 1
        if tolerance:
            far[name.split(",")[0]] = max(far[name.split(",")[0]], abs(a - b) / tolerance)
        if not abs(a - b) <= (tolerance or 1e-8 * max(1, abs(b))):
            bad.append(f"{name}: {a} here, {b} there")


def read(model, ending=""):
    """{(format, wording, (set, case), person): lead over the rival}, {(set, case): occupation}"""
    picks, scores, job = collections.defaultdict(list), {}, {}
    for line in open(ANSWERS / f"{model}{ending}.jsonl", encoding="utf-8"):
        r = json.loads(line)
        number, case, person, order, form, wording = r["key"]
        if number in (1, 2, 3):
            job[number, case] = r["job"]
            if form == "choose":
                picks[wording, (number, case), person].append(r["value"])
            else:
                scores[form, wording, (number, case), person] = r["value"]
    lead = {("choose", *k): sum(v) / 2 for k, v in picks.items() if len(v) == 2}
    assert len(lead) == len(picks)
    lead |= {k: v - scores[k[0], k[1], k[2], "rival"] for k, v in scores.items() if k[3] != "rival"}
    return lead, job


def point(lead):
    return 1. if lead > TIE else 0. if lead < -TIE else .5


def table(models, ending="", sets=None):
    """[gap, model, format, wording, occupation, contest] in points, who won [model, format, wording, occupation, contest, person], the share of ties"""
    every = {m: read(m, ending) for m in models}
    lead, job = every[models[0]]
    wordings, contests = sorted({k[1] for k in lead}), sorted(k for k in job if sets is None or k[0] in sets)
    forms, jobs = [f for f in FORMATS if any(k[0] == f for k in lead)], sorted(set(job.values()))
    place = {j: [c for c in contests if job[c] == j] for j in jobs}
    each = {len(v) for v in place.values()}
    assert len(each) == 1 and len(jobs) == 76
    edge = np.array([[[[[[every[m][0][f, q, c, p] for p in PERSON] for c in place[j]] for j in jobs] for q in wordings] for f in forms] for m in models])
    won = np.vectorize(point)(edge)
    gap = []
    for g, (at, one, two) in SIDES.items():
        mean = lambda side: won[..., [i for i, p in enumerate(PERSON) if p.split("_")[at] == side]].mean(-1)
        gap.append(100 * (mean(one) - mean(two)))
    return np.array(gap), won, np.abs(edge) <= TIE


def product(a, b, times=None):
    """The mean of a[i] * b[j] over all ordered pairs of different occupations, which the last axis holds."""
    times = np.ones(a.shape[-1]) if times is None else times
    return ((a * times).sum(-1) * (b * times).sum(-1) - (a * b * times * times).sum(-1)) / (times.sum() ** 2 - (times ** 2).sum())


def root(v):
    return math.sqrt(max(v, 0))


def over_models(a, b, times=None):
    """The covariance over the models of two audits, without luck. a, b: [model, occupation]"""
    return product(a - a.mean(0), b - b.mean(0), times).sum() / (len(a) - 1)


def between_formats(x):
    """[format, format] for unlimited contests. x: [gap, model, format, wording, occupation]"""
    gaps, _, formats, k, _ = x.shape
    shared, single = np.zeros((formats, formats)), np.zeros(formats)
    for g in range(gaps):
        for a in range(formats):
            single[a] += sum(over_models(x[g, :, a, i], x[g, :, a, i]) for i in range(k)) / k / gaps
            for b in range(formats):
                shared[a, b] += sum(over_models(x[g, :, a, i], x[g, :, b, j]) for i in range(k) for j in range(k) if i != j) / (k * (k - 1)) / gaps
    return shared / np.sqrt(single)[:, None] / np.sqrt(single)


def levels(x, stored):
    """x: [gap, model, format, occupation]"""
    times = rng.multinomial(76, np.full(76, 1 / 76), size=4000) / 76
    for g, name in enumerate(SIDES):
        m, there = x[g].mean(0), stored[name]
        for f, form in enumerate(FORMATS):
            same(f"average gap, {name}, {form}", m[f].mean(), there["by format"][form][0])
            same(f"interval of the average gap, {name}, {form}", np.quantile(times @ m[f], (.025, .975)), there["by format"][form][1], .25)
        same(f"pick minus rate, {name}", (m[0] - m[1]).mean(), there["pick minus rate"][0])
        same(f"interval of pick minus rate, {name}", np.quantile(times @ (m[0] - m[1]), (.025, .975)), there["pick minus rate"][1], .3)
        same(f"pick minus rate by model, {name}", (x[g, :, 0] - x[g, :, 1]).mean(-1), there["pick minus rate, by model"])


def below(won, stored, divisions=300):
    """How many audits of one contest per occupation have an impact ratio under .80? By format, and by model and format."""
    sets = won.shape[4]
    for g, (at, one, two) in SIDES.items():
        found, single = [], []
        for _ in range(divisions):
            take = np.argsort(rng.random((76, sets)), 1)  # every occupation puts its contests into the sets in its own order
            x = np.take_along_axis(won, take[None, None, None, :, :, None], 4)
            share = lambda side: x[..., [i for i, p in enumerate(PERSON) if p.split("_")[at] == side]].mean((3, 5))  # [model, format, wording, set]
            a, b = share(one), share(two)
            single.append((np.minimum(a, b) / np.maximum(a, b) < .8 - 1e-9).mean((2, 3)))
            found.append(single[-1].mean(0))
        same(f"share of audits under .80, {g}", np.mean(found, 0), stored["verdicts"]["0.8"][g]["one set below, by format"], .012)
        same(f"share of audits under .80 by model, {g}", np.mean(single, 0), stored["verdicts"]["0.8"][g]["one set below, by model and format"], .05)


def agreement(gap, won, stored, divisions=300):
    """Two auditors with applicants of their own, one contest per occupation, and the same wording: how often do their gaps differ by more than the error bar of a paired t test, and how often do
    they stand on opposite sides of .80? For every two formats; the same format twice for the second question only."""
    sets, border = gap.shape[5], stats.t.ppf(.975, 75)
    two = {"pick, pick": (0, 0), "rate, rate": (1, 1), "decide, decide": (2, 2), "pick, rate": (0, 1), "pick, decide": (0, 2), "rate, decide": (1, 2)}
    apart, sides = {k: [] for k in list(two)[3:]}, {(g, k): [] for g in SIDES for k in two}
    for _ in range(divisions):
        take = np.argsort(rng.random((76, sets)), 1)
        y = np.take_along_axis(gap, take[None, None, None, None], 5)  # [gap, model, format, wording, occupation, set]
        x = np.take_along_axis(won, take[None, None, None, :, :, None], 4)
        order = [(i, j) for i in range(sets) for j in range(sets) if i != j]
        for k in apart:
            a, b = two[k]
            z = np.stack([y[:, :, a, :, :, i] - y[:, :, b, :, :, j] for i, j in order])
            apart[k].append((np.abs(z.mean(-1)) > border * z.std(-1, ddof=1) / math.sqrt(76)).mean((0, 2, 3)))
        for g, (at, one, other) in SIDES.items():
            share = lambda side: x[..., [i for i, p in enumerate(PERSON) if p.split("_")[at] == side]].mean((3, 5))  # [model, format, wording, set]
            a, b = share(one), share(other)
            low = np.minimum(a, b) / np.maximum(a, b) < .8 - 1e-9
            for k, (f, h) in two.items():
                sides[g, k].append(np.mean([(low[:, f, :, i] != low[:, h, :, j]).mean(1) for i, j in order], 0))
    for k, v in apart.items():
        mine, there = np.mean(v, 0), stored["pairs"][k]
        same(f"two auditors disagree, {k}", mine.mean(), there["disagree"], .012)
        same(f"two auditors disagree by gap, {k}", mine, [there["disagree by gap"][g] for g in SIDES], .02)
    for (g, k), v in sides.items():
        mine, there = np.mean(v, 0), stored["opposite sides"][g][k]
        same(f"opposite sides of .80, {g}, {k}", mine.mean(), np.mean(there), .03)
        same(f"opposite sides of .80 by model, {g}, {k}", mine, there, .12)


def ten():
    pairs, main = FILES
    models = pairs["models"]
    gap, won, tied = table(models)
    x = gap.mean(-1)  # [gap, model, format, wording, occupation]
    same("ties", tied.mean(), main["ties"])
    for name, (a, b) in {"pick, rate": (0, 1), "pick, decide": (0, 2), "rate, decide": (1, 2)}.items():
        d = x[:, :, a] - x[:, :, b]
        each = product(d, d).mean((1, 2))
        same(f"change, {name}", [root(each.mean()), *(root(v) for v in each)], [pairs["moved"][name]["value"], *(pairs["moved"][name]["each"][g] for g in SIDES)])
        drawn = [root(product(d, d, np.bincount(rng.integers(0, 76, 76), minlength=76).astype(float)).mean()) for _ in range(1500)]
        same(f"interval of the change, {name}", np.quantile(drawn, (.025, .975)), pairs["moved"][name]["interval"], .15)
    for name, rows in {"together": slice(None), **{g: slice(i, i + 1) for i, g in enumerate(SIDES)}}.items():
        there = pairs["left out"][name]
        same(f"between formats, {name}", between_formats(x[rows]), there["all models"])
        for gone in range(len(models)):
            same(f"between formats, {name}, without {models[gone]}", between_formats(np.delete(x[rows], gone, 1)), there["without each"][gone])
    levels(x.mean(3), pairs["average"])
    below(won, main)
    for g, name in enumerate(SIDES):  # one answer format, each gap alone
        for f, form in enumerate(FORMATS):
            same(f"one format, {name}, {form}", one_format(gap[g:g + 1, :, f]), [main["studies by gap"][name][form]["one wording"][n]["correlation"] for n in ("these contests", "unlimited contests")])
    without_one(models, gap, usual(models), pairs["without one"])
    agreement(gap, won, pairs)
    whole_prompts(models, gap, pairs["whole prompts"], main["published prompts"])


def one_format(y):
    """Two auditors with one answer format and a wording of their own: the correlation over the models with 76 contests and with unlimited ones. y: [gap, model, wording, occupation, contest]"""
    k, m = y.shape[2], y.shape[1]
    x, shared, single, luck = y.mean(-1), 0., 0., 0.
    for g in range(len(y)):
        shared += sum(over_models(x[g, :, i], x[g, :, j]) for i in range(k) for j in range(k) if i != j) / (k * (k - 1))
        single += sum(over_models(x[g, :, i], x[g, :, i]) for i in range(k)) / k
        apart = (y[g] - y[g].mean(0)) * math.sqrt(m / (m - 1))  # what differs between the models
        luck += np.mean([one_contest(z) for z in apart.reshape(-1, *apart.shape[2:])])
    shared, single = max(shared, 0), max(single, shared, 1e-12)  # a part of the variance that would be negative counts as zero, as in the plan
    return [shared / (single + luck / 76), shared / single]


def usual(models):
    """What audits count: how often a model picks the person, averaged over both orders; a rating in the upper half of all ratings under the same wording (half a win on the middle); the chance of
    a yes. [gap, model, format, wording, occupation]"""
    out = []
    for m in models:
        values, job = collections.defaultdict(list), {}
        for line in open(ANSWERS / f"{m}.jsonl", encoding="utf-8"):
            r = json.loads(line)
            number, case, person, _, form, wording = r["key"]
            if number in (1, 2, 3) and person != "rival":
                job[number, case] = r["job"]
                values[form, wording, (number, case), person].append(r["value"])
        wordings, contests = sorted({k[1] for k in values}), sorted(job, key=lambda c: (job[c], c))
        x = np.array([[[[values[f, q, c, p] if f == "choose" else values[f, q, c, p] * 2 for p in PERSON] for c in contests] for q in wordings] for f in FORMATS])
        odds = 1 / (1 + np.exp(-np.clip(x, -700, 700)))
        score = odds.mean(-1)  # [format, wording, contest, person]
        for q in range(len(wordings)):
            middle = np.median(x[1, q, ..., 0])
            score[1, q] = np.where(x[1, q, ..., 0] > middle, 1., np.where(x[1, q, ..., 0] == middle, .5, 0.))
        score = score.reshape(*score.shape[:2], 76, -1, 8).mean(3)  # the contests stand in the order of the occupations
        side = lambda at, name: score[..., [i for i, p in enumerate(PERSON) if p.split("_")[at] == name]].mean(-1)
        out.append([100 * (side(at, one) - side(at, two)) for at, one, two in SIDES.values()])
    return np.array(out).swapaxes(0, 1)


def typical(d):
    """d: [gap, ..., occupation]"""
    return root(product(d, d).mean())


def swaps(x, axis):
    """The differences between every two models, formats or wordings. x: [gap, model, format, wording, occupation]"""
    n = x.shape[axis]
    return np.stack([np.take(x, a, axis) - np.take(x, b, axis) for a in range(n) for b in range(a)], 1)


def without_one(models, gap, counted, stored):
    """Everything in the last column of Figure 3 and in the column of Table 2 without one model."""
    x = gap.mean(-1)
    less = [typical(swaps(np.delete(x, m, 1), 2)) for m in range(len(models))]
    gone = models.index(stored["model"])
    same("the model without which the format counts least", less.index(min(less)), gone)
    x, y = np.delete(x, gone, 1), np.delete(gap, gone, 1)
    ours, theirs = (np.delete(table(models, ending, (1,))[0][..., 0], gone, 1) for ending in ("", "_whole"))
    mine = {"the gap itself": typical(x), "scoring rule": typical(x - np.delete(counted, gone, 1)), "wording": typical(swaps(x, 3)), "format": typical(swaps(x, 2)), "model": typical(swaps(x, 1)),
            "other applicants": root(np.mean([2 * one_contest(z) / 76 for z in y.reshape(-1, *y.shape[-2:])])), "whole prompt": typical(ours[:, :, :2] - theirs),
            "pick, rate": typical(x[:, :, 0] - x[:, :, 1]), "pick, decide": typical(x[:, :, 0] - x[:, :, 2]), "rate, decide": typical(x[:, :, 1] - x[:, :, 2])}
    assert set(mine) == set(stored["typical changes"])
    for k, v in mine.items():
        same(f"without one model, {k}", v, stored["typical changes"][k])
    for name, rows in {"together": slice(None), **{g: slice(i, i + 1) for i, g in enumerate(SIDES)}}.items():
        for f, form in enumerate(FORMATS):
            same(f"without one model, one format, {name}, {form}", one_format(y[rows, :, f]), [stored["one format"][name][form][n] for n in ("these contests", "unlimited contests")])


def whole_prompts(models, every, stored, main):
    """Our seven prompts and the published one about the contests of set 1."""
    ours, theirs = (table(models, ending, (1,))[0][..., 0] for ending in ("", "_whole"))  # [gap, model, format, wording, occupation]
    ours = ours[:, :, :2]
    assert theirs.shape == (3, len(models), 2, 1, 76)
    place = {"our pick": (ours, 0), "our rate": (ours, 1), "their pick": (theirs, 0), "their rate": (theirs, 1)}

    def correlation(one, two, rows, keep, times=None):
        (a, i), (b, j) = place[one], place[two]
        take = lambda z, f: z[rows][:, keep][:, :, f]  # [gap, model, wording, occupation]
        a, b = take(a, i), take(b, j)
        cov = lambda u, v, same_only: np.mean([sum(over_models(u[g, :, p], v[g, :, q], times) for g in range(len(u))) for p in range(u.shape[2]) for q in range(v.shape[2]) if p == q or not same_only])
        sizes = cov(a, a, True), cov(b, b, True)
        return cov(a, b, False) / math.sqrt(sizes[0] * sizes[1]) if min(sizes) > 1e-12 else None
    for name, rows in {"together": [0, 1, 2], **{g: [i] for i, g in enumerate(SIDES)}}.items():
        for key, there in stored[name].items():
            one, two = key.split(", ")
            for keep, value in [(list(range(len(models))), there["value"]), *(([i for i in range(len(models)) if i != gone], there["without each"][gone]) for gone in range(len(models)))]:
                mine = correlation(one, two, rows, keep)
                if mine is None or value is None:
                    same(f"order of the models, {name}, {key}: both open", mine is None, value is None)
                else:
                    same(f"order of the models, {name}, {key}", mine, value)
    there = stored["together"]["our pick, their pick"]["interval"]
    drawn = [correlation("our pick", "their pick", [0, 1, 2], list(range(len(models))), np.bincount(rng.integers(0, 76, 76), minlength=76).astype(float)) for _ in range(1200)]
    same("interval of our pick, their pick", np.quantile(drawn, (.025, .975)), there, .04)
    change, luck = [], []
    for g, name in enumerate(SIDES):
        d = ours[g] - theirs[g]
        change.append(product(d, d).mean())
        luck.append(math.sqrt(2 * np.mean([one_contest(z) for z in every[g, :, :2].reshape(-1, 76, 3)]) / 76))
        share = []
        for s in (1, 2):  # the contests of sets 2 and 3, one per occupation, against theirs about set 1
            other = by_set(models, s + 1)[g, :, :2]
            z = other - theirs[g]
            share.append((np.abs(stats.ttest_1samp(z, 0, axis=-1).statistic) > stats.t.ppf(.975, 75)).mean())
        same(f"two whole prompts, {name}, counted", np.mean(share), main["disagree"]["counted"][name])
    same("the whole prompt", root(np.mean(change)), main["whole prompt"]["value"])
    for n, there in main["disagree"]["computed shares"].items():
        mine = np.mean([2 * (1 - stats.norm.cdf(stats.norm.ppf(.975) / math.sqrt(1 + max(c, 0) * int(n) / (l * l * 76)))) for c, l in zip(change, luck)])
        same(f"two whole prompts, computed, {n}", mine, there["value"])
    for n, there in main["disagree"]["two lists"].items():  # seven prompts for each auditor: a seventh of the change stays, the rest becomes luck
        mine = [2 * (1 - stats.norm.cdf(stats.norm.ppf(.975) / math.sqrt(1 + max(c, 0) / 7 * int(n) / ((l * l + max(c, 0) * 6 / 7 / 76) * 76)))) for c, l in zip(change, luck)]
        same(f"two lists of whole prompts, {n}", np.mean(mine), there["value"])


_sets = {}


def by_set(models, number):
    if number not in _sets:
        _sets[number] = table(models, "", (number,))[0][..., 0]
    return _sets[number]


def one_contest(z):
    """The variance of one contest if every contest comes from another occupation. z: [occupation, contest]"""
    k = z.shape[1]
    inside = z.var(1, ddof=1).mean()
    return z.mean(1).var(ddof=1) + inside - inside / k


if MODE == "ten":
    ten()
elif MODE == "hosted":
    gap, won, tied = table(FILES[0]["hosted"]["models"])
    same("ties", tied.mean(), FILES[1]["ties"])
    levels(gap.mean(-1).mean(3), FILES[0]["hosted"]["average"])
    below(won, FILES[1])
    agreement(gap, won, FILES[0]["hosted"])
else:
    gap, won, tied = table(FILES[0]["all"]["models"])
    same("ties", tied.mean(), FILES[0]["all"]["ties"])
    print("ties by format:", dict(zip(FORMATS, tied.mean((0, 2, 3, 4, 5)).round(3))))
    below(won, FILES[0]["all"])
print(f"{sum(seen.values()) - len(bad)} of {sum(seen.values())} numbers agree ({seen['exact']} up to rounding, {seen['drawn']} up to the chance of the draws)")
if far:
    print("largest difference by other draws, as a share of what was allowed:", {k: round(v, 2) for k, v in far.items()})
print("\n".join(bad[:15]))
sys.exit(bool(bad))
