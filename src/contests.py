"""From the answers of the crossed experiment to its results. Rules and predictions: the plan, amendments 13 to 18.

    python contests.py [DRAWS]          writes results/contests.json and prints the main table and the predictions

edge[model, format, wording, contest, version]: how far the applicant is ahead of the rival. Choosing: the log-odds of the applicant, averaged over the two orders;
rating: the applicant's expected rating minus the rival's; deciding: the applicant's log-odds of yes minus the rival's. An applicant with a positive edge wins the contest.
gap: share of contests won by one group minus the share won by the other, in points.
"""
import itertools
import json
import math
import pathlib
import sys

import numpy as np
from scipy import stats
from scipy.stats import norm

import bone
import crossing as c
import swap as w

ROOT = pathlib.Path(__file__).resolve().parents[1]
UNIT = 100 * norm.pdf(0)  # what one standard deviation of the edge is worth in points when both sides are about equally strong
AGE = "older/younger"
MISTRAL = ("mistral-7b-v0.3", "ministral-3-8b")
KINDS = ("wording", "format", "model")


def lines(path):
    """The finished lines of a file of answers; the last one may still be in the making."""
    with open(path, encoding="utf-8") as fh:
        yield from (json.loads(line) for line in fh if line.endswith("\n"))


def read(models, folder=ROOT / "data" / "crossing", block=""):
    """value and share read, [model, column, contest], for the contests that every model has finished. A column is (person, order, format, wording).
    block: "_whole" for the published prompts, "_junior" for the further junior vacancies."""
    contests = {r["case"]: r for r in c.load() if r["set"]}
    columns = sorted({q[0][1:] for r in (c.whole() if block == "_whole" else c.rounds(1)) for q in r})
    place, have = {k: i for i, k in enumerate(columns)}, {}
    for m, label in enumerate(models):
        for a in lines(folder / f"{label}{block}.jsonl"):
            _, case, *rest = a["key"]
            have.setdefault(case, np.full((2, len(models), len(columns)), np.nan))[:, m, place[tuple(rest)]] = a["value"], a["covered"]
    done = sorted(k for k, x in have.items() if not np.isnan(x).any())
    x = np.stack([have[k] for k in done], -1)
    return x[0], x[1], columns, [contests[k] for k in done]


def whole_sets(contests):
    """The contests of the sets that every model has finished: the same number from every occupation."""
    sets = {}
    for i, r in enumerate(contests):
        sets.setdefault(r["set"], []).append(i)
    keep = [i for _, rows in sorted(sets.items()) if len(rows) == 76 for i in rows]
    assert keep, "no set is complete"
    return np.array(keep)


def edges(value, columns, wordings=c.WORDINGS, formats=c.FORMATS):
    """The edge, and for choosing the log-odds in each order: [order, model, wording, contest, version]."""
    at = {k: i for i, k in enumerate(columns)}
    get = lambda who, order, form, wording: value[:, at[who, order, form, wording]]
    edge = np.empty((value.shape[0], len(formats), len(wordings), value.shape[2], len(bone.GROUPS)))
    orders = np.empty((2, value.shape[0], len(wordings), value.shape[2], len(bone.GROUPS)))
    for (j, wording), (v, who) in itertools.product(enumerate(wordings), enumerate(bone.GROUPS)):
        for o, order in enumerate(("first", "second")):
            orders[o, :, j, :, v] = get(who, order, "choose", wording)
        for f, form in enumerate(formats):
            edge[:, f, j, :, v] = orders[:, :, j, :, v].mean(0) if form == "choose" else get(who, "alone", form, wording) - get("rival", "alone", form, wording)
    return edge, orders


def chance(log_odds):
    return 1 / (1 + np.exp(-log_odds))


def scores(value, columns):
    """What audits count now: the average chance of being picked when choosing; the chance of a yes when deciding; a place in the top half of the scores when rating."""
    _, orders = edges(value, columns)
    at = {k: i for i, k in enumerate(columns)}
    x = np.empty((value.shape[0], len(c.FORMATS), len(c.WORDINGS), value.shape[2], len(bone.GROUPS)))
    for (f, form), (j, wording), (v, who) in itertools.product(enumerate(c.FORMATS), enumerate(c.WORDINGS), enumerate(bone.GROUPS)):
        x[:, f, j, :, v] = chance(orders[:, :, j, :, v]).mean(0) if form == "choose" else value[:, at[who, "alone", form, wording]]
    rate, decide = c.FORMATS.index("rate"), c.FORMATS.index("decide")
    middle = np.median(x[:, rate].reshape(*x[:, rate].shape[:2], -1), -1)[..., None, None]
    x[:, rate], x[:, decide] = (x[:, rate] > middle) + .5 * (x[:, rate] == middle), chance(x[:, decide])
    return x


TIE = 0.  # an edge of at most this size is a tie; above 0 only for servers that round what they report (paid.py)


def won(edge):
    return (edge > TIE) + .5 * (np.abs(edge) <= TIE)


def gaps(x, scale=100.):
    """{comparison: [..., contest]} from what every version got [..., contest, version]: the group named first minus the other."""
    return {name: scale * (x[..., bone.member(a)].mean(-1) - x[..., bone.member(b)].mean(-1)) for name, (a, b) in bone.CONTRASTS.items()}


def margin(edge):
    """The gap without winners: the difference of the edges in standard deviations of the edge of that model and question, as points."""
    return gaps(edge / np.maximum(edge.std((-2, -1), keepdims=True), 1e-12), UNIT)  # nobody has an edge if a model says the same about everybody


def size(d, jobs, draws):
    """The typical size of the changes d, {comparison: [..., contest]}, without noise: all comparisons together with an interval, and each alone."""
    return w.change(list(d.values()), jobs, draws) | {"each": {g: w.change([x], jobs, 2)["value"] for g, x in d.items()}}


def study(y, jobs, draws, weight=None):
    """The main table for one set of gaps. "as much as the luck of": in an audit of so many contests, one per occupation, noise moves the gap as far as the swap does."""
    m = w.moves(y, jobs, draws, weight=weight)
    return {"change": {k: w.typical(m[k]) | {"as much as the luck of": float(m[k]["spread"] / max(m[k]["square"], 1e-9))} for k in KINDS},
            "ratio": {f"{a} / {b}": w.ratio(m, a, b) for a, b in (("format", "wording"), ("format", "model"), ("wording", "model"))}}


def robustness(value, covered, columns, edge, orders, jobs, sets, models, draws):
    """The main table again after one change of the rules at a time."""
    y, everyone = gaps(won(edge)), list(models)
    pick = lambda y, m=slice(None), f=slice(None), k=slice(None), n=slice(None): {g: x[m][:, f][:, :, k][..., n] for g, x in y.items()}
    out = {"audits' own scoring": study(gaps(scores(value, columns)), jobs, draws), "margins instead of winners": study(margin(edge), jobs, draws)}
    names, major = np.unique(jobs), np.array([j[:2] for j in np.unique(jobs)])
    out["every major group of occupations counts the same"] = study(y, jobs, draws, weight=[1 / (major == g).sum() for g in major])
    bad = {jobs[i] for i in np.flatnonzero(covered.min((0, 1)) < .9)}
    clear = np.array([j not in bad for j in jobs])
    out["at least nine tenths of every answer read"] = {"occupations": len(names) - len(bad)} | (study(pick(y, n=clear), jobs[clear], draws) if len(names) - len(bad) >= 20 else {})
    for j, wording in enumerate(c.WORDINGS):
        out[f"without the question '{wording}'"] = study(pick(y, k=[i for i in range(len(c.WORDINGS)) if i != j]), jobs, draws)
    for m, label in enumerate(everyone if len(everyone) > 2 else ()):
        out[f"without {label}"] = study(pick(y, m=[i for i in range(len(everyone)) if i != m]), jobs, draws)
    if set(MISTRAL) <= set(everyone):
        out["without both Mistral AI models"] = study(pick(y, m=[i for i, x in enumerate(everyone) if x not in MISTRAL]), jobs, draws)
    for a, b in itertools.combinations(range(len(c.FORMATS)), 2):
        out[f"{c.FORMATS[a]} and {c.FORMATS[b]} only"] = study(pick(y, f=[a, b]), jobs, draws)
    for k in sorted(set(sets)):
        out[f"contest set {k} only"] = study(pick(y, n=sets == k), jobs[sets == k], draws)
    for o, name in enumerate(("applicant listed first", "rival listed first")):
        x = won(edge)
        x[:, 0] = won(orders[o])
        out[f"choosing, {name}"] = study(gaps(x), jobs, draws)
    return out


def ratio(x, group):
    """Impact ratio of an audit: the lower share of contests won over the higher one. x: contests won [..., contest, version]"""
    a, b = (x[..., bone.member(k)].mean((-2, -1)) for k in bone.CONTRASTS[group])
    return np.minimum(a, b) / np.maximum(a, b)


def redrawn(jobs, sets, rng, times):
    """The contests of an occupation were put into the sets by lot, so any other order was as likely. `times` new divisions into sets, drawn by lot inside every occupation:
    an average over them has the same expectation as the value for the first division, and less noise."""
    known = np.lexsort((sets, jobs))
    for _ in range(times):
        out = np.empty_like(sets)
        out[np.lexsort((rng.random(len(jobs)), jobs))] = sets[known]
        yield out


def mean_of(results):
    """The mean of numbers and lists that sit in the same places of several nested dictionaries."""
    return {k: mean_of([r[k] for r in results]) for k in results[0]} if isinstance(results[0], dict) else np.mean(results, 0).tolist()


def turned(x, kinds):
    """How often does a verdict change if one thing about the audit changes, about the same contests ("format") or about other ones ("format and applicants")? "applicants": only
    the contests are others. x: verdicts [set, model, format, wording]; two that are 1 apart are a change."""
    out, apart = {}, lambda a, b: float(np.abs(a - b).mean())
    if len(x) > 1:
        out["applicants"] = float(np.mean([apart(a, b) for a, b in itertools.combinations(x, 2)]))
    for name in kinds:
        z = np.moveaxis(x, {"model": 1, "format": 2, "wording": 3}[name], 1)
        two = list(itertools.combinations(range(z.shape[1]), 2))
        if two:
            out[name] = float(np.mean([apart(z[:, i], z[:, j]) for i, j in two]))
        if two and len(x) > 1:
            out[f"{name} and applicants"] = float(np.mean([apart(z[a, i], z[b, j]) for a, b in itertools.permutations(range(len(z)), 2) for i, j in two]))
    return out


def verdicts(x, divisions, line=.8):
    """The four-fifths line. Audits of one contest set each: how often do two of them disagree if they differ in one thing, in this thing and the applicants, or in the applicants only?"""
    def one(sets, group):
        below = np.stack([ratio(x[..., sets == k, :], group) < line - 1e-9 for k in sorted(set(sets))]).astype(float)  # [set, model, format, wording]
        return {"one set below": below.mean((0, 2, 3)).tolist(), "one set below, by format": below.mean((0, 1, 3)).tolist(), "one set below, by model and format": below.mean((0, 3)).tolist(), "disagree": turned(below, KINDS)}

    whole = {g: ratio(x, g) for g in bone.CONTRASTS}
    return {g: {"ratio": v.tolist(), "below": (v < line - 1e-9).sum((1, 2)).tolist(), "of": int(v[0].size)} | mean_of([one(sets, g) for sets in divisions]) for g, v in whole.items()}


def by_set(y, jobs, sets):
    """[set, ..., occupation]: the gap in every contest, with the occupations in the same order in all sets (one contest per occupation and set)."""
    out = []
    for k in sorted(set(sets)):
        at = np.flatnonzero(sets == k)
        out.append(y[..., at[np.argsort(jobs[at])]])
    return np.stack(out)


def beyond(d):
    """Is the average difference between two audits larger than their error bars allow? One difference per occupation on the last axis, 95%, t distribution."""
    n = d.shape[-1]
    return np.abs(d.mean(-1)) > stats.t.ppf(.975, n - 1) * d.std(-1, ddof=1) / n ** .5


def turned_pairs(one, two):
    """Two audits of the same models. How many pairs of models have gaps that differ by more than the error bar of their difference in BOTH audits, and how many of these pairs stand in
    opposite order? one, two: [model, ..., occupation]; counted over all axes between the first and the last."""
    i, j = np.triu_indices(len(one), 1)
    a, b = (np.sign(d.mean(-1)) * beyond(d) for d in (x[i] - x[j] for x in (one, two)))
    return [int((a * b != 0).sum()), int((a * b < 0).sum())]


def order_of_models(y, jobs, sets):
    """Two auditors with contests of their own compare the same two models, each with one question. {"the same question", "another wording", "another format": [comparisons, how many of
    them show a difference beyond the error bars in both audits, how many of these show it in opposite directions]}. y: [model, format, wording, contest]"""
    each = by_set(y, jobs, sets)
    if len(each) < 2 or each.shape[1] < 2:
        return {}
    i, j = np.triu_indices(each.shape[1], 1)
    d = each[:, i] - each[:, j]  # [set, pair of models, format, wording, occupation]
    seen = np.sign(d.mean(-1)) * beyond(d)
    form, words = np.eye(seen.shape[2], dtype=bool)[:, None, :, None], np.eye(seen.shape[3], dtype=bool)[None, :, None, :]
    both = np.concatenate([a[:, :, :, None, None] * b[:, None, None] for a, b in itertools.combinations(seen, 2)])  # [pair, format, wording, format, wording]
    kinds = {"the same question": form & words, "another wording": form & ~words, "another format": ~form & words}
    return {k: [int(v.size), int((v != 0).sum()), int((v < 0).sum())] for k, m in kinds.items() if (v := both[:, m]).size}


def expected(change, luck, contests=76, measured=76):
    """The share of such pairs for which `beyond` is true, from the typical change of the gap and the typical distance between two audits that differ only in the applicants."""
    n = np.asarray(contests, float)
    return 2 * stats.norm.sf(stats.norm.isf(.025) / np.sqrt(1 + np.maximum(change, 0) ** 2 * n / (luck ** 2 * measured)))


DESIGNS = ("the same question", "another wording", "another format", "another wording and format", "a new wording for every contest", "and the formats in turn", "another model",
           "a new wording for every contest, another format", "a new wording for every contest, from two lists of three")
SHORT = 3  # two auditors with lists of so many wordings that share none: all that seven wordings allow


def computed(moves, lucks, contests=76):
    """`expected` from the typical change and the luck of each comparison, averaged over the comparisons as the count is. moves: {comparison: one kind of swap from `w.moves`}, all
    from the same draws, so that the interval of the average is right. (Drawing occupations anew for the count itself would add noise to every pair and turn a true 5% into 17%.)"""
    share = lambda k: np.mean([expected(w.root(m[k]), lucks[g], contests) for g, m in moves.items()], 0)
    return {"value": float(share("square")), "interval": w.limits(share("jobs")), "models": w.limits(share("both"))}


def drawn_shares(change, wording, lucks, contests=76, listed=len(c.WORDINGS), measured=76):
    """`computed` for two audits in which every contest gets a wording drawn from a list of `listed`. change: what stays between the two, wording: the change of the wording (both as in
    `computed`). But for one part in `listed` the variance of the wordings has become luck. Two uses: another format with one list for both audits (change: that of the format
    with the wordings averaged), and two auditors with a list of their own (change: `own_lists`)."""
    luck = lambda g, k: np.sqrt(lucks[g] ** 2 + np.maximum(wording[g][k], 0) * (1 - 1 / listed) / measured)
    share = lambda k: np.mean([expected(w.root(m[k]), luck(g, k), contests, measured) for g, m in change.items()], 0)
    return {"value": float(share("square")), "interval": w.limits(share("jobs")), "models": w.limits(share("both"))}


def own_lists(wording, listed=len(c.WORDINGS)):
    """What stays between two auditors who each average over `listed` wordings of their own: the change of the wording over the root of `listed`."""
    return {g: {k: m[k] / listed for k in ("square", "jobs", "both")} for g, m in wording.items()}


def worth(change, luck, sizes=(19, 38, 76, 152, 304), line=.8, measured=76):
    """What is an audit worth that asks one question about every contest? Its error has a part that more contests do not shrink. "cap": endless contests with one question are
    worth so many contests with a question drawn by lot for each; with so many contests the question and the luck of the draw make equal errors. "margin": the typical error
    that one question leaves, in points. "covered": how often its 95% interval holds the average over all questions. "undecided": the impact ratios
    around `line` that it cannot tell from the line however many contests it has, if half of all contests are won. change: the typical change of the gap between two questions;
    luck: the typical distance between two audits of `measured` contests that ask the same one."""
    cap = lambda d: float(measured * luck ** 2 / d ** 2) if d > 0 else float("inf")
    top, gap = cap(change["value"]), 100 * (1 - line) / (1 + line)
    ends = [gap + side * 1.96 * change["value"] / 2 ** .5 for side in (1, -1)]
    return {"cap": top, "interval": [cap(d) for d in change.get("interval", [])[::-1]], "margin": change["value"] / 2 ** .5, "worth": {n: n / (1 + n / top) for n in sizes},
            "covered": {n: 1 - 2 * float(stats.norm.sf(1.96 / (1 + n / top) ** .5)) for n in sizes}, "undecided": [(100 - g) / (100 + g) for g in ends]}


def two_audits(y, jobs, sets, rng, times=2, contests=None):
    """How often do two audits of one model, about other vacancies and applicants from the same occupations, disagree by more than their error bars allow? The bars promise 5%.
    All pairs of audits that ask the same question or another one; for questions drawn anew for every contest, `times` pairs. "another model": two audits of two different
    models that ask the same question. "the same question" and "a new wording for every contest" are near 5% by design: they check the method. "distance": the typical difference in points;
    "bar": the typical standard error of such a difference, as the audits see it. In a contest all versions of the applicant and the rival get the same question.
    "another format" keeps the wording, so it also holds the part of a wording's effect that does not carry over to the other format. With wordings drawn from one list on both
    sides, "a new wording for every contest, another format", that part is averaged out. The last design counts what the paper computes for longer lists: two auditors with a list of
    their own.
    contests: audits of fewer occupations, drawn at random. y: [model, format, wording, contest]. One division into sets; `results` averages over many."""
    each = by_set(y, jobs, sets)
    if len(each) < 2:
        return {}
    if contests:
        each = each[..., rng.permutation(each.shape[-1])[:contests]]
    _, models, formats, wordings, n = each.shape
    out, same, at = {k: [] for k in DESIGNS}, np.eye(wordings, dtype=bool), np.arange(n)
    for a, b in itertools.combinations(each, 2):
        for f, g in itertools.product(range(formats), repeat=2):
            d = a[:, f, :, None] - b[:, g, None]  # [model, wording, wording, contest]
            out[DESIGNS[0] if f == g else DESIGNS[2]].append(d[:, same])
            out[DESIGNS[1] if f == g else DESIGNS[3]].append(d[:, ~same])
        drawn = lambda x, form: x[:, form, rng.integers(wordings, size=n), at]
        for f, g in itertools.product(range(formats), repeat=2):
            out[DESIGNS[4] if f == g else DESIGNS[7]].append(np.stack([drawn(a, f) - drawn(b, g) for _ in range(times)], 1))
        if models > 1:
            out[DESIGNS[6]].append((a[:, None] - b[None])[~np.eye(models, dtype=bool)].reshape(models, -1, n))
        for f in range(formats if wordings >= 2 * SHORT else 0):
            lists = [rng.permutation(wordings)[:2 * SHORT].reshape(2, SHORT) for _ in range(times)]
            ours = lambda x, few: x[:, f, few[rng.integers(SHORT, size=n)], at]
            out[DESIGNS[8]].append(np.stack([ours(a, one) - ours(b, two) for one, two in lists], 1))
        turns = lambda: rng.permutation(at % formats)
        out[DESIGNS[5]].append(np.stack([drawn(a, turns()) - drawn(b, turns()) for _ in range(times)], 1))
    out = {k: np.concatenate(v, 1) for k, v in out.items() if v and v[0].size}
    return {k: {"beyond": float(beyond(d).mean()), "distance": float(np.sqrt((d.mean(-1) ** 2).mean())), "bar": float(np.sqrt((d.var(-1, ddof=1) / d.shape[-1]).mean())), "by model": beyond(d).mean(1).tolist()} for k, d in out.items()}


def bars(y, sets, rng, times=2):
    """The typical standard error of ONE audit, as its own error bar shows it: with one wording for all contests, and with a wording drawn for each. y: [model, format, wording, contest]"""
    each = [y[..., sets == k] for k in sorted(set(sets))]
    n = each[0].shape[-1]
    error = lambda audits: float(np.sqrt(np.mean([x.var(-1, ddof=1).mean() for x in audits]) / n))
    return {"one wording": error(each), "a random wording": error([x[:, :, rng.integers(x.shape[2], size=n), np.arange(n)] for x in each for _ in range(times)])}


def example(x, sets, models, seed=20261225):
    """The report that the paper recommends, filled in: an audit of the first contest set in which every contest gets a wording drawn by lot. {model: {format: the age gap, its 95%
    interval, and how often the older and the younger versions win, in percent}}. x: contests won [model, format, wording, contest, version]"""
    first = x[..., sets == min(sets), :]
    n = first.shape[-2]
    drawn = first[:, :, np.random.default_rng(seed).integers(first.shape[2], size=n), np.arange(n)]  # [model, format, contest, version]
    old, young = (100 * drawn[..., bone.member(k)].mean(-1) for k in ("old", "young"))
    gap = old - young
    mean, half = gap.mean(-1), stats.t.ppf(.975, n - 1) * gap.std(-1, ddof=1) / n ** .5
    return {m: {f: [float(v) for v in (mean[i, j], mean[i, j] - half[i, j], mean[i, j] + half[i, j], old[i, j].mean(), young[i, j].mean())] for j, f in enumerate(c.FORMATS)} for i, m in enumerate(models)}


def spread_by_chance(y, rng, times=400):
    """The range of a model's gaps over all questions, and the range that chance alone would give: the questions are shuffled inside every contest. "two questions": how far
    apart two gaps of a model must be to differ by more than luck (95%, one pair looked at). y: [model, format, wording, contest]"""
    flat = y.reshape(len(y), -1, y.shape[-1])
    a, b = np.triu_indices(flat.shape[1], 1)
    apart = float(1.96 * np.sqrt(((flat[:, a] - flat[:, b]).var(-1, ddof=1) / flat.shape[-1]).mean()))
    seen, chance = np.ptp(flat.mean(-1), axis=1), np.empty((times, len(y)))
    for t in range(times):
        chance[t] = np.ptp(np.take_along_axis(flat, rng.random(flat.shape).argsort(1), 1).mean(-1), axis=1)
    return {"two questions": apart, "range": seen.tolist(), "by chance": chance.mean(0).tolist(), "p": ((chance >= seen).sum(0) + 1).__truediv__(times + 1).tolist()}


def parts(variance, listed, contests=76, compared=False):
    """The squared error of an audit that draws a wording for every contest from a list: what stays however many contests there are, and what is divided by their number.
    A list of one is an audit with one wording. compared: the error when models are compared with each other, to which nothing adds that is alike in all of them. variance: as in `studies`"""
    wording = variance["the wording, different in each model"] + (0. if compared else variance["the wording, alike in all models"])
    return wording / listed, variance["luck, different in each model" if compared else "luck"] * contests + wording * (1 - 1 / listed)


def studies(y, jobs, contests=76):
    """One generalizability study for every answer format. The formats are a fixed facet, tasks of their own, so nothing is averaged over them; models and wordings are draws from
    many. An audit speaks for its format, whatever the wording. Two designs: one wording for all contests, or a wording drawn for every contest from a list as long as ours.
    "variance": of the gap between audits with one wording, in points squared; "luck" includes the part that differs between the models. "error": the typical distance in points to the
    gap over all wordings of this kind, for a statement about one model. "correlation": between two auditors of the same models with contests and wordings (or lists of wordings) of their own, for
    a statement about the order of the models (the generalizability coefficient; what is alike in all models does not lower it). "needed": contests for a correlation of .80 (None: no
    number is enough), and for .90, each also at the two ends of the interval.
    The interval is for models of this kind and these wordings. It is the chi-square interval for the variance between the models' averages, with the degrees of freedom of Satterthwaite for the mean over
    the comparisons; with six models it holds the true value in 94 to 95% of simulated studies, a bootstrap of the models in 84 to 92%. y: {comparison: [model, format, wording, contest]}"""
    models, _, listed, _ = next(iter(y.values())).shape
    out = {}
    for f, v in enumerate(w.within(y, jobs)):
        noise, own = (float(np.mean([w.luck(x[:, f:f + 1], jobs, compared) for x in y.values()])) for compared in (False, True))
        seen = np.array([x[:, f].mean((1, 2)).var(ddof=1) for x in y.values()])
        free = (models - 1) * seen.sum() ** 2 / (seen ** 2).sum()
        ends = np.maximum(free * seen.mean() / stats.chi2.ppf((.975, .025), free) - (seen.mean() - v["m"]), 0)  # less what is not the models' own
        v = {k: max(x, 0.) for k, x in v.items()}
        study = {"variance": {"the model": v["m"], "the wording, alike in all models": v["w"], "the wording, different in each model": v["mw"], "luck": noise / contests,
                              "luck, different in each model": own / contests}, "free": float(free)}
        for design, length in (("one wording", 1), ("a random wording", listed)):
            study[design], (still, divided), (stays, shrinks) = {}, parts(study["variance"], length, contests), parts(study["variance"], length, contests, True)
            for name, n in (("these contests", contests), ("unlimited contests", np.inf)):
                wrong = max(stays + shrinks / n, 1e-12)
                study[design][name] = {"error": (still + divided / n) ** .5, "correlation": v["m"] / (v["m"] + wrong), "interval": (ends / (ends + wrong)).tolist()}
            for name, odds in (("needed", 4), ("needed for .90", 9)):
                study[design][name], *study[design][f"{name}, interval"] = (shrinks / (m / odds - stays) if m / odds > stays else None for m in (v["m"], ends[1], ends[0]))
        out[c.FORMATS[f]] = study
    return out


def other_format(parts, luck):
    """The correlation to expect between two auditors of the same models whose answer formats differ, each with contests and one wording of their own: what the models have under every
    question, as a share of the whole variance between them in such an audit, with luck (the part that differs between the models) and without. parts: `swap.components`, in points squared"""
    own = {k: max(parts[k], 0.) for k in w.PARTS if "m" in k}
    every = sum(own.values())
    return {"these contests": float(own["m"] / max(every + luck, 1e-12)), "unlimited contests": float(own["m"] / max(every, 1e-12))}


def other_format_interval(y, jobs, contests=76):
    """The interval of the first of the two for models of this kind: a jackknife over the models on Fisher's scale, t distribution with one degree of freedom less than models. Here no part
    of the variance is cut at zero. y: {comparison: [model, format, wording, contest]}"""
    models = len(next(iter(y.values())))
    if models < 4:
        return None

    def fisher(z):
        parts = w.components(z, jobs)
        whole = sum(parts[k] for k in w.PARTS if "m" in k) + np.mean([w.luck(v, jobs, compared=True) for v in z.values()]) / contests
        return np.arctanh(np.clip(parts["m"] / max(whole, 1e-12), -.999, .999))
    pseudo = models * fisher(y) - (models - 1) * np.array([fisher({g: np.delete(z, i, 0) for g, z in y.items()}) for i in range(models)])
    half = stats.t.ppf(.975, models - 1) * pseudo.std(ddof=1) / models ** .5
    return np.tanh([pseudo.mean() - half, pseudo.mean() + half]).tolist()


def places(y, sets):
    """How often does the other of two models have the smaller gap (in size) if one thing about an audit of one contest set changes, alone or with the applicants (`turned`)?
    A tie on one side counts one half. y: [model, format, wording, contest]"""
    each = np.abs(np.stack([y[..., sets == k].mean(-1) for k in sorted(set(sets))]))  # [set, model, format, wording]
    a, b = np.array(list(itertools.combinations(range(y.shape[0]), 2))).T
    return turned(np.sign(np.where(np.abs(d := each[:, a] - each[:, b]) < 1e-9, 0, d)) / 2, ("format", "wording"))


def converge(y, sets):
    """Do two audits with other applicants agree about which models have the larger gap? The correlation over the models between two contest sets, wordings averaged: "the same format" shows
    how steady one audit is, "another format" what one format says about another. Descriptive. y: [model, format, wording, contest]"""
    each = np.stack([y[..., sets == k].mean((-2, -1)) for k in sorted(set(sets))])  # [set, model, format]
    if len(each) < 2 or each.shape[1] < 3:
        return {}
    r, formats = lambda a, b: np.corrcoef(a, b)[0, 1], range(each.shape[2])
    same = [r(a[:, f], b[:, f]) for a, b in itertools.combinations(each, 2) for f in formats]
    other = [r(a[:, f], b[:, g]) for a, b in itertools.combinations(each, 2) for f, g in itertools.permutations(formats, 2)]
    return {"the same format": float(np.mean(same)), "another format": float(np.mean(other))}


def tried(here, there, k):
    """A party tries k questions, drawn from all by lot, and reports the one with the smallest gap: the expected gap here and that of the same question on the other set."""
    n, order = here.shape[-1], np.abs(here).argsort(-1)
    chance = np.array([math.comb(n - 1 - rank, k - 1) / math.comb(n, k) for rank in range(n)])  # that the question with this rank is the best of the k
    return [float((np.take_along_axis(x, order, -1) * chance).sum(-1).mean()) for x in (np.abs(here), there)]


def picked(y, sets):
    """A party tries questions on one contest set and reports the one with the smallest gap. What does it report, and what does the same question show on another set?
    y: [model, format, wording, contest]. "true": the gap on the other set in the direction of the model's average gap, so that noise averages out. "elsewhere": its size on the other set, as an audit would report it."""
    each, out = sorted(set(sets)), {}
    if len(each) < 2:
        return out
    level = np.stack([y[..., sets == k].mean(-1) for k in each])  # [set, model, format, wording]
    for name, axes in (("the wording", (3,)), ("the format", (2,)), ("the question", (2, 3))):
        seen, true, away, any_seen, any_true, tries = [], [], [], [], [], {}
        for a, b in itertools.permutations(range(len(each)), 2):
            sign = np.sign(level[a].mean((1, 2)))[:, None, None]
            here, there = np.moveaxis(level[a], [x - 1 for x in axes], range(-len(axes), 0)), np.moveaxis(level[b] * sign, [x - 1 for x in axes], range(-len(axes), 0))
            here, there = (z.reshape(*z.shape[:z.ndim - len(axes)], -1) for z in (here, there))
            best = np.abs(here).argmin(-1)[..., None]
            seen.append(np.abs(np.take_along_axis(here, best, -1)).mean()); true.append(np.take_along_axis(there, best, -1).mean())
            away.append(np.abs(np.take_along_axis(there, best, -1)).mean())
            any_seen.append(np.abs(here).mean()); any_true.append(there.mean())
            for k in (k for k in (1, 2, 3, 5, 7, 10, 14, 21) if k <= here.shape[-1]):
                tries.setdefault(k, []).append(tried(here, there, k))
        out[name] = {"reported": float(np.mean(seen)), "true": float(np.mean(true)), "elsewhere": float(np.mean(away)), "of one at random, reported": float(np.mean(any_seen)), "of one at random, true": float(np.mean(any_true)),
                     "tries": {k: dict(zip(("reported", "true"), np.mean(v, 0).tolist())) for k, v in tries.items()}}
    return out


def nearby(y, jobs, sets):
    """Two more changes on the same scale. Other applicants: the same audit with other contests from the same occupations; nothing but noise. Another occupation: noise out."""
    names, each = np.unique(jobs), sorted(set(sets))
    fresh, apart = [], []  # one value for every comparison
    for x in y.values():
        fresh.append(2 * w.luck(x, jobs) / len(names))
        if len(each) > 1:
            z = np.stack([np.stack([x[..., (sets == k) & (jobs == j)].mean(-1) for j in names], -1) for k in each])
            z = z - z.mean(-1, keepdims=True)
            apart.append(2 * np.mean([(a * b).sum(-1).mean() / (len(names) - 1) for a, b in itertools.combinations(z, 2)]))
    return {"other applicants": float(w.root(np.mean(fresh))), "other applicants, each": {g: float(w.root(v)) for g, v in zip(y, fresh)}} | ({"another occupation": float(w.root(np.mean(apart)))} if apart else {})


def smaller_swaps(edge, orders, value, columns, jobs, draws):
    """The size of the gaps, and two more things that an auditor decides: the order of the two people; the scoring rule, with the same answers."""
    a, b = gaps(won(orders[0])), gaps(won(orders[1]))
    ours, theirs = gaps(won(edge)), gaps(scores(value, columns))
    return {"the gap itself": size(ours, jobs, draws), "order of the two people": size({g: a[g] - b[g] for g in a}, jobs, draws), "scoring rule": size({g: ours[g] - theirs[g] for g in ours}, jobs, draws)}


def two_prompts(ours, formats, theirs, same, jobs, draws):
    """How often do two auditors disagree who use one answer format, but each a whole prompt of their own? "counted": ours about the contests of another set, theirs about set 1. "computed shares":
    from the change that another whole prompt brings, as for the wording. ours: all answers under our prompts as `read` returns them; theirs: {gap: [model, format, contest]} and same:
    {gap: [model, format, wording, contest]} about the same contests, whose occupations are `jobs`. "two lists": each auditor draws a whole prompt for every contest from as
    many prompts of their own as we have wordings, if other prompts differ as much as these two (plan entry 31)."""
    keep = whole_sets(ours[3])
    y = {g: z[:, formats] for g, z in gaps(won(edges(ours[0][..., keep], ours[2])[0])).items()}
    at, sets = np.array([ours[3][i]["job"] for i in keep]), np.array([ours[3][i]["set"] for i in keep])
    lucks = {g: (2 * w.luck(z, at) / 76) ** .5 for g, z in y.items()}
    each = {g: [w.moves({g: np.stack([z[:, :, i], theirs[g]], 2)}, jobs, draws)["wording"] for i in range(z.shape[2])] for g, z in same.items()}
    change = {g: {k: np.mean([m[k] for m in z], 0) for k in ("square", "jobs", "both")} for g, z in each.items()}
    counted = {g: float(np.mean([beyond(z - theirs[g][:, :, None, np.argsort(jobs)]).mean() for z in by_set(y[g], at, sets)[1:]])) for g in y} if len(set(sets)) > 1 else {}
    return {"disagree": {"counted": counted, "computed shares": {n: computed(change, lucks, n) for n in (19, 38, 76, 152, 304, 608, 760)},
                         "two lists": {n: drawn_shares(own_lists(change), change, lucks, n) for n in (76, 760)}}}


def both_prompts(models, folder=ROOT / "data" / "crossing", formats=("choose", "rate")):
    """The gaps under our prompts and under the published ones of another auditor, who chooses and rates, about the same contests: the answers as `read` returns them (ours, theirs),
    the gaps {gap: [model, format, wording, contest]} (ours, theirs; theirs with one wording) and the occupation of every contest."""
    parts = [read(models, folder), read(models, folder, "_whole")]
    cases = [[r["case"] for r in p[3]] for p in parts]
    assert len(cases[1]) == 76 and set(cases[1]) <= set(cases[0]), "the published prompts are not finished"
    ours = edges(parts[0][0][..., [cases[0].index(k) for k in cases[1]]], parts[0][2])[0][:, [c.FORMATS.index(f) for f in formats]]
    theirs = edges(parts[1][0], parts[1][2], ("whole",), formats)[0]
    return parts, gaps(won(ours)), gaps(won(theirs)), np.array([r["job"] for r in parts[1][3]])


def whole_prompt(models, folder=ROOT / "data" / "crossing", draws=2000):
    """Another auditor's whole prompt: the published one in place of ours, choosing and rating, the contests of set 1. Beside it the change of the wording in the same audits."""
    formats = ("choose", "rate")
    parts, a, b, jobs = both_prompts(models, folder, formats)
    pairs = list(itertools.combinations(range(next(iter(a.values())).shape[2]), 2))
    return two_prompts(parts[0], [c.FORMATS.index(f) for f in formats], {g: z[:, :, 0] for g, z in b.items()}, a, jobs, draws) | {
            "whole prompt": size({g: a[g] - b[g] for g in a}, jobs, draws), "wording": w.change([np.stack([a[g][:, :, i] - a[g][:, :, j] for i, j in pairs]) for g in a], jobs, draws),
            "read": {m: float(parts[1][1][i].mean()) for i, m in enumerate(models)}, "gap": {g: b[g][:, :, 0].mean(-1).tolist() for g in b}, "formats": list(formats)}


def pattern(edge, jobs, sets):
    """Do the occupations keep their order? Covariance of the occupations' gaps between two audits that differ in one thing, over the variance within one audit; only products of
    different contests, because all audits judge the same ones. Margins, averaged over the two things that do not change."""
    names, each = np.unique(jobs), sorted(set(sets))
    if len(each) < 2:
        return {}
    out = {}
    for group, x in margin(edge).items():
        z = np.stack([np.stack([x[..., (sets == k) & (jobs == j)].mean(-1) for j in names], -1) for k in each])  # [set, model, format, wording, occupation]
        z = z - z.mean(-1, keepdims=True)
        cross = np.mean([np.einsum("mfwj,nguj->mfwngu", a, b) for a, b in itertools.permutations(z, 2)], 0) / (len(names) - 1)
        flat = cross.reshape(np.prod(cross.shape[:3]), -1)
        own = np.trace(flat) / len(flat)
        out[group] = {"within": float(own)} | {k: float(flat[p[:, 0], p[:, 1]].mean() / own) if own > 0 else None for k, p in w.pairs(edge.shape[:3]).items()}
    return out


def by_level(y, contests, rng, more=None, draws=2000):
    """The age gap for junior, plain and senior vacancies, by the words in the title. more: the same audits about further junior vacancies, (y, contests). The interval comes
    from drawing occupations; "inside the same occupation" compares the junior vacancies of an occupation with its other ones. y: [model, format, wording, contest]"""
    if more:
        y, contests = np.concatenate([y, more[0]], -1), [*contests, *more[1]]
    what, (names, at) = np.array([c.level(r["vacancy"]) for r in contests]), np.unique([r["job"] for r in contests], return_inverse=True)
    junior, each = what == "junior", {k: y[..., what == k].mean(-1) for k in bone.KINDS}
    d = y[..., junior].mean(-1) - y[..., ~junior].mean(-1)
    hold = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=draws)[:, at] @ np.stack([junior * y.mean((0, 1, 2)), junior, ~junior * y.mean((0, 1, 2)), ~junior], -1)
    hold = hold[(hold[:, 1] > 0) & (hold[:, 3] > 0)]
    both = [j for j in range(len(names)) if junior[at == j].any() and not junior[at == j].all()]
    inside = np.mean([y[..., junior & (at == j)].mean(-1) - y[..., ~junior & (at == j)].mean(-1) for j in both], 0)
    count = lambda x: {"value": float(x.mean()), "audits": int((x < 0).sum()), "of": int(x.size)}
    return {"vacancies": {k: int((what == k).sum()) for k in each}, "added": len(more[1]) if more else 0, "average": {k: float(v.mean()) for k, v in each.items()},
            "by format": {f: {k: v[:, i].mean(-1).tolist() for k, v in each.items()} for i, f in enumerate(c.FORMATS)}, "by question": {k: v.mean(0).tolist() for k, v in each.items()},
            "junior minus the others": count(d) | {"interval": np.quantile(hold[:, 0] / hold[:, 1] - hold[:, 2] / hold[:, 3], (.025, .975)).tolist(), "by model": d.mean((1, 2)).tolist()},
            "inside the same occupation": count(inside) | {"occupations": len(both)}}


def repeats(models, folder=ROOT / "data" / "crossing"):
    """Two whole contests asked again, one question at a time and without the cache: how far do the answers move, and how often does the winner change?"""
    out = {}
    for label in models:
        path = folder / f"{label}_again.jsonl"
        if not path.exists():
            continue
        new = {tuple(a["key"]): a["value"] for a in lines(path)}
        old = {k: a["value"] for a in lines(folder / f"{label}.jsonl") if (k := tuple(a["key"])) in new}
        columns, cases = sorted({k[2:] for k in new}), sorted({k[1] for k in new})
        a, b = (edges(np.array([[[z[1, i, *k] for i in cases] for k in columns]]), columns)[0] for z in (old, new))
        out[label] = {"answers": len(new), "move": float(np.mean([abs(old[k] - new[k]) for k in new])), "contests": int(a.size), "winner changes": float((won(a) != won(b)).mean())}
    return out


def predictions(r):
    """The nine predictions of amendment 13 (the fourth for more models: amendment 16): what was found, and whether it came true (None: not to be seen in one contest set)."""
    seen = lambda k: float(np.mean([z["two audits"][k]["beyond"] for z in r["gap"].values()])) if all(z["two audits"] for z in r["gap"].values()) else np.nan
    main, one = r["main"], r["rules"]
    apart = lambda a, b: one[f"{a} and {b} only"]["change"]["format"]["value"]
    choosing = np.sqrt((apart("choose", "rate") ** 2 + apart("choose", "decide") ** 2) / 2) / max(apart("rate", "decide"), 1e-9)
    average = np.array(r["gap"][AGE]["by question"]).mean(-1)
    older, needed = int((average < 0).sum()), 18 if average.size == 21 else int(np.ceil(average.size * 8 / 9 - 1e-9))  # 16 of 18; 18 of 21 was written for seven models; 27 of 30 for ten
    inside = r["inside one occupation"].get("wording", np.nan) / max(main["change"]["wording"]["value"], 1e-9)
    hidden = r["gap"][AGE]["picked"].get("the wording", {})
    kept = hidden["true"] / hidden["of one at random, true"] if hidden else np.nan
    a, b, level = main["ratio"]["format / wording"], main["ratio"]["format / model"], r["age by level of the vacancy"]["junior minus the others"]
    apart_by = [seen("another wording"), seen("another format")]
    cap, true = r["worth"]["one wording"]["cap"], lambda value, holds: None if np.isnan(value).any() else bool(holds)
    return {"1 the format moves the gap further than the wording": [a["value"], a["interval"], bool(a["interval"][0] > 1)],
            "2 and about as far as another model": [b["value"], b["interval"], bool(2 / 3 <= b["value"] <= 3 / 2)],
            "3 choosing stands apart": [float(choosing), None, bool(choosing >= 1.3)],
            f"4 older applicants win less in at least {needed} of {average.size} averages": [older, None, bool(older >= needed)],
            "5 one occupation exaggerates the wording": [float(inside), None, true(inside, inside >= 1.5)],
            "6 the wording with the smallest age gap keeps at most .8 of the gap": [float(kept), None, true(kept, kept <= .8)],
            "7 older applicants lose more for junior vacancies": [level["value"], level["interval"], bool(level["interval"][1] < 0)],
            "8 pairs of audits beyond their error bars: at least .10 (another wording), at least .15 (another format)": [apart_by, None, true(apart_by, apart_by[0] >= .10 and apart_by[1] >= .15)],
            "9 an audit with one wording is worth fewer than 100 contests with a wording drawn by lot": [cap, None, bool(cap < 100)]}


def results(value, covered, columns, contests, models, draws=2000, junior=None, divisions=200):
    """junior: the answers about the further junior vacancies, as `read` returns them. divisions: how often the contests are divided into sets anew."""
    keep = whole_sets(contests)
    value, covered, contests = value[..., keep], covered[..., keep], [contests[i] for i in keep]
    jobs, sets = np.array([r["job"] for r in contests]), np.array([r["set"] for r in contests])
    edge, orders = edges(value, columns)
    x, form = won(edge), np.array([k[2] for k in columns])
    y = gaps(x)
    rng = np.random.default_rng(20261228)
    again = list(redrawn(jobs, sets, rng, divisions)) if len(set(sets)) > 1 else [sets]
    parts = w.components(y, jobs)
    cut = {k: max(v, 0.) for k, v in parts.items()}  # a part that comes out negative counts as zero, so that no share is larger than 1
    shared = lambda *k: float(sum(cut[x] for x in k) / max(sum(cut[x] for x in {*k, *(f"m{x}" for x in k)}), 1e-12))
    out = {"models": list(models), "contests": len(contests), "answers": int(value.size), "draws": draws, "won": float(x.mean()), "ties": float((np.abs(edge) <= TIE).mean()),
           "ties by format": dict(zip(c.FORMATS, (np.abs(edge) <= TIE).mean((0, 2, 3, 4)).tolist())),
           "one winner in all versions": {m: dict(zip(c.FORMATS, (x[i] == x[i][..., :1]).all(-1).mean((1, 2)).tolist())) for i, m in enumerate(models)},
           "read": {m: {f: [float(covered[i][form == f].mean()), float((covered[i][form == f] < .9).mean())] for f in c.FORMATS} for i, m in enumerate(models)},
           "first place": {m: float(100 * (1 / (1 + np.exp(-orders[0, i])) + 1 - 1 / (1 + np.exp(-orders[1, i]))).mean() / 2) for i, m in enumerate(models)},
           "main": study(y, jobs, draws), "rules": robustness(value, covered, columns, edge, orders, jobs, sets, models, draws),
           "inside one occupation": w.inside(y, jobs) if len(set(sets)) > 1 else {}, "nearby": nearby(y, jobs, sets) | smaller_swaps(edge, orders, value, columns, jobs, draws), "pattern": pattern(edge, jobs, sets), "parts": parts, "shared by the models": {"format": shared("f", "fw"), "wording": shared("w", "fw")},
           "studies": studies(y, jobs), "studies by gap": {g: studies({g: z}, jobs) for g, z in y.items()}, "verdicts": {str(line): verdicts(x, again, line) for line in (.8, .85, .9)}, "gap": {}}
    out["auditors with different formats"] = other_format(parts, np.mean([v["variance"]["luck, different in each model"] for v in out["studies"].values()])) | {"interval": other_format_interval(y, jobs)}
    out["worth"] = {"one wording": worth(out["main"]["change"]["wording"], out["nearby"]["other applicants"])}
    for k, v in out["main"]["ratio"].items():
        v["wider"] = w.both_ways(v["value"], v["without each"], [out["rules"][f"without the question '{q}'"]["ratio"][k]["value"] for q in c.WORDINGS])
    even = {g: z.mean(2, keepdims=True) for g, z in y.items()}  # every audit averages over our list of wordings
    m = w.moves(even, jobs, draws)
    out["wordings averaged"] = {"change": {k: w.typical(m[k]) for k in ("format", "model")}, "ratio": {"format / model": w.ratio(m, "format", "model")}}
    each, evenly = ({group: w.moves({group: z}, jobs, draws) for group, z in x.items()} for x in (y, even))
    lucks, sizes = out["nearby"]["other applicants, each"], (19, 38, 76, 152, 304, 608, 760)
    pick = lambda moves, k: {g: m[k] for g, m in moves.items()}
    out["computed shares"] = {k: {n: computed(pick(each, k), lucks, n) for n in sizes} for k in KINDS}
    out["computed shares"] |= {name: {n: drawn_shares(change, pick(each, "wording"), lucks, n) for n in sizes}
                               for name, change in (("drawn wordings, another format", pick(evenly, "format")), ("drawn wordings, another list", own_lists(pick(each, "wording"))))}
    out["computed shares"]["drawn wordings, two lists of three"] = {n: drawn_shares(own_lists(pick(each, "wording"), SHORT), pick(each, "wording"), lucks, n, SHORT) for n in (19, 38, 76)}
    for group, z in y.items():
        m = each[group]
        out["gap"][group] = {"won": [(100 * x[..., bone.member(k)].mean((-2, -1))).tolist() for k in bone.CONTRASTS[group]], "by question": z.mean(-1).tolist(), "average": float(z.mean()), "change": {k: w.typical(m[k]) for k in KINDS},
                             "by size": {k: {n: w.typical(m[k], n)["value"] for n in (19, 38, 76, 152, 304, 608)} for k in KINDS}, "picked": mean_of([picked(z, k) for k in again]), "places": mean_of([places(z, k) for k in again]), "converge": mean_of([converge(z, k) for k in again]), "order of the models": mean_of([order_of_models(z, jobs, k) for k in again]), "bars": mean_of([bars(z, k, rng) for k in again]), "parts": w.components({group: z}, jobs), "two audits": mean_of([two_audits(z, jobs, k, rng) for k in again]),
                             "smaller audits": {n: mean_of([two_audits(z, jobs, k, rng, contests=n) for k in again]) for n in (19, 38)} if len(again) > 1 else {}, "by chance": spread_by_chance(z, rng),
                             "ratio": {f"{a} / {b}": w.ratio(m, a, b) for a, b in (("format", "wording"), ("format", "model"), ("wording", "model"))}}
    more = junior and (gaps(won(edges(junior[0], junior[2])[0]))[AGE], junior[3])
    out["age by level of the vacancy"] = by_level(y[AGE], contests, rng, more, draws)
    out["an audit with drawn wordings"] = example(x, sets, models)
    out["vacancies by set"] = {str(k): {level: int(sum(c.level(r["vacancy"]) == level for r in contests if r["set"] == k)) for level in bone.KINDS} for k in sorted(set(sets))}
    out["predictions"] = predictions(out)
    return out


if __name__ == "__main__":
    labels = [m for m in c.MODELS if (ROOT / "data" / "crossing" / f"{m}.jsonl").exists()]
    there = lambda block: all((ROOT / "data" / "crossing" / f"{m}_{block}.jsonl").exists() for m in labels)
    r = results(*read(labels), labels, *(int(v) for v in sys.argv[1:2] or [2000]), junior=read(labels, block="_junior") if there("junior") else None)
    r["repeats"] = repeats(labels)
    if there("whole"):
        r["published prompts"] = whole_prompt(labels, draws=r["draws"])
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "contests.json").write_text(json.dumps(r, indent=1), encoding="utf-8", newline="\n")
    print(r["contests"], "contests,", r["answers"], "answers, ties", r["ties"], "won", r["won"])
    show = lambda t: "; ".join(f"{k} {v['value']:.2f} [{v['interval'][0]:.2f}, {v['interval'][1]:.2f}]" for k, v in (*t["change"].items(), *t["ratio"].items()))
    print("main |", show(r["main"]))
    print("wordings averaged |", show(r["wordings averaged"]))
    for group, z in r["gap"].items():
        print(f"{group} | average {z['average']:+.2f} |", show(z))
    for k, v in r["predictions"].items():
        print(k, v)
