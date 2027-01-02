"""The comparison between answer formats, one pair of formats at a time. All parts were added after the first results had been seen (plan entries 25 and 29 to 32).

    python pairs.py [DIVISIONS]         writes results/pairs.json

1. How often do two auditors disagree, and do they order the models alike by age gap? The pooled numbers of contests.py hide that picking stands apart while rating and deciding partly agree.
2. Do two formats measure the same gap? The correlations over the models between all gaps under all formats, as in the multitrait-multimethod matrix of Campbell and Fiske, with the gaps
   as traits and the formats as methods. The hosted models get the same table if their answers are there.
3. Does one model decide it? The same correlations with every model left out in turn.
4. Do the models keep their order under the whole prompt of another auditor? Our prompts against the published ones, which choose and rate.
5. Which format shows the larger gap on average?
6. How much of Figure 3 and Table 2 is left without the model whose gaps depend most on the answer format?
7. How often do two auditors land on opposite sides of the four-fifths line (decision consistency)?
"""
import itertools
import json
import pathlib
import sys
import tempfile

import numpy as np
from scipy import stats

import bone
import contests as t
import crossing as c
import swap as w

PAIRS = {"pick, rate": (0, 1), "pick, decide": (0, 2), "rate, decide": (1, 2)}
SAME = {"pick, pick": (0, 0), "rate, rate": (1, 1), "decide, decide": (2, 2)}  # the same question asked twice


def counted(y, jobs, divisions):
    """y: {gap: [model, format, wording, contest]} with two formats. "disagree": share of pairs of audits with one wording, the same in both; "by age gap": the correlation between two
    auditors over the models, counted for the age gap averaged over the wordings"""
    beyond, order = {g: [] for g in y}, []
    for s in divisions:
        for g, x in y.items():
            one = t.by_set(x, jobs, s)
            beyond[g] += [t.beyond(one[i][:, 0] - one[1 - i][:, 1]).mean() for i in (0, 1)]
            if g == t.AGE:
                order += [np.corrcoef(one[i][:, 0].mean((-2, -1)), one[1 - i][:, 1].mean((-2, -1)))[0, 1] for i in (0, 1)]
    each = {g: float(np.mean(v)) for g, v in beyond.items()}
    return {"disagree": float(np.mean(list(each.values()))), "disagree by gap": each, "by age gap": float(np.mean(order))}


def opposite(x, jobs, sets, divisions, line=.8):
    """Decision consistency: how often do two auditors with applicants of their own, one contest for each occupation, land on opposite sides of the four-fifths line? Both use the same wording.
    x: contests won [model, format, wording, contest, version]. Returns {gap: {formats of the two: the share for every model}}"""
    out = {}
    for g in bone.CONTRASTS:
        found = {name: [] for name in SAME | PAIRS}
        for s in divisions:
            below = np.stack([t.ratio(x[..., s == k, :], g) < line - 1e-9 for k in sorted(set(s))])  # [set, model, format, wording]
            for name, (a, b) in (SAME | PAIRS).items():
                found[name].append(np.mean([(below[i, :, a] != below[j, :, b]).mean(-1) for i, j in itertools.permutations(range(len(below)), 2)], 0))
        out[g] = {name: np.mean(v, 0).tolist() for name, v in found.items()}
    return out


def agreement(x, y, jobs, sets, divisions):
    """Both measures of whether two auditors agree, by pair of formats."""
    drawn = list(t.redrawn(jobs, sets, np.random.default_rng(1), divisions))
    return {"pairs": {name: counted({g: z[:, list(f)] for g, z in y.items()}, jobs, drawn) for name, f in PAIRS.items()}, "opposite sides": opposite(x, jobs, sets, drawn)}


def cells(y, jobs):
    """The gaps without what all models have in common. A cell is a gap under an answer format, in the order [gap, format]; y: {gap: [model, format, wording, contest]}.
    Returns [cell and wording, model, occupation], the numbers of cells and wordings, and for every cell the luck of one contest, the part that differs between the models."""
    x = np.stack([w.by_job(v, jobs)[0] for v in y.values()]).transpose(0, 2, 3, 1, 4)
    gaps, formats, k, m, n = x.shape
    luck = [w.luck(v[:, f:f + 1], jobs, compared=True) for v in y.values() for f in range(formats)]
    return (x - x.mean(3, keepdims=True)).reshape(-1, m, n), gaps * formats, k, np.array(luck)


def products(x, times=None):
    """[audit, audit]: the covariance of two audits' gaps over the models, luck removed by products of different occupations. x: [audit, model, occupation], without the mean of the models.
    times: how often each occupation is drawn (all once)."""
    times = np.ones(x.shape[2]) if times is None else np.asarray(times, float)
    whole, itself = x @ times, (x * times).reshape(len(x), -1)  # the second: every occupation with itself
    pairs = times.sum() ** 2 - (times ** 2).sum()  # ordered pairs of two different occupations
    return (whole @ whole.T - itself @ itself.T) / (pairs * (x.shape[1] - 1))


def common(x, number, k, times=None):
    """What the models' gaps have in common, luck removed. x: from `cells`; times: as in `products`.
    shared [cell, cell]: the covariance over the models between audits with two different wordings; single [cell]: the variance between the models in audits with one wording."""
    every = products(x, times).reshape(number, k, number, k)
    same = np.einsum("aibi->ab", every)  # both audits with the same wording, summed over the wordings
    return (every.sum((1, 3)) - same) / (k * (k - 1)), np.diag(same) / k


def table(shared, single, luck, gaps, contests):
    """[format, format]: the correlation over the models between two auditors, all gaps together."""
    formats = len(single) // gaps
    top = shared.reshape(gaps, formats, gaps, formats)[np.arange(gaps), :, np.arange(gaps)].mean(0)
    size = np.sqrt(np.maximum((single + luck / contests).reshape(gaps, formats).mean(0), 1e-12))
    return top / size[:, None] / size


def between(y, jobs, contests=76):
    """The correlation to expect over the models between two auditors, for every two formats and all gaps together: [format, format]. Each auditor has one wording and `contests` applicants
    of their own. On the diagonal both use one format, which is the generalizability coefficient of `contests.studies`. Off the diagonal it can be below zero: the formats are fixed, so what
    they share is a covariance and no part of a variance."""
    x, number, k, luck = cells(y, jobs)
    return table(*common(x, number, k), luck, len(y), contests)


def jackknife(every, each):
    """(lower, upper) for models of this kind: a jackknife on Fisher's scale, t distribution with one degree of freedom less than models. every: the correlations of all models; each: without each."""
    fisher, models = (lambda r: np.arctanh(np.clip(r, -.999, .999))), len(each)
    pseudo = models * fisher(every) - (models - 1) * np.stack([fisher(r) for r in each])
    half = stats.t.ppf(.975, models - 1) * pseudo.std(0, ddof=1) / models ** .5
    return np.tanh(pseudo.mean(0) - half), np.tanh(pseudo.mean(0) + half)


def interval(y, jobs, contests=76):
    """The jackknife for `between`: (lower, upper), each [format, format]. In simulated studies with ten models it holds the true value in 96 to 98% (notes/coverage/cover6.py)."""
    models = len(next(iter(y.values())))
    return jackknife(between(y, jobs, contests), [between({g: np.delete(z, i, 0) for g, z in y.items()}, jobs, contests) for i in range(models)])


def fixed(y, jobs, contests=(76, np.inf), draws=2000, seed=29):
    """For these models, as for the typical changes: 95% of the values if the occupations are drawn again with replacement: {contests: (lower, upper)}. An occupation drawn twice is no pair
    of two different ones, so `common` leaves it out. The luck of one contest stays as it is."""
    rng = np.random.default_rng(seed)
    x, number, k, luck = cells(y, jobs)
    n, found = x.shape[2], {c: [] for c in contests}
    for _ in range(draws):
        parts = common(x, number, k, np.bincount(rng.integers(0, n, n), minlength=n))
        for c in contests:
            found[c].append(table(*parts, luck, len(y), c))
    return {c: (np.quantile(v, .025, axis=0), np.quantile(v, .975, axis=0)) for c, v in found.items()}


def same_gap(y, jobs):
    """Campbell and Fiske's matrix: the correlation over the models between every two gaps under every two formats, for audits with one wording each and unlimited applicants: [cell, cell],
    a cell is [gap, format]. The diagonal tells how much another wording changes."""
    shared, single = common(*cells(y, jobs)[:3])
    size = np.sqrt(np.maximum(single, 1e-12))
    return shared / size[:, None] / size


def moved(y, jobs, draws=2000):
    """How far one change of format moves a gap: the typical change in points with its interval over the occupations, and for each gap alone. y as in `counted`, with all three formats."""
    return {name: t.size({g: x[:, a] - x[:, b] for g, x in y.items()}, jobs, draws) for name, (a, b) in PAIRS.items()}


def without_each(y, jobs):
    """The correlations between the formats with unlimited applicants, for all gaps together and for each gap alone: with all models, and with every model left out in turn
    ([model, format, format])."""
    models = len(next(iter(y.values())))
    look = lambda z: {"all models": between(z, jobs, np.inf).tolist(), "without each": [between({g: np.delete(x, i, 0) for g, x in z.items()}, jobs, np.inf).tolist() for i in range(models)]}
    return {"together": look(y)} | {g: look({g: x}) for g, x in y.items()}


def prompts(ours, theirs, jobs, draws=2000, seed=30):
    """Do the models keep their order under another auditor's whole prompt? The correlation over the models between two audits with one prompt each and unlimited applicants, for all gaps together
    and for each alone. ours: {gap: [model, pick or rate, wording, contest]}; theirs: the same with one wording, about the same contests. "without each": with every model left out in turn;
    "interval": the models held fixed, the occupations drawn again; "wider": `jackknife`. None: with so few contests the models cannot be told apart in one of the two audits (their variance
    without luck is not above zero), for an interval in more than 1% of the draws."""
    models, k = next(iter(ours.values())).shape[0], next(iter(ours.values())).shape[2]
    x = {g: np.concatenate([w.by_job(v, jobs)[0].transpose(1, 2, 0, 3).reshape(-1, models, len(set(jobs))) for v in (ours[g], theirs[g])]) for g in ours}  # [audit, model, occupation]
    at = {"our pick": range(k), "our rate": range(k, 2 * k), "their pick": [2 * k], "their rate": [2 * k + 1]}
    names = [("our pick", "their pick"), ("our rate", "their rate"), ("our pick", "our rate"), ("their pick", "their rate"), ("our pick", "their rate"), ("our rate", "their pick")]

    def look(x, times=None):
        v = sum(products(z - z.mean(1, keepdims=True), times) for z in x)
        size = {a: np.diag(v)[list(i)].mean() for a, i in at.items()}
        size = {a: s ** .5 if s > 1e-12 else np.nan for a, s in size.items()}
        return np.array([v[np.ix_(list(at[a]), list(at[b]))].mean() / size[a] / size[b] for a, b in names])

    def study(x):
        rng, n = np.random.default_rng(seed), x[0].shape[2]
        every, each = look(x), [look([np.delete(z, i, 1) for z in x]) for i in range(models)]
        drawn = np.array([look(x, np.bincount(rng.integers(0, n, n), minlength=n)) for _ in range(draws)])
        wider, told = jackknife(every, each), lambda v: None if np.isnan(v) else float(v)
        ends = lambda v: None if np.isnan(v).mean() > .01 else np.nanquantile(v, (.025, .975)).tolist()
        return {f"{a}, {b}": {"value": told(every[i]), "interval": ends(drawn[:, i]), "wider": None if np.isnan(wider[0][i]) else [float(end[i]) for end in wider], "without each": [told(r[i]) for r in each]}
                for i, (a, b) in enumerate(names)}

    return {"together": study(list(x.values()))} | {g: study([z]) for g, z in x.items()}


def levels(y, jobs, draws=2000, seed=31):
    """The average gap of the models under every format, and the gap when they pick minus the gap when they rate, in points. Intervals: the occupations drawn again.
    y: {gap: [model, format, wording, contest]}"""
    rng, out = np.random.default_rng(seed), {}
    for g, v in y.items():
        z = w.by_job(v, jobs)[0].mean(2)  # [model, format, occupation]
        n = z.shape[-1]
        hold = rng.multinomial(n, np.full(n, 1 / n), size=draws) / n
        ends = lambda d: np.quantile(hold @ d, (.025, .975)).tolist()
        m = z.mean(0)
        out[g] = {"by format": {f: [float(m[i].mean()), ends(m[i])] for i, f in enumerate(c.FORMATS)}, "pick minus rate": [float((m[0] - m[1]).mean()), ends(m[0] - m[1])],
                  "pick minus rate, by model": (z[:, 0] - z[:, 1]).mean(-1).tolist()}
    return out


def ruler(v, cols, jobs, sets, ours, theirs, at):
    """The sizes in Figure 3 for the models in v (answers as `contests.read` returns them). ours, theirs: the gaps of these models under our prompts and the published ones, about contests whose
    occupations are `at`."""
    edge, orders = t.edges(v, cols)
    y, near, value = t.gaps(t.won(edge)), t.smaller_swaps(edge, orders, v, cols, jobs, 2), lambda d, j: t.size(d, j, 2)["value"]
    change = w.moves(y, jobs, 2)
    return ({"the gap itself": near["the gap itself"]["value"], "scoring rule": near["scoring rule"]["value"], "other applicants": t.nearby(y, jobs, sets)["other applicants"],
             "whole prompt": value({g: ours[g] - theirs[g] for g in ours}, at)} | {k: w.typical(change[k])["value"] for k in t.KINDS}
            | {name: value({g: x[:, a] - x[:, b] for g, x in y.items()}, jobs) for name, (a, b) in PAIRS.items()})


def within(y, jobs):
    """Two auditors with one answer format and a wording of their own: the correlation over the models, for all gaps together and each alone. {gaps: {format: {contests: correlation}}}"""
    look = lambda z: {f: {n: x["correlation"] for n, x in s["one wording"].items() if n.endswith(" contests")} for f, s in t.studies(z, jobs).items()}
    return {"together": look(y)} | {g: look({g: x}) for g, x in y.items()}


def without_one(labels, v, cols, jobs, sets, ours, theirs, at):
    """`ruler` and `within` without the model that decides most: the one without which the typical change of the answer format is smallest."""
    y = t.gaps(t.won(t.edges(v, cols)[0]))
    gone = int(np.argmin(w.moves(y, jobs, 2)["format"]["without"]))
    less = lambda z: {g: np.delete(x, gone, 0) for g, x in z.items()}
    return {"model": labels[gone], "typical changes": ruler(np.delete(v, gone, 0), cols, jobs, sets, less(ours), less(theirs), at), "one format": within(less(y), jobs)}


def correlations(y, jobs):
    out, held = {}, fixed(y, jobs)
    for name, n in (("these contests", 76), ("unlimited contests", np.inf)):
        low, high = interval(y, jobs, n)
        out[name] = {"value": between(y, jobs, n).tolist(), "low": low.tolist(), "high": high.tolist(), "models fixed": [end.tolist() for end in held[n]]}
    each = [same_gap({g: np.delete(z, i, 0) for g, z in y.items()}, jobs).tolist() for i in range(len(next(iter(y.values()))))]
    return {"correlation": out, "gaps": list(y), "formats": list(c.FORMATS), "same gap": same_gap(y, jobs).tolist(), "same gap, without each": each}


def distinct(matrix, gaps, formats=(1, 2)):
    """Discriminant validity, for people judged one at a time: does a gap agree with itself under the other format more than with any other gap? {gap: (with itself, the largest size with another)}.
    matrix: from `same_gap`, a cell is [gap, format]; formats: rate and decide."""
    m, n, (a, b) = np.array(matrix), 3, formats
    return {g: (m[i * n + a, i * n + b], max(abs(m[i * n + e, j * n + f]) for j in range(len(gaps)) if j != i for e in formats for f in formats)) for i, g in enumerate(gaps)}


def answers(labels, folder=t.ROOT / "data" / "crossing"):
    """The answers about the whole sets with their columns (`contests.read`), and the occupation and the set of every contest."""
    v, _, cols, cases = t.read(labels, folder=folder)
    whole = t.whole_sets(cases)
    cases = [cases[i] for i in whole]
    return v[..., whole], cols, np.array([r["job"] for r in cases]), np.array([r["set"] for r in cases])


def hosted(divisions=200):
    """The same for the hosted models, as `paid.results` reads them; None without their answers."""
    import paid
    stored = t.ROOT / "results" / "paid.json"
    if not stored.exists():
        return None
    labels = json.loads(stored.read_text(encoding="utf-8"))["models"]
    if not all((paid.FOLDER / f"{m}.jsonl").exists() for m in labels):
        return None
    with tempfile.TemporaryDirectory() as folder:
        for m in labels:
            (pathlib.Path(folder) / f"{m}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in paid.settle(paid.again(m))), encoding="utf-8", newline="\n")
        t.TIE = paid.ROUNDED
        try:
            v, cols, jobs, sets = answers(labels, pathlib.Path(folder))
            x = t.won(t.edges(v, cols)[0])
        finally:
            t.TIE = 0.
    y = t.gaps(x)
    return {"models": labels, "contests": len(jobs)} | correlations(y, jobs) | {"average": levels(y, jobs)} | agreement(x, y, jobs, sets, divisions)


def results(divisions=200):
    labels = [m for m in c.MODELS if (t.ROOT / "data" / "crossing" / f"{m}.jsonl").exists()]
    v, cols, jobs, sets = answers(labels)
    x, (_, *both) = t.won(t.edges(v, cols)[0]), t.both_prompts(labels)
    y = t.gaps(x)
    out = {"models": labels, "contests": len(jobs), "divisions": divisions} | agreement(x, y, jobs, sets, divisions)
    return out | correlations(y, jobs) | {"moved": moved(y, jobs), "left out": without_each(y, jobs), "average": levels(y, jobs), "whole prompts": prompts(*both), "without one": without_one(labels, v, cols, jobs, sets, *both), "hosted": hosted(divisions)}


if __name__ == "__main__":
    r = results(int(sys.argv[1]) if len(sys.argv) > 1 else 200)
    (t.ROOT / "results" / "pairs.json").write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8", newline="\n")
    np.set_printoptions(precision=2, suppress=True, linewidth=150)
    for name, x in (("our models", r), ("hosted models", r["hosted"])):
        for k, v in (x or {"pairs": {}})["pairs"].items():
            print(name, k, v)
        for g, v in (x or {"opposite sides": {}})["opposite sides"].items():
            print(f"{name}, opposite sides of .80, {g}:", {k: round(float(np.mean(z)), 3) for k, z in v.items()})
    for name, x in (("our models", r), ("hosted models", r["hosted"])):
        if x:
            for n, v in x["correlation"].items():
                print(f"{name}, {n}: value, low, high")
                print(np.hstack([np.array(v[k]) for k in ("value", "low", "high")]))
                print("models held fixed:", *(np.round(end, 2).tolist() for end in v["models fixed"]))
            print(f"{name}: {x['gaps']} under {x['formats']}, luck removed")
            print(np.array(x["same gap"]))
    for name, v in r["left out"].items():
        print(f"{name}: picking and rating, picking and deciding, rating and deciding; all models, then without each")
        print(np.array([[z[a][b] for a, b in PAIRS.values()] for z in (v["all models"], *v["without each"])]).T)
    print("without", r["without one"]["model"], {k: round(v, 2) for k, v in r["without one"]["typical changes"].items()}, "| one format, by age:", r["without one"]["one format"][t.AGE])
    for name, v in r["whole prompts"].items():
        for k, x in v.items():
            print(f"{name}, {k}:", {a: np.round(np.array(x[a], float), 2).tolist() for a in ("value", "interval", "wider", "without each")})
    for name, x in (("our models", r), ("hosted models", r["hosted"])):
        for g, v in (x or {"average": {}})["average"].items():
            print(name, g, {f: np.round([e[0], *e[1]], 1).tolist() for f, e in v["by format"].items()}, "pick minus rate", np.round([v["pick minus rate"][0], *v["pick minus rate"][1]], 1))
