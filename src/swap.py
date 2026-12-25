"""How far does the reported gap move when one thing about the audit changes? Rules: the plan, amendment 13.

gap[model, format, wording, case]: share of contests won by one group minus the share won by the other, in points. A swap changes the wording, the format or the model
and nothing else; both audits use the same cases. The typical change is the root of the mean squared change over all pairs of audits that differ in this one thing.

Noise. The 76 occupations and their cases are a draw, so the raw square of a change is too large. The product of the changes in two different occupations is not. With d[j]
the change in occupation j out of J, the square without noise is (sum(d)^2 - sum(d^2)) / (J (J - 1)). A larger audit shrinks the noise and nothing else:
    change(n)^2 = floor^2 + spread / n     for an audit of n cases, each from another occupation.
"""
import itertools

import numpy as np
from scipy.stats import t as student

AXES = {"wording": 2, "format": 1, "model": 0}


def by_job(y, jobs):
    """Averages over the cases of an occupation, and the variance between cases of one occupation. y: [..., case]."""
    names, index = np.unique(jobs, return_inverse=True)
    size = np.bincount(index)
    assert (size == size[0]).all(), "every occupation needs the same number of cases"
    blocks = y[..., np.argsort(index, kind="stable")].reshape(*y.shape[:-1], len(names), size[0])
    return blocks.mean(-1), blocks.var(-1, ddof=1).mean(-1) if size[0] > 1 else np.zeros(y.shape[:-1]), size[0]


def pairs(shape):
    """For every kind of swap the pairs of audits that differ in this one thing: [cell, cell, model, model]. A cell is a place in y.reshape(-1, cases)."""
    cell = np.arange(np.prod(shape)).reshape(shape)
    model = np.broadcast_to(np.arange(shape[0])[:, None, None], shape)
    out = {}
    for name, axis in AXES.items():
        if shape[axis] == 1:
            continue
        a, b = np.array(list(itertools.combinations(range(shape[axis]), 2))).T
        out[name] = np.stack([np.take(z, i, axis).reshape(-1) for z in (cell, model) for i in (a, b)], 1)
    return out


def squares(x, pair, jobs=None):
    """The squared change of every pair without noise. x: [cell, occupation]. With jobs [draw, occupation], how often a draw holds an occupation: [draw, pair]; the product
    of an occupation with its own copy is left out."""
    d = x[pair[:, 0]] - x[pair[:, 1]]
    if jobs is None:
        n = d.shape[1]
        return (d.sum(1) ** 2 - (d ** 2).sum(1)) / (n * (n - 1))
    total = jobs.sum(1)[:, None]
    return ((jobs @ d.T) ** 2 - jobs ** 2 @ (d ** 2).T) / (total ** 2 - (jobs ** 2).sum(1)[:, None])


def moves(gaps, jobs, draws=2000, seed=20261227, weight=None):
    """gaps: {comparison: [model, format, wording, case]}. For every kind of swap the mean squared change, averaged over the comparisons: the estimate, draws of the occupations
    (what is said of these models), draws of occupations and models (of models of this kind; a model is never paired with its own copy), and each model left out.
    weight: how much each occupation counts, in the order of their names."""
    rng, first = np.random.default_rng(seed), next(iter(gaps.values()))
    shape, m, n = first.shape[:3], first.shape[0], len(np.unique(jobs))
    equal = np.ones(n) if weight is None else np.asarray(weight, float)
    few = rng.multinomial(n, np.full(n, 1 / n), draws) * equal
    who = rng.multinomial(m, np.full(m, 1 / m), draws).astype(float)
    out = {}
    for name, pair in pairs(shape).items():
        a, b = pair[:, 2], pair[:, 3]
        copies = np.where(a == b, who[:, a], who[:, a] * who[:, b])
        rec = []
        for y in gaps.values():
            x, inside, size = by_job(y, jobs)
            x = x.reshape(-1, n)
            s, c = squares(x, pair, equal[None])[0], squares(x, pair, few)
            d = y.reshape(-1, y.shape[-1])
            _, own, _ = by_job(d[pair[:, 0]] - d[pair[:, 1]], jobs)
            rec.append({"square": s.mean(), "jobs": c.mean(1), "both": (c * copies).sum(1) / np.maximum(copies.sum(1), 1e-12), "without": np.array([s[(a != i) & (b != i)].mean() for i in range(m)]),
                        "spread": ((x[pair[:, 0]] - x[pair[:, 1]]).var(-1, ddof=1) + own * (1 - 1 / size)).mean()})
        out[name] = {k: np.mean([r[k] for r in rec], 0) for k in rec[0]}
    return out


def root(x):
    return np.sqrt(np.maximum(x, 0))


def limits(x):
    return [float(v) for v in np.quantile(x, (.025, .975))]


def typical(move, n=np.inf):
    """The typical change in points with its interval over the occupations; n: for an audit of n cases, noise included."""
    return {"value": float(root(move["square"] + move["spread"] / n)), "interval": limits(root(move["jobs"] + move["spread"] / n)), "models": limits(root(move["both"] + move["spread"] / n))}


def ratio(move, a, b):
    """How many times as far does swapping a move the gap as swapping b? Intervals: for these models, for models of this kind, and a jackknife over the models."""
    value = lambda k: root(move[a][k]) / np.maximum(root(move[b][k]), 1e-9)
    m, less, whole = len(move[a]["without"]), np.log(np.maximum(value("without"), 1e-6)), np.log(max(float(value("square")), 1e-6))
    pseudo = m * whole - (m - 1) * less
    half = student.ppf(.975, m - 1) * pseudo.std(ddof=1) / m ** .5
    return {"value": float(value("square")), "interval": limits(value("jobs")), "models": limits(value("both")), "jackknife": np.exp([pseudo.mean() - half, pseudo.mean() + half]).tolist(),
            "without each": value("without").tolist()}


def both_ways(whole, *without):
    """The interval of a ratio for models AND wordings of this kind: a jackknife over each of the two on the log scale, the two variances added (their interaction counts twice, so the
    interval is a little too long rather than too short), t distribution with the degrees of freedom of Satterthwaite. without: the ratio without each model, without each wording."""
    top, mean, square, free = np.log(max(whole, 1e-6)), 0., [], []
    for less in without:
        m = len(less)
        pseudo = m * top - (m - 1) * np.log(np.maximum(less, 1e-6))
        mean, square, free = mean + pseudo.mean() - top, [*square, pseudo.var(ddof=1) / m], [*free, m - 1]
    square, free = np.array(square), np.array(free)
    half = student.ppf(.975, square.sum() ** 2 / max((square ** 2 / free).sum(), 1e-300)) * square.sum() ** .5 if square.sum() > 0 else 0.
    return np.exp([top + mean - half, top + mean + half]).tolist()


def change(rows, jobs, draws=2000, seed=20261227):
    """The typical change for pairs of audits that are given as differences, case by case: rows, one [pair, case] for every comparison."""
    n = len(np.unique(jobs))
    few, point, copies = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), draws).astype(float), [], []
    for d in rows:
        x = by_job(d.reshape(-1, d.shape[-1]), jobs)[0]
        x, pair = np.vstack([x, np.zeros(n)]), np.stack([np.arange(len(x)), np.full(len(x), len(x))], 1)
        point.append(squares(x, pair).mean())
        copies.append(squares(x, pair, few).mean(1))
    return {"value": float(root(np.mean(point))), "interval": limits(root(np.mean(copies, 0)))}


def inside(gaps, jobs):
    """The typical change in ONE occupation, noise out: products of two different cases of the same occupation."""
    out, names = {}, np.unique(jobs)
    for name, pair in pairs(next(iter(gaps.values())).shape[:3]).items():
        rec = []
        for y in gaps.values():
            z = y.reshape(-1, y.shape[-1])
            d = z[pair[:, 0]] - z[pair[:, 1]]
            x = np.stack([d[:, jobs == j] for j in names], 1)  # [pair, occupation, case]
            k = x.shape[2]
            rec.append(((x.sum(2) ** 2 - (x ** 2).sum(2)) / (k * (k - 1))).mean())
        out[name] = float(root(np.mean(rec)))
    return out


def luck(y, jobs, compared=False):
    """The noise of one contest: the variance of a gap over contests, each from another occupation, averaged over all audits in y. An audit of n contests has this over n.
    compared: only the part that differs between the models (the first axis), which is what remains when they are compared on the same contests."""
    if compared:
        y = (y - y.mean(0)) * (len(y) / (len(y) - 1)) ** .5
    mean, own, size = by_job(y, jobs)
    return float((mean.var(-1, ddof=1) + own * (1 - 1 / size)).mean())


def within(gaps, jobs):
    """One study for every answer format: the variance components of the gap for models x wordings, averaged over the comparisons, noise out. "m": the models, "w": the wordings,
    alike in all models, "mw": the wordings, different in each model."""
    models, formats, wordings = next(iter(gaps.values())).shape[:3]
    place = np.array(list(itertools.product(range(models), range(wordings))))
    a, b = np.triu_indices(len(place), 1)
    differ, pair, out = place[a] != place[b], np.stack([a, b], 1), []
    for f in range(formats):
        x = [by_job(y[:, f], jobs)[0].reshape(len(place), -1) for y in gaps.values()]
        half = lambda model, wording: float(np.mean([squares(v, pair[(differ == (model, wording)).all(1)]).mean() for v in x])) / 2  # pairs of audits that differ in this and in nothing else
        m, w, both = half(True, False), half(False, True), half(True, True)
        out.append({"m": both - w, "w": both - m, "mw": m + w - both})
    return out


PARTS = ("m", "f", "w", "mf", "mw", "fw", "mfw")


def split(half):
    """The variance components from half the squared differences of audits that differ in these things and in nothing else."""
    return {"m": half["mfw"] - half["fw"], "f": half["mfw"] - half["mw"], "w": half["mfw"] - half["mf"], "mf": half["fw"] + half["mw"] - half["w"] - half["mfw"],
            "mw": half["fw"] + half["mf"] - half["f"] - half["mfw"], "fw": half["mw"] + half["mf"] - half["m"] - half["mfw"],
            "mfw": half["m"] + half["f"] + half["w"] - half["mf"] - half["mw"] - half["fw"] + half["mfw"]}


def components(gaps, jobs, draws=0, seed=20261227):
    """Variance components of the gap for models x formats x wordings, averaged over the comparisons, noise out; and the noise of one audit with all cases: for one gap held
    against a line, and for one of two gaps that are compared on the same cases. With draws also a second result: the components for occupations and models drawn anew (a model is
    never paired with its own copy)."""
    shape = next(iter(gaps.values())).shape[:3]
    place = np.array(list(itertools.product(*map(range, shape))))
    a, b = np.triu_indices(len(place), 1)
    differ, pair = place[a] != place[b], np.stack([a, b], 1)
    x = [by_job(y, jobs)[0].reshape(len(place), -1) for y in gaps.values()]
    kind = {k: pair[(differ == [c in k for c in "mfw"]).all(1)] for k in PARTS}
    out = split({k: np.mean([squares(v, p).mean() for v in x]) / 2 for k, p in kind.items()})
    n, p = x[0].shape[1], pairs(shape)["model"]
    if draws:
        rng, m = np.random.default_rng(seed), shape[0]
        few, who, half = rng.multinomial(n, np.full(n, 1 / n), draws).astype(float), rng.multinomial(m, np.full(m, 1 / m), draws).astype(float), {}
        for k, q in kind.items():
            one, two = place[q[:, 0], 0], place[q[:, 1], 0]
            copies = np.where(one == two, who[:, one], who[:, one] * who[:, two])
            half[k] = np.mean([(squares(v, q, few) * copies).sum(1) for v in x], 0) / np.maximum(copies.sum(1), 1e-12) / 2
        again = {k: v[(who > 0).sum(1) > 1] for k, v in split(half).items()}
    found = {k: float(v) for k, v in out.items()} | {"noise of a level": float(np.mean([v.var(1, ddof=1).mean() / n for v in x])),
                                                    "noise of a comparison": float(np.mean([(v[p[:, 0]] - v[p[:, 1]]).var(1, ddof=1).mean() / n / 2 for v in x]))}
    return (found, again) if draws else found
