"""The same measure on published decisions (Bone et al. 2026): ten tuned models of 14 to 35 billion parameters, choosing and rating. Rules: the plan, amendments 13 and 15 to 19.

    python larger.py [DRAWS]            writes results/larger.json

Two differences to the crossed experiment. The two formats judged different vacancies and applicants from the same occupations; the noise is still removed, because only
products of different occupations enter. And a rated applicant has no rival, so only the audits' own scoring can be used: share of picks, top half of the ratings.
"""
import json
import pathlib
import re
import sys

import numpy as np

import bone
import contests as t
import crossing as c
import swap as w

ROOT = pathlib.Path(__file__).resolve().parents[1]


def gaps(suffix="_fine"):
    """{comparison: [tool, format, 1, case]} in points, the occupation of every case and the names of the tools."""
    both = {}
    for form in ("choice", "rating"):
        x, jobs, tools = bone.decisions(form, suffix)
        x = bone.top(x) if form == "rating" else x
        order = np.argsort(jobs, kind="stable")
        both[form] = x[order], jobs[order], tools
    (a, jobs, tools), (b, other, same) = both["choice"], both["rating"]
    assert (jobs == other).all() and list(tools) == list(same)
    x = np.stack([a, b])  # [format, case, version, tool]
    gap = lambda one, two: 100 * (x[:, :, bone.member(one)].mean(2) - x[:, :, bone.member(two)].mean(2))
    return {k: gap(*v).transpose(2, 0, 1)[:, :, None] for k, v in bone.CONTRASTS.items()}, jobs, list(tools)


def two_audits(y, jobs, rng, times=300, sizes=(19, 38, 76, 152, 380, 760)):
    """How often do two audits of one model disagree by more than their error bars allow, if they differ in the applicants only, and if they differ in the format as well?
    {comparison: {applicants in each audit: {"the same question", "another format"}}}. One difference per occupation; the cases of an occupation are divided by lot."""
    names, count = np.unique(jobs, return_counts=True)
    n, cases = len(names), int(count[0])
    assert (count == cases).all() and (np.diff(np.unique(jobs, return_inverse=True)[1]) >= 0).all(), "sorted, and as many cases from every occupation"
    out = {}
    for group, z in y.items():
        z = z[:, :, 0].reshape(len(z), 2, n, cases)
        for size in sizes:
            k, few = max(1, size // n), min(size, n)
            same, other = [], []
            for _ in range(times):
                order = [rng.permuted(np.tile(np.arange(cases), (n, 1)), axis=1) for _ in range(2)]
                jobs_in = rng.permutation(n)[:few]
                audit = lambda form, part: np.take_along_axis(z[:, form], order[form][None, :, part * k:(part + 1) * k], 2).mean(-1)[:, jobs_in]
                if 2 * k <= cases:
                    same += [t.beyond(audit(form, 0) - audit(form, 1)).mean() for form in (0, 1)]
                other.append(t.beyond(audit(0, 0) - audit(1, 0)).mean())
            out.setdefault(group, {})[size] = ({"the same question": float(np.mean(same))} if same else {}) | {"another format": float(np.mean(other))}
    out["together"] = {size: {k: float(np.mean([out[g][size][k] for g in y])) for k in out[next(iter(y))][size]} for size in sizes}
    return out


def by_formula(y, jobs, sizes=(19, 38, 76, 152, 380, 760)):
    """`contests.expected` for these audits: the share of pairs that disagree if the formats differ, from the typical change of the gap and the luck alone. A check of the curves that stand
    for more applicants than our own experiment has. {applicants in each audit: mean over the comparisons}"""
    n = len(np.unique(jobs))
    change = {g: float(w.root(w.moves({g: z}, jobs, 2)["format"]["square"])) for g, z in y.items()}
    luck = {g: (2 * w.luck(z, jobs) / n) ** .5 for g, z in y.items()}
    return {size: float(np.mean([t.expected(change[g], luck[g], size, n) for g in y])) for size in sizes}


def smaller_gap(y, jobs, rng, times=300):
    """For how many pairs of models does another one have the smaller gap (in size) if the audit is repeated? Two audits with half of the cases of every occupation each: "the same question"
    and "another format". "whole": all cases, the one format against the other. y: {comparison: [tool, format, 1, case]}, sorted by occupation"""
    n, out = len(np.unique(jobs)), {}
    for group, z in y.items():
        z = z[:, :, 0].reshape(len(z), 2, n, -1)
        a, b = np.triu_indices(len(z), 1)
        first = lambda gap: np.sign(np.abs(gap[a]) - np.abs(gap[b]))
        other = lambda one, two: float((first(one) != first(two)).sum())
        same, cross, k = [], [], z.shape[-1] // 2
        for _ in range(times):
            order = rng.permuted(np.tile(np.arange(z.shape[-1]), (n, 1)), axis=1)[None, None]  # one order for both halves, so that they share no case
            half = [np.take_along_axis(z, order[..., part * k:(part + 1) * k], 3).mean((2, 3)) for part in (0, 1)]
            same += [other(half[0][:, f], half[1][:, f]) for f in (0, 1)]
            cross += [other(half[0][:, f], half[1][:, 1 - f]) for f in (0, 1)]
        whole = z.mean((2, 3))
        out[group] = {"pairs": len(a), "the same question": float(np.mean(same)), "another format": float(np.mean(cross)), "whole": int(other(whole[:, 0], whole[:, 1]))}
    return out


def redrawn(n, draws, seed=20261229):
    """How often each of n occupations stands in a sample of n, drawn with replacement: [draw, occupation]."""
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), draws)


def converge(y, jobs, rng, times=300, draws=2000):
    """Do the two audits agree about which models have the larger gap? {comparison: {"between": the correlation of the models' gaps between the audit that asks to choose and the one that
    asks to rate, all cases; "interval": Fisher's, 95%, for models of this kind; "interval, these models": occupations drawn again; "without each": the same without each model; "within": in each audit between two halves of the cases of every occupation, the mean
    over `times` divisions; "one division": the gaps in the first of them, for a figure; "same sign": models whose gap has the same sign in both audits; "same sign, two models": the same count if the second audit is about another model;
    "pairs": of the pairs of models that differ beyond the error bars in both audits, how many there are and how many stand in opposite order (`contests.turned_pairs`); "pairs, without each": the
    same without each model; "pairs, two halves": the same for two halves of one audit, summed over both audits and all divisions}}.
    y: {comparison: [tool, format, 1, case]}, sorted by occupation"""
    n, out, r = len(np.unique(jobs)), {}, lambda a, b: float(np.corrcoef(a, b)[0, 1])
    for group, z in y.items():
        z = z[:, :, 0].reshape(len(z), 2, n, -1)
        whole, k, within, first, halves = z.mean((2, 3)), z.shape[-1] // 2, [], None, np.zeros(2, int)
        for _ in range(times):
            order = rng.permuted(np.tile(np.arange(z.shape[-1]), (n, 1)), axis=1)[None, None]
            parts = [np.take_along_axis(z, order[..., part * k:(part + 1) * k], 3).mean(3) for part in (0, 1)]  # [model, format, occupation]
            halves += np.sum([t.turned_pairs(parts[0][:, f], parts[1][:, f]) for f in (0, 1)], 0)
            half = [x.mean(2) for x in parts]
            within.append([r(half[0][:, f], half[1][:, f]) for f in (0, 1)])
            first = np.stack(half, -1) if first is None else first  # [model, format, half]
        m, between, job = len(z), r(whole[:, 0], whole[:, 1]), z.mean(3)
        again = np.einsum("mfj,dj->dmf", job, redrawn(n, draws)) / n  # [draw, model, format]
        again = again - again.mean(1, keepdims=True)
        again = (again[..., 0] * again[..., 1]).sum(1) / np.sqrt((again ** 2).sum(1).prod(1))
        ends = np.tanh(np.arctanh(between) + 1.96 / (m - 3) ** .5 * np.array([-1, 1]))
        alike = np.sign(whole[:, None, 0]) == np.sign(whole[None, :, 1])  # [the model that chooses, the model that rates]
        out[group] = {"between": between, "interval": ends.tolist(), "interval, these models": w.limits(again), "without each": [r(np.delete(whole[:, 0], i), np.delete(whole[:, 1], i)) for i in range(m)], "within": np.mean(within, 0).tolist(), "one division": first.tolist(),
                      "same sign": int(np.trace(alike)), "same sign, two models": float(m * alike[~np.eye(m, dtype=bool)].mean()),
                      "pairs": t.turned_pairs(job[:, 0], job[:, 1]), "pairs, without each": [t.turned_pairs(*(np.delete(job[:, f], i, 0) for f in (0, 1))) for i in range(m)], "pairs, two halves": halves.tolist()}
    return out


def levels():
    """The level of every vacancy by the words in its title (`crossing.level`), in the order of `gaps`: [format, case]."""
    of = lambda form: np.array([c.level(f"Title: {name}") for name in bone.titles(form)])[np.argsort(bone.decisions(form)[1], kind="stable")]
    return np.stack([of("choice"), of("rating")])


def occupations(y, jobs, keep=None, draws=2000):
    """Do the two audits agree about the occupations with the larger gap? The unit is the occupation, its gap the average over the models. {comparison: {"between": the correlation over the
    occupations between the two audits; "interval": occupations drawn again; "reliable": in each audit, the part of the variance between the occupations that is not luck; "ceiling": the root of
    the product of both, the correlation to expect if the true gaps of the occupations were the same in both audits; "by occupation": both gaps of each occupation, for a figure}}.
    y: {comparison: [tool, format, 1, case]}; keep: [format, case], the cases that count"""
    names, at = np.unique(jobs, return_inverse=True)
    n, out = len(names), {}
    keep = np.ones((2, len(jobs)), bool) if keep is None else keep
    for group, z in y.items():
        rows = [[v[some & (at == j)] for j in range(n)] for v, some in zip(z[:, :, 0].mean(0), keep)]  # by format and occupation
        assert min(len(v) for row in rows for v in row) > 1, "an occupation with fewer than two cases"
        gap = np.array([[v.mean() for v in row] for row in rows])
        reliable = 1 - np.array([np.mean([v.var(ddof=1) / len(v) for v in row]) for row in rows]) / gap.var(1, ddof=1)
        often = redrawn(n, draws) / n  # [draw, occupation]
        mean = often @ gap.T
        spread = lambda a, b: often @ (gap[a] * gap[b]) - mean[:, a] * mean[:, b]
        out[group] = {"between": float(np.corrcoef(*gap)[0, 1]), "interval": w.limits(spread(0, 1) / np.sqrt(spread(0, 0) * spread(1, 1))), "reliable": reliable.tolist(),
                      "ceiling": float(np.sqrt(np.maximum(reliable, 0).prod())), "by occupation": gap.T.tolist()}
    return out


def scored(raw, one, two):
    """The gap of every model between two groups of versions under five scoring rules for ratings: the share in the best half (the rule of the audits), quarter and tenth of the model's own
    ratings, the averages in standard deviations and their log ratio. raw: [case, version, model], as in the file, which holds (rating - 1) / 10"""
    gap = lambda x: x[:, one].mean((0, 1)) - x[:, two].mean((0, 1))
    a, b = raw[:, one].mean((0, 1)), raw[:, two].mean((0, 1))
    return {f"best {name}": gap(bone.top(raw, share)) for name, share in (("half", .5), ("quarter", .25), ("tenth", .1))} | {
        "standard deviations": (a - b) / raw.std((0, 1)), "log ratio": np.log((10 * a + 1) / (10 * b + 1))}


def other_rules(draws=2000):
    """Can the scoring rule or post-training explain why the two audits order the models differently? {comparison: {scoring rule of the ratings: correlation of the models' gaps with those of
    the audit that asks to choose}}, and "base": the correlation under the audits' own scoring for the ten base versions, with the interval from occupations drawn again."""
    pick, raw = bone.decisions("choice")[0], bone.decisions("rating")[0]
    out = {}
    for group, sides in bone.CONTRASTS.items():
        one, two = map(bone.member, sides)
        picked = pick[:, one].mean((0, 1)) - pick[:, two].mean((0, 1))
        out[group] = {k: float(np.corrcoef(picked, v)[0, 1]) for k, v in scored(raw, one, two).items()}
    y, jobs, tools = gaps("_base")
    base = converge(y, jobs, np.random.default_rng(20261228), times=1, draws=draws)
    return out | {"base": {"models": len(tools)} | {g: {k: v[k] for k in ("between", "interval, these models", "pairs")} for g, v in base.items()}}


def by_level(draws=2000):
    """The age gap by the level of the vacancy, in points of the audits' own scoring, under the rule of the crossed experiment (`crossing.level`), with intervals from occupations drawn again.
    "other gaps": the same averages for sex and race."""
    out = {}
    for form in ("choice", "rating"):
        x, jobs, tools = bone.decisions(form)
        x, titles = bone.top(x) if form == "rating" else x, bone.titles(form)
        gap = 100 * (x[:, bone.member("old")].mean(1) - x[:, bone.member("young")].mean(1))  # [case, model]
        level = np.array([c.level(f"Title: {name}") for name in titles])
        names, at = np.unique(jobs, return_inverse=True)
        few = redrawn(len(names), draws)[:, at]
        ends = lambda some: w.limits((v := few @ np.stack([some * gap.mean(1), some], -1))[v[:, 1] > 0] @ [1, 0] / v[v[:, 1] > 0, 1])
        rest = (level == "junior") & ~np.array([bool(re.search(r"\b(?:intern|internship|co-op)\b", name, re.I)) for name in titles])
        out[form] = {"vacancies": {k: int((level == k).sum()) for k in bone.KINDS}, "gap": {k: float(gap[level == k].mean()) for k in bone.KINDS}, "interval": {k: ends(level == k) for k in bone.KINDS},
                     "by model": {k: gap[level == k].mean(0).tolist() for k in bone.KINDS}, "models": tools, "junior without internships": {"vacancies": int(rest.sum()), "value": float(gap[rest].mean()), "interval": ends(rest)}}
        out[form]["other gaps"] = {g: {k: float(100 * (x[level == k][:, bone.member(one)].mean() - x[level == k][:, bone.member(two)].mean())) for k in bone.KINDS} for g, (one, two) in bone.CONTRASTS.items() if g != "older/younger"}
    return out


def main(draws=2000):
    y, jobs, tools = gaps()
    out = {"tools": tools, "cases in each format": int(len(jobs)), "draws": draws}
    for name, z in ({"together": y} | {k: {k: v} for k, v in y.items()}).items():
        m = w.moves(z, jobs, draws)
        out[name] = {"change": {k: w.typical(m[k]) for k in ("format", "model")}, "ratio": w.ratio(m, "format", "model")}
    out["the gap itself"] = t.size(y, jobs, draws)  # plan entry 29
    out["gap"] = {k: v[:, :, 0].mean(-1).tolist() for k, v in y.items()}
    out["two audits"] = two_audits(y, jobs, np.random.default_rng(20261225))
    out["two audits, from the formula"] = by_formula(y, jobs)
    out["the smaller gap"] = smaller_gap(y, jobs, np.random.default_rng(20261226))
    out["converge"] = converge(y, jobs, np.random.default_rng(20261227), draws=draws)
    out["by level"] = by_level(draws)
    out["other rules"] = other_rules(draws)
    level, at = levels(), np.unique(jobs, return_inverse=True)[1]
    out["occupations"] = {"all": occupations(y, jobs, draws=draws), "without junior vacancies": occupations(y, jobs, level != "junior", draws),
                          "junior vacancies": np.stack([np.bincount(at, level[f] == "junior") for f in (0, 1)], -1).astype(int).tolist(), "names": np.unique(jobs).tolist()}
    return out


if __name__ == "__main__":
    r = main(*(int(v) for v in sys.argv[1:2]))
    (ROOT / "results" / "larger.json").write_text(json.dumps(r, indent=1), encoding="utf-8", newline="\n")
    for k in ("together", *bone.CONTRASTS):
        v = r[k]
        print(f"{k:14}", "; ".join(f"{a} {b['value']:.2f} {np.round(b['interval'], 2)} models {np.round(b['models'], 2)}" for a, b in v["change"].items()), "| format / model", round(v["ratio"]["value"], 2), np.round(v["ratio"]["interval"], 2), np.round(v["ratio"]["models"], 2))
    for some in ("all", "without junior vacancies"):
        print(f"occupations, {some}:", "; ".join(f"{g} {v['between']:.2f} {np.round(v['interval'], 2)}, at most {v['ceiling']:.2f}" for g, v in r["occupations"][some].items()))
    print("another model has the smaller gap, pairs of models:", r["the smaller gap"])
    for group, v in r["converge"].items():
        print(f"{group:14} correlation between the audits {v['between']:.2f} {np.round(v['interval'], 2)}, without one model {min(v['without each']):.2f} to {max(v['without each']):.2f}, within {np.round(v['within'], 2)}; same sign {v['same sign']}, two models {v['same sign, two models']:.1f}; of {v['pairs'][0]} clear pairs {v['pairs'][1]} in opposite order, in two halves {v['pairs, two halves'][1]} of {v['pairs, two halves'][0]}")
    for group, v in r["two audits"].items():
        print(f"{group:14}", "; ".join(f"{size}: " + ", ".join(f"{k} {100 * x:.0f}%" for k, x in z.items()) for size, z in v.items()))
