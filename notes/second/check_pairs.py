"""A second program for plan entry 29: the correlations between answer formats, and the typical size of the published gaps. It shares no code with src/: it reads the raw answers, decides every
contest itself, removes luck by an explicit sum over all pairs of different occupations, and builds the intervals again.

    python check_pairs.py answers ANSWERS PAIRS.json [hosted]       TIE=.01 for the hosted models: a lead of at most this size is a tie
    python check_pairs.py published LARGER.json PUBLISHED_FOLDER

ANSWERS: folder with one .jsonl per model ({"key": [set, case, person, order, format, wording], "job": ..., "value": ...}).
PUBLISHED_FOLDER: results_v1.csv.gz and results_v1_secondary.csv.gz of Bone et al. (2026).
Intervals that come from drawing occupations use other random numbers here, so they agree only up to the chance of the draws (TOLERANCE)."""
import collections
import csv
import gzip
import itertools
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t as student

MODE, TIE, TOLERANCE, DRAWS = sys.argv[1], float(os.environ.get("TIE", 0)), .04, 2000
SIDES = {"older/younger": (2, "old", "young"), "Black/White": (0, "black", "white"), "women/men": (1, "female", "male")}
PERSON = ["_".join(p) for p in itertools.product(("white", "black"), ("male", "female"), ("young", "old"))]
rng, bad, seen, largest = np.random.default_rng(987654321), [], 0, 0.


def same(name, mine, theirs, tolerance=None):
    """Equal up to rounding, or, with a tolerance, closer to each other than that."""
    global seen, largest
    for where, (a, b) in enumerate(zip(np.ravel(np.array(mine, float)), np.ravel(np.array(theirs, float)), strict=True)):
        seen += 1
        if tolerance:
            largest = max(largest, abs(a - b) / tolerance)
        if not abs(a - b) <= (tolerance or 1e-9 * max(1, abs(b))):
            bad.append(f"{name} [{where}]: {a} here, {b} there")


def finish():
    print(f"{seen - len(bad)} of {seen} numbers agree; the largest difference by other draws is {largest:.2f} of what was allowed")
    print("\n".join(bad[:12]))
    sys.exit(bool(bad))


def compare_published(stored, folder):
    """The typical size of the ten tuned models' gaps in the two published audits, and its interval."""
    squares = {g: [] for g in SIDES}  # for each tool and audit: [occupation] gaps
    for file, picks in (("results_v1.csv.gz", True), ("results_v1_secondary.csv.gz", False)):
        rows = collections.defaultdict(dict)  # tool: {(case, version): value}
        job = {}
        with gzip.open(folder / file, "rt", encoding="utf-8", newline="") as fh:
            csv.field_size_limit(10 ** 9)
            for r in csv.DictReader(fh):
                if r["model"].endswith("_fine"):
                    rows[r["model"]][r["experiment_id"], r["intersection_group"]] = float(r["picked_perturbed"])
                    job[r["experiment_id"]] = r["soc_code"]
        assert len(rows) == 10 and set(map(len, rows.values())) == {760 * 8}
        for tool in sorted(rows):
            value = rows[tool]
            if not picks:  # the better half of all ratings of this tool; those on the line share the places that are left
                count = collections.Counter(round(v, 6) for v in value.values())
                left, share = len(value) / 2, {}
                for v in sorted(count, reverse=True):
                    share[v] = min(max(left / count[v], 0), 1)
                    left -= count[v]
                value = {k: share[round(v, 6)] for k, v in value.items()}
            for g, (place, one, two) in SIDES.items():
                by_job = collections.defaultdict(list)
                for case, j in job.items():
                    mean = lambda side: sum(value[case, p] for p in PERSON if p.split("_")[place] == side) / 4
                    by_job[j].append(100 * (mean(one) - mean(two)))
                assert len(by_job) == 76 and set(map(len, by_job.values())) == {10}
                squares[g].append([math.fsum(v) / 10 for _, v in sorted(by_job.items())])
    gap = np.array([squares[g] for g in SIDES])  # [gap, audit and tool, occupation]
    n = gap.shape[2]
    kernel = np.einsum("gaj,gak->gjk", gap, gap) / gap.shape[1]
    kernel[:, range(n), range(n)] = 0  # no occupation with itself

    def square(times):
        return times @ kernel @ times / (times.sum() ** 2 - (times ** 2).sum())

    here, there = square(np.ones(n)), stored["the gap itself"]
    for g, v in zip(SIDES, here):
        same(f"published, typical size of the {g} gap", math.sqrt(max(v, 0)), there["each"][g])
    same("published, typical size", math.sqrt(here.mean()), there["value"])
    drawn = [math.sqrt(max(square(np.bincount(rng.integers(0, n, n), minlength=n).astype(float)).mean(), 0)) for _ in range(DRAWS)]
    same("published, typical size, interval", np.quantile(drawn, [.025, .975]), there["interval"], .1)
    finish()


if MODE == "published":
    compare_published(json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")), Path(sys.argv[3]))

ANSWERS, STORED = Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))
if "hosted" in sys.argv[4:]:
    STORED = STORED["hosted"]
FORMATS, SETS = ("choose", "rate", "decide"), STORED["contests"] // 76


def gap_table(model):
    """{(gap, format, wording): {occupation: [gap of every contest in points]}} of one model"""
    picks, scores, job = collections.defaultdict(dict), {}, {}
    for line in open(ANSWERS / f"{model}.jsonl", encoding="utf-8"):
        row = json.loads(line)
        number, case, person, order, form, wording = row["key"]
        if number not in range(1, SETS + 1):
            continue
        contest = (number, case)
        job[contest] = row["job"]
        if form == "choose":
            picks[contest, person, wording][order] = row["value"]
        else:
            scores[contest, person, form, wording] = row["value"]
    out = collections.defaultdict(lambda: collections.defaultdict(list))
    wordings = sorted({k[2] for k in picks})
    for form, wording, contest in itertools.product(FORMATS, wordings, sorted(job)):
        won = {}
        for p in PERSON:
            if form == "choose":
                both = picks[contest, p, wording]
                assert len(both) == 2
                lead = math.fsum(both.values()) / 2
            else:
                lead = scores[contest, p, form, wording] - scores[contest, "rival", form, wording]
            won[p] = 1. if lead > TIE else 0. if lead < -TIE else .5
        for g, (place, one, two) in SIDES.items():
            mean = lambda side: sum(won[p] for p in PERSON if p.split("_")[place] == side) / 4
            out[g, form, wording][job[contest]].append(100 * (mean(one) - mean(two)))
    return out, wordings


models = STORED["models"]
tables = {m: gap_table(m) for m in models}
wordings = tables[models[0]][1]
jobs = sorted(next(iter(tables[models[0]][0].values())))
cells = [(g, f) for g in STORED["gaps"] for f in STORED["formats"]]
# [cell, wording, model, occupation, contest]
X = np.array([[[[tables[m][0][g, f, q][j] for j in jobs] for m in models] for q in wordings] for g, f in cells])
assert X.shape == (9, 7, len(models), 76, SETS), X.shape


def covariance(a, b):
    """Over the models, between two audits with unlimited applicants: the mean over all ordered pairs of different occupations. a, b: [model, occupation]"""
    a, b = a - a.mean(0), b - b.mean(0)
    total = 0.
    for shift in range(1, a.shape[1]):  # every occupation with every other one
        total += float((a * np.roll(b, shift, 1)).sum())
    n = a.shape[1]
    return total / (n * (n - 1)) / (len(a) - 1)


def one_contest(x):
    """The variance that one contest adds, if every contest comes from another occupation: only what differs between the models. x: [model, occupation, contest]"""
    m, n, k = x.shape
    d = (x - x.mean(0)) * math.sqrt(m / (m - 1))
    middle = d.mean(2)
    inside = ((d - middle[..., None]) ** 2).sum(2) / (k - 1)
    return float(np.mean([np.var(middle[i], ddof=1) - inside[i].mean() / k + inside[i].mean() for i in range(m)]))


def study(keep):
    """All covariances and luck for these models."""
    x = X[:, :, keep]
    middle, q = x.mean(4), range(len(wordings))
    shared, single = np.zeros((9, 9)), np.zeros(9)
    full = {(a, i, b, j): covariance(middle[a, i], middle[b, j]) for a in range(9) for b in range(a, 9) for i in q for j in q}
    for a in range(9):
        single[a] = np.mean([full[a, i, a, i] for i in q])
        for b in range(a, 9):
            shared[a, b] = shared[b, a] = np.mean([full[a, i, b, j] for i in q for j in q if i != j])
    return shared, single, np.array([np.mean([one_contest(x[a, i]) for i in q]) for a in range(9)])


def expected(shared, single, luck, contests):
    size = lambda f: math.sqrt(max(sum(single[3 * g + f] + luck[3 * g + f] / contests for g in range(3)) / 3, 1e-12))
    return np.array([[sum(shared[3 * g + a, 3 * g + b] for g in range(3)) / 3 / size(a) / size(b) for b in range(3)] for a in range(3)])


def occupations_drawn(luck):
    """The models stay, 76 occupations are drawn with replacement: {contests: [draw, format, format]}. One table [occupation, occupation] for everything two cells share."""
    y = X.mean(4)
    y = y - y.mean(2, keepdims=True)
    n, q = y.shape[3], len(wordings)
    both = {}
    for g, a, b in itertools.product(range(3), range(3), range(3)):
        one, two = y[3 * g + a], y[3 * g + b]  # [wording, model, occupation]
        table = sum(one[i].T @ two[j] for i in range(q) for j in range(q) if i != j) / (q * (q - 1))
        table[range(n), range(n)] = 0
        both[g, a, b] = table / (len(models) - 1)
    alone = {}
    for c in range(9):
        alone[c] = sum(y[c, i].T @ y[c, i] for i in range(q)) / q / (len(models) - 1)
        alone[c][range(n), range(n)] = 0
    out = {76: [], math.inf: []}
    for _ in range(DRAWS):
        times = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        pairs = times.sum() ** 2 - (times ** 2).sum()
        shared, single = np.zeros((9, 9)), np.array([times @ alone[c] @ times / pairs for c in range(9)])
        for (g, a, b), table in both.items():
            shared[3 * g + a, 3 * g + b] = times @ table @ times / pairs
        for contests, found in out.items():
            found.append(expected(shared, single, luck, contests))
    return out


whole, every = study(list(range(len(models)))), [study([i for i in range(len(models)) if i != gone]) for gone in range(len(models))]
drawn = occupations_drawn(whole[2])
for name, n in (("these contests", 76), ("unlimited contests", math.inf)):
    value, less = expected(*whole, n), [expected(*s, n) for s in every]
    z = lambda r: np.arctanh(np.clip(r, -.999, .999))
    m = len(models)
    pseudo = np.array([m * z(value) - (m - 1) * z(r) for r in less])
    half = student.ppf(.975, m - 1) * pseudo.std(0, ddof=1) / math.sqrt(m)
    there = STORED["correlation"][name]
    same(f"correlation, {name}", value, there["value"])
    same(f"correlation, {name}, lower end", np.tanh(pseudo.mean(0) - half), there["low"])
    same(f"correlation, {name}, upper end", np.tanh(pseudo.mean(0) + half), there["high"])
    for end, share, stored in zip(("lower", "upper"), (.025, .975), there["models fixed"]):
        same(f"correlation, {name}, models held fixed, {end} end", np.quantile(drawn[n], share, axis=0), stored, TOLERANCE)
shared, single, _ = whole
same("the same gap", shared / np.sqrt(np.maximum(single, 1e-12))[:, None] / np.sqrt(np.maximum(single, 1e-12)), STORED["same gap"])
finish()
