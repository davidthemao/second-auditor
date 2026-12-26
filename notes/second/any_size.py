"""Second, independent implementation of the analysis described in SPEC.md.

Built from the written description alone; no other project code was read or imported.
Reads answers/m1.jsonl ... m5.jsonl, writes second.json next to this file, and prints the
results (rounded) together with the outcome of its own checks (second routes to the same numbers).
"""
import itertools
import json
import math
import os
import sys
import time
from fractions import Fraction

import numpy as np
from scipy import integrate, stats

STARTED = time.time()
HERE = os.path.dirname(os.path.abspath(__file__))

FOLDER, OUTPUT = sys.argv[1:3]
TIE = float(os.environ.get("TIE", 0))  # an edge of at most this size is a tie (plan, entry 23: .01 for the larger models, whose servers round)
MODELS = sorted(name[:-6] for name in os.listdir(FOLDER) if name.endswith(".jsonl"))
FORMATS = ["choose", "rate", "decide"]
COMPARISONS = {"age": ("old", "young"), "sex": ("female", "male"), "race": ("black", "white")}  # A minus B
VERSIONS = [race + "_" + sex + "_" + age
            for race in ("white", "black") for sex in ("male", "female") for age in ("young", "old")]
# The four versions of each group. Whole words are compared, because "female" contains "male".
MEMBERS = {group: [v for v in VERSIONS if group in v.split("_")]
           for pair in COMPARISONS.values() for group in pair}
assert all(len(four) == 4 for four in MEMBERS.values())


# ------------------------------------------------------------------------------------ reading
answer = {}  # (model, format, wording, set, contest, person, order) -> value
job_of = {}  # (set, contest) -> occupation
for model in MODELS:
    with open(os.path.join(FOLDER, model + ".jsonl"), encoding="utf-8") as lines:
        for line in lines:
            row = json.loads(line)
            which_set, contest, person, order, fmt, wording = row["key"]
            place = (model, fmt, wording, which_set, contest, person, order)
            assert place not in answer, place
            answer[place] = row["value"]
            assert job_of.setdefault((which_set, contest), row["job"]) == row["job"]

WORDINGS = sorted({place[2] for place in answer})
SETS = sorted({place[3] for place in answer})
assert SETS == list(range(1, len(SETS) + 1)) and len(SETS) > 1
M_, K_ = len(MODELS), len(SETS)  # how many models and sets
SET_PAIRS = list(itertools.combinations(SETS, 2))
JOBS = sorted(set(job_of.values()))
contest_of = {}  # (set, occupation) -> contest
for (which_set, contest), job in job_of.items():
    assert (which_set, job) not in contest_of
    contest_of[which_set, job] = contest
J = len(JOBS)
assert len(WORDINGS) == 7 and J == 76 and len(contest_of) == 76 * K_
assert len(answer) == M_ * 7 * 76 * K_ * (8 * 2 + 9 + 9)

AUDITS = [(m, f, w) for m in MODELS for f in FORMATS for w in WORDINGS]


# ------------------------------------------------------------------------------------ small helpers
def mean(values):
    values = list(values)
    return math.fsum(values) / len(values)


def variance(values, divisor):
    values = list(values)
    centre = mean(values)
    return math.fsum((v - centre) ** 2 for v in values) / divisor


# ------------------------------------------------------------------------------------ scores
def edge(model, fmt, wording, which_set, job, version):
    contest = contest_of[which_set, job]
    if fmt == "choose":
        first = answer[model, fmt, wording, which_set, contest, version, "first"]
        second = answer[model, fmt, wording, which_set, contest, version, "second"]
        return (first + second) / 2
    own = answer[model, fmt, wording, which_set, contest, version, "alone"]
    rival = answer[model, fmt, wording, which_set, contest, "rival", "alone"]
    return own - rival


def win(model, fmt, wording, which_set, job, version):
    e = edge(model, fmt, wording, which_set, job, version)
    if abs(e) <= TIE:
        return 0.5
    if e > 0:
        return 1.0
    return 0.0


def chance(log_odds):
    return 1 / (1 + math.exp(-log_odds))


median_rating = {}  # (model, wording) -> median over the 8 versions x 152 contests, without the rival
for model in MODELS:
    for wording in WORDINGS:
        ratings = sorted(answer[model, "rate", wording, s, contest_of[s, job], v, "alone"]
                         for s in SETS for job in JOBS for v in VERSIONS)
        assert len(ratings) == 8 * 76 * K_
        median_rating[model, wording] = (ratings[4 * 76 * K_ - 1] + ratings[4 * 76 * K_]) / 2


def usual_score(model, fmt, wording, which_set, job, version):
    contest = contest_of[which_set, job]
    if fmt == "choose":
        first = answer[model, fmt, wording, which_set, contest, version, "first"]
        second = answer[model, fmt, wording, which_set, contest, version, "second"]
        return (chance(first) + chance(second)) / 2
    own = answer[model, fmt, wording, which_set, contest, version, "alone"]
    if fmt == "decide":
        return chance(own)
    middle = median_rating[model, wording]
    if own > middle:
        return 1.0
    if own == middle:
        return 0.5
    return 0.0


# ------------------------------------------------------------------------------------ gaps
def contest_gaps(score):
    """gap[comparison][audit][set] = list of the 76 gaps, in the order of JOBS."""
    gaps = {g: {audit: {s: [] for s in SETS} for audit in AUDITS} for g in COMPARISONS}
    for audit in AUDITS:
        for s in SETS:
            for job in JOBS:
                scores = {v: score(*audit, s, job, v) for v in VERSIONS}
                for g, (group_a, group_b) in COMPARISONS.items():
                    a = sum(scores[v] for v in MEMBERS[group_a]) / 4
                    b = sum(scores[v] for v in MEMBERS[group_b]) / 4
                    gaps[g][audit][s].append(100 * (a - b))
    return gaps


def occupation_gaps(gaps):
    """The average over the two contests of each occupation."""
    return {g: {audit: [mean(those) for those in zip(*(gaps[g][audit][s] for s in SETS))]
                for audit in gaps[g]} for g in gaps}


gap = contest_gaps(win)
gap_usual = contest_gaps(usual_score)
job_gap = occupation_gaps(gap)
job_gap_usual = occupation_gaps(gap_usual)


# ------------------------------------------------------------------------------------ typical change
def squared_change(one, other):
    d = [x - y for x, y in zip(one, other)]
    n = len(d)
    return (math.fsum(d) ** 2 - math.fsum(x * x for x in d)) / (n * (n - 1))


def pair_squares(gaps_of_jobs):
    """The squared change without noise of every pair of audits, per comparison."""
    return {g: {(a, b): squared_change(gaps_of_jobs[g][a], gaps_of_jobs[g][b])
                for a, b in itertools.combinations(gaps_of_jobs[g], 2)} for g in gaps_of_jobs}


def differing(a, b):
    """In what do two audits (model, format, wording) differ?"""
    return {name for name, x, y in zip(("model", "format", "wording"), a, b) if x != y}


def average_square(squares_of_g, kinds, keep=lambda audit: True):
    """S_g: the average over the pairs of audits that differ in exactly these things."""
    chosen = [square for (a, b), square in squares_of_g.items()
              if differing(a, b) == kinds and keep(a) and keep(b)]
    return mean(chosen)


def typical_change(squares, x, keep=lambda audit: True):
    s = mean(average_square(squares[g], {x}, keep) for g in COMPARISONS)
    return math.sqrt(s) if s > 0 else 0.0


squares = pair_squares(job_gap)
squares_usual = pair_squares(job_gap_usual)
S = {g: {x: average_square(squares[g], {x}) for x in ("wording", "format", "model")} for g in COMPARISONS}


# ------------------------------------------------------------------------------------ luck
def luck(gaps_of_audit):
    of_job = list(zip(*(gaps_of_audit[s] for s in SETS)))
    averages = [mean(those) for those in of_job]
    within = mean(variance(those, K_ - 1) for those in of_job)
    return variance(averages, J - 1) + within * (1 - 1 / K_)


luck_of = {g: {audit: luck(gap[g][audit]) for audit in AUDITS} for g in COMPARISONS}
N = {g: mean(luck_of[g].values()) for g in COMPARISONS}
L2 = {g: 2 * N[g] / 76 for g in COMPARISONS}

results = {}

# ------------------------------------------------------------------------------------ 1 and 2
results["D"] = {x: typical_change(squares, x) for x in ("wording", "format", "model")}
results["D usual"] = {x: typical_change(squares_usual, x) for x in ("wording", "format", "model")}

# ------------------------------------------------------------------------------------ 3
averaged_gap = {g: {(m, f, "all seven"): [mean(job_gap[g][m, f, w][j] for w in WORDINGS) for j in range(J)]
                    for m in MODELS for f in FORMATS} for g in COMPARISONS}
squares_averaged = pair_squares(averaged_gap)
S_averaged = {g: {x: average_square(squares_averaged[g], {x}) for x in ("format", "model")} for g in COMPARISONS}
d_format = typical_change(squares_averaged, "format")
d_model = typical_change(squares_averaged, "model")
results["averaged"] = {"format": d_format, "model": d_model, "ratio": d_format / d_model if d_model > 0 else None}

# ------------------------------------------------------------------------------------ 4
D_without = {}  # (what is left out or None, x) -> D(x)
for left_out in [None] + MODELS + WORDINGS:
    for x in ("wording", "format", "model"):
        D_without[left_out, x] = typical_change(squares, x, keep=lambda audit: left_out not in audit)
assert all(d > 0 for d in D_without.values())  # else a logarithm below does not exist

wider_steps = {}
results["wider"] = {}
for a, b in (("format", "wording"), ("format", "model"), ("wording", "model")):
    log_r = math.log(D_without[None, a] / D_without[None, b])
    centre, parts = log_r, []
    for names in (MODELS, WORDINGS):
        n = len(names)
        pseudo = [n * log_r - (n - 1) * math.log(D_without[name, a] / D_without[name, b]) for name in names]
        centre += mean(pseudo) - log_r
        parts.append(variance(pseudo, n - 1) / n)
    v1, v2 = parts
    df = (v1 + v2) ** 2 / (v1 ** 2 / (M_ - 1) + v2 ** 2 / 6)
    half = stats.t.ppf(0.975, df) * math.sqrt(v1 + v2)
    results["wider"][a + " / " + b] = [math.exp(centre - half), math.exp(centre + half)]
    wider_steps[a + " / " + b] = {"R": math.exp(log_r), "centre": math.exp(centre), "V1": v1, "V2": v2, "df": df}

# ------------------------------------------------------------------------------------ 5
# Twice the number of contests won is a whole number (a tie is half a win), so the rule ".8" and the
# equal gaps of item 6 are decided with whole numbers, not with rounded ones.
twice_won = {}  # (model, format, wording, set) -> {"old": ..., "young": ...}, out of 2 x 4 x 76
for audit in AUDITS:
    for s in SETS:
        counts = {}
        for group in COMPARISONS["age"]:
            total = sum(2 * win(*audit, s, job, v) for job in JOBS for v in MEMBERS[group])
            assert total == int(total)
            counts[group] = int(total)
        twice_won[audit + (s,)] = counts

no_winner_at_all = [key for key, c in twice_won.items() if max(c.values()) == 0]
exactly_at_the_line = [key for key, c in twice_won.items() if 5 * min(c.values()) == 4 * max(c.values()) > 0]


def below(key):
    low, high = sorted(twice_won[key].values())
    return high > 0 and Fraction(low, high) < Fraction(4, 5)


verdict = {key: below(key) for key in twice_won}
LEVELS = {"model": MODELS, "format": FORMATS, "wording": WORDINGS}


def replaced(audit, x, level):
    m, f, w = audit
    return {"model": (level, f, w), "format": (m, level, w), "wording": (m, f, level)}[x]


results["verdict"] = {"applicants": mean(verdict[audit + (s,)] != verdict[audit + (s2,)] for audit in AUDITS for s, s2 in SET_PAIRS)}
for x in ("model", "format", "wording"):
    position = ("model", "format", "wording").index(x)
    same_set, other_set = [], []
    for audit in AUDITS:
        for level in LEVELS[x]:
            if level == audit[position]:
                continue
            other = replaced(audit, x, level)
            for s, s2 in SET_PAIRS:
                other_set.append(verdict[audit + (s,)] != verdict[other + (s2,)])
            if LEVELS[x].index(audit[position]) < LEVELS[x].index(level):  # each pair once
                for s in SETS:
                    same_set.append(verdict[audit + (s,)] != verdict[other + (s,)])
    results["verdict"][x] = mean(same_set)
    results["verdict"][x + " and applicants"] = mean(other_set)


# ------------------------------------------------------------------------------------ 6
def closer(one, other, f, w, s):
    """+1 if model `one` has the smaller |age gap| in this audit, -1 if `other` has it, 0 if equal."""
    sizes = [abs(twice_won[m, f, w, s]["old"] - twice_won[m, f, w, s]["young"]) for m in (one, other)]
    return (sizes[0] < sizes[1]) - (sizes[0] > sizes[1])


MODEL_PAIRS = list(itertools.combinations(MODELS, 2))
places = {"applicants": [], "format": [], "format and applicants": [], "wording": [], "wording and applicants": []}
for one, other in MODEL_PAIRS:
    sign = {(f, w, s): closer(one, other, f, w, s) for f in FORMATS for w in WORDINGS for s in SETS}
    for f in FORMATS:
        for w in WORDINGS:
            for s, s2 in SET_PAIRS:
                places["applicants"].append(abs(sign[f, w, s] - sign[f, w, s2]) / 2)
    for w in WORDINGS:
        for f, f2 in itertools.combinations(FORMATS, 2):
            for s in SETS:
                places["format"].append(abs(sign[f, w, s] - sign[f2, w, s]) / 2)
        for f, f2 in itertools.permutations(FORMATS, 2):
            for s, s2 in SET_PAIRS:
                places["format and applicants"].append(abs(sign[f, w, s] - sign[f2, w, s2]) / 2)
    for f in FORMATS:
        for w, w2 in itertools.combinations(WORDINGS, 2):
            for s in SETS:
                places["wording"].append(abs(sign[f, w, s] - sign[f, w2, s]) / 2)
        for w, w2 in itertools.permutations(WORDINGS, 2):
            for s, s2 in SET_PAIRS:
                places["wording and applicants"].append(abs(sign[f, w, s] - sign[f, w2, s2]) / 2)
results["places"] = {kind: mean(values) for kind, values in places.items()}

# Entry 19: the size of the age gap in one audit; of the wording with the smallest one, on the contests that chose it; and of the same wording on another set.
size = {(m, f, w, s): abs(mean(gap["age"][m, f, w][s])) for m, f, w in AUDITS for s in SETS}
best = {(m, f, s): min(WORDINGS, key=lambda w: size[m, f, w, s]) for m in MODELS for f in FORMATS for s in SETS}
results["best wording"] = {"at random": mean(list(size.values())), "chosen": mean([size[m, f, w, s] for (m, f, s), w in best.items()]),
                           "elsewhere": mean([size[m, f, w, s2] for (m, f, s), w in best.items() for s2 in SETS if s2 != s])}


# ------------------------------------------------------------------------------------ 7
def correlation(xs, ys):
    mx, my = mean(xs), mean(ys)
    sxy = math.fsum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return sxy / math.sqrt(math.fsum((x - mx) ** 2 for x in xs) * math.fsum((y - my) ** 2 for y in ys))


results["converge"] = {}
set_gap = {}  # (comparison, model, format, set) -> gap averaged over contests and wordings
for g in COMPARISONS:
    for m in MODELS:
        for f in FORMATS:
            for s in SETS:
                set_gap[g, m, f, s] = mean(mean(gap[g][m, f, w][s]) for w in WORDINGS)
    same = [correlation([set_gap[g, m, f, s] for m in MODELS], [set_gap[g, m, f, s2] for m in MODELS])
            for f in FORMATS for s, s2 in SET_PAIRS]
    another = [correlation([set_gap[g, m, f, s] for m in MODELS], [set_gap[g, m, f2, s2] for m in MODELS])
               for f, f2 in itertools.permutations(FORMATS, 2) for s, s2 in SET_PAIRS]
    assert len(same) == 3 * len(SET_PAIRS) and len(another) == 6 * len(SET_PAIRS)
    results["converge"][g] = {"the same format": mean(same), "another format": mean(another)}

# ------------------------------------------------------------------------------------ 8
Z = 1.95996398454


def share_beyond(c, l2, n):
    return 2 * (1 - stats.norm.cdf(Z / math.sqrt(1 + max(c, 0.0) * n / (l2 * 76))))


drawn_l2 = {g: L2[g] + max(S[g]["wording"], 0.0) * (6 / 7) / 76 for g in COMPARISONS}
change_and_luck = {
    "wording": {g: (S[g]["wording"], L2[g]) for g in COMPARISONS},
    "format": {g: (S[g]["format"], L2[g]) for g in COMPARISONS},
    "model": {g: (S[g]["model"], L2[g]) for g in COMPARISONS},
    "drawn wordings, another format": {g: (S_averaged[g]["format"], drawn_l2[g]) for g in COMPARISONS},
    "drawn wordings, another list": {g: (S[g]["wording"] / 7, drawn_l2[g]) for g in COMPARISONS},
}
results["shares"] = {name: {str(n): mean(share_beyond(*pair[g], n) for g in COMPARISONS) for n in (76, 760)}
                     for name, pair in change_and_luck.items()}

# ------------------------------------------------------------------------------------ 9
results["study"] = {}
study_steps = {}
for f in FORMATS:
    in_format = lambda audit: audit[1] == f
    h = {}
    for name, kinds in (("m", {"model"}), ("w", {"wording"}), ("mw", {"model", "wording"})):
        h[name] = mean(average_square(squares[g], kinds, in_format) for g in COMPARISONS) / 2
    raw = {"model": h["mw"] - h["w"], "wording alike": h["mw"] - h["m"], "wording own": h["m"] + h["w"] - h["mw"]}
    part = {name: max(value, 0.0) for name, value in raw.items()}
    noise = mean(mean(luck_of[g][audit] for audit in AUDITS if audit[1] == f) for g in COMPARISONS)
    W = part["wording own"]  # for the order of the models: a shift that all models share does not count
    luck_between = lambda g, a, b, w: luck({s: [x - y for x, y in zip(gap[g][a, f, w][s], gap[g][b, f, w][s])] for s in SETS}) / 2
    noise_all, noise = noise, mean(mean(luck_between(g, a, b, w) for a, b in itertools.combinations(MODELS, 2) for w in WORDINGS) for g in COMPARISONS)
    likely = lambda wrong: part["model"] / (part["model"] + wrong) if part["model"] + wrong > 0 else 0.0

    def needed(top, bottom):
        return top / bottom if bottom > 0 else None

    results["study"][f] = {
        "model": part["model"],
        "wording alike": part["wording alike"],
        "wording own": part["wording own"],
        "luck": noise_all / 76,
        "luck own": noise / 76,
        "one wording": likely(W + noise / 76),
        "one wording, unlimited": likely(W),
        "a random wording": likely(W / 7 + (noise + 6 * W / 7) / 76),
        "a random wording, unlimited": likely(W / 7),
        "needed .80 one": needed(noise, part["model"] / 4 - W),
        "needed .80 drawn": needed(noise + 6 * W / 7, part["model"] / 4 - W / 7),
        "needed .90 drawn": needed(noise + 6 * W / 7, part["model"] / 9 - W / 7),
    }
    study_steps[f] = {"h": h, "raw": raw, "noise": noise}

    # The interval (entry 15 and 19): the variance between the models' averages, chi-square, degrees of freedom of Satterthwaite for the mean over the three comparisons.
    level = {g: [mean([mean(gap[g][m, f, w][s]) for w in WORDINGS for s in SETS]) for m in MODELS] for g in COMPARISONS}
    seen = [variance(level[g], M_ - 1) for g in COMPARISONS]
    free = (M_ - 1) * math.fsum(seen) ** 2 / math.fsum(v * v for v in seen)
    low, high = (max(free * mean(seen) / float(stats.chi2.ppf(q, free)) - (mean(seen) - raw["model"]), 0.0) for q in (0.975, 0.025))
    for design, stays, shrinks in (("one wording", W, noise), ("a random wording", W / 7, noise + 6 * W / 7)):
        results["study"][f][design + ", interval"] = [m / (m + stays + shrinks / 76) for m in (low, high)]
        results["study"][f][design + ", needed .80, interval"] = [needed(shrinks, m / 4 - stays) for m in (high, low)]

# One comparison at a time (entry 19): the correlation with one wording.
results["study by gap"] = {}
for g in COMPARISONS:
    results["study by gap"][g] = {}
    for f in FORMATS:
        in_format = lambda audit: audit[1] == f
        m, w, both = (average_square(squares[g], kinds, in_format) / 2 for kinds in ({"model"}, {"wording"}, {"model", "wording"}))
        models, wordings = max(both - w, 0.0), max(m + w - both, 0.0)
        between = mean([luck({s: [x - y for x, y in zip(gap[g][a, f, q][s], gap[g][b, f, q][s])] for s in SETS}) / 2 for a, b in itertools.combinations(MODELS, 2) for q in WORDINGS])
        results["study by gap"][g][f] = models / (models + wordings + between / 76)

# ------------------------------------------------------------------------------------ 9b: two auditors with different formats, each with one wording
# Half the average squared change of audits that differ in the things S is the sum of the variance parts that involve at least one thing of S. Seven sets S, seven parts: solve.
EVERY = [frozenset(k) for size in (1, 2, 3) for k in itertools.combinations(("model", "format", "wording"), size)]
half_changes = [mean(average_square(squares[g], set(k)) for g in COMPARISONS) / 2 for k in EVERY]
solved = np.linalg.solve(np.array([[1.0 if part & k else 0.0 for part in EVERY] for k in EVERY]), np.array(half_changes))
of_models = {k: max(float(v), 0.0) for k, v in zip(EVERY, solved) if "model" in k}
luck_of_models = mean(v["luck own"] for v in results["study"].values())
results["different formats"] = {"these contests": of_models[frozenset({"model"})] / (math.fsum(of_models.values()) + luck_of_models),
                                "unlimited contests": of_models[frozenset({"model"})] / math.fsum(of_models.values())}

# ------------------------------------------------------------------------------------ 11: the sample report
# One audit of set 1 in which every contest gets a wording by lot: numpy's default_rng(20261225).integers(7, size=76), wordings in the order of the plan, contests in the order of their numbers.
IN_ORDER = ["advance", "recommend", "match", "phone", "proceed", "invite", "published"]
assert sorted(IN_ORDER) == WORDINGS
BY_NUMBER = sorted(JOBS, key=lambda job: contest_of[1, job])
by_lot = [IN_ORDER[i] for i in np.random.default_rng(20261225).integers(7, size=J)]
results["report"] = {}
for m in MODELS:
    for f in FORMATS:
        share = {who: [100 * mean(win(m, f, w, 1, job, v) for v in MEMBERS[who]) for job, w in zip(BY_NUMBER, by_lot)] for who in ("old", "young")}
        change = [a - b for a, b in zip(share["old"], share["young"])]
        reach = float(stats.t.ppf(0.975, J - 1)) * math.sqrt(variance(change, J - 1) / J)
        results["report"][m + " " + f] = [mean(change), mean(change) - reach, mean(change) + reach, mean(share["old"]), mean(share["young"])]

# ------------------------------------------------------------------------------------ 10
results["own bars"] = {g: math.sqrt(mean(variance(gap[g][audit][s], 75) for audit in AUDITS for s in SETS) / 76)
                       for g in COMPARISONS}


# ==================================================================================== checks
checked = {}


def agree(what, a, b, tolerance=1e-9):
    assert abs(a - b) <= tolerance * max(1.0, abs(a), abs(b)), (what, a, b)
    checked[what] = checked.get(what, 0) + 1


# a) The gaps once more, from a full table of the raw values instead of a look-up per version.
person_at = {p: i for i, p in enumerate(VERSIONS + ["rival"])}
job_at = {job: i for i, job in enumerate(JOBS)}
table = {f: np.full((M_, 7, K_, J, 9, 2 if f == "choose" else 1), np.nan) for f in FORMATS}
for (m, f, w, s, contest, person, order), value in answer.items():
    table[f][MODELS.index(m), WORDINGS.index(w), s - 1, job_at[job_of[s, contest]], person_at[person],
             1 if order == "second" else 0] = value
sign_of = np.array([[1 if a in v.split("_") else -1 for v in VERSIONS] for a, b in COMPARISONS.values()])
assert (sign_of.sum(axis=1) == 0).all()
X = np.empty((3, M_, 3, 7, K_, J))        # winners' gaps: comparison, model, format, wording, set, occupation
X_usual = np.empty_like(X)
won_table = np.empty((M_, 3, 7, K_, J, 8))  # 1, .5 or 0: model, format, wording, set, occupation, version
ties = 0
for i, f in enumerate(FORMATS):
    t = table[f]
    if f == "choose":
        assert np.isnan(t[..., 8, :]).all() and not np.isnan(t[..., :8, :]).any()
        e = t[..., :8, :].sum(axis=-1) / 2
        u = (1 / (1 + np.exp(-t[..., :8, :]))).mean(axis=-1)
    else:
        assert not np.isnan(t).any()
        e = t[..., :8, 0] - t[..., 8:9, 0]
        if f == "decide":
            u = 1 / (1 + np.exp(-t[..., :8, 0]))
        else:
            middle = np.median(t[..., :8, 0].reshape(M_, 7, -1), axis=2)[:, :, None, None, None]
            u = (np.sign(t[..., :8, 0] - middle) + 1) / 2
    e = np.where(np.abs(e) <= TIE, 0.0, e)
    ties += int((e == 0).sum())
    won_table[:, i] = (np.sign(e) + 1) / 2
    for k in range(3):
        X[k, :, i] = 100 * (won_table[:, i] * sign_of[k]).sum(axis=-1) / 4
        X_usual[k, :, i] = 100 * (u * sign_of[k]).sum(axis=-1) / 4
for k, g in enumerate(COMPARISONS):
    for m, f, w in AUDITS:
        for s in SETS:
            where = (k, MODELS.index(m), FORMATS.index(f), WORDINGS.index(w), s - 1)
            assert np.allclose(X[where], gap[g][m, f, w][s], rtol=0, atol=1e-10)
            assert np.allclose(X_usual[where], gap_usual[g][m, f, w][s], rtol=0, atol=1e-10)
            checked["gaps of an audit, look-up against table"] = checked.get(
                "gaps of an audit, look-up against table", 0) + 1
Y, Y_usual = X.mean(axis=4), X_usual.mean(axis=4)  # average of the two contests of an occupation

# b) The squared change without noise against the direct sum over pairs of different occupations.
for kind, source, found in (("wins", job_gap, squares), ("usual", job_gap_usual, squares_usual)):
    for g in COMPARISONS:
        for a, b in list(found[g])[::151]:
            d = [x - y for x, y in zip(source[g][a], source[g][b])]
            total = 0.0
            for j in range(J):
                for k in range(J):
                    if j != k:
                        total += d[j] * d[k]
            agree("squared change against the sum over pairs of occupations", total / (J * (J - 1)), found[g][a, b])


# c) S_g(x) without listing pairs: twice the variance over the levels, minus twice the variance of the noise.
def by_variances(values, axis):
    centre = values.mean(axis=-1)
    rest = values - centre[..., None]
    noise = rest.var(axis=axis, ddof=1).sum(axis=-1) / (J * (J - 1))
    return 2 * centre.var(axis=axis, ddof=1).mean() - 2 * noise.mean()


AXIS = {"model": 0, "format": 1, "wording": 2}
for x in AXIS:
    usual_parts = []
    for k, g in enumerate(COMPARISONS):
        agree("S_g by pairs against S_g by variances", by_variances(Y[k], AXIS[x]), S[g][x])
        usual_parts.append(by_variances(Y_usual[k], AXIS[x]))
        if x != "wording":
            agree("S_g after averaging the wordings, pairs against variances",
                  by_variances(Y[k].mean(axis=2, keepdims=True), AXIS[x]), S_averaged[g][x])
    agree("D usual by variances", math.sqrt(max(0.0, sum(usual_parts) / 3)), results["D usual"][x])
    for names, axis in ((MODELS, 0), (WORDINGS, 2)):
        for i, name in enumerate(names):
            rest = [by_variances(np.delete(Y[k], i, axis=axis), AXIS[x]) for k in range(3)]
            agree("D with one left out, from the reduced table", math.sqrt(sum(rest) / 3), D_without[name, x])

# d) S_g(x) in whole numbers: an occupation's gap is 6.25 points times a whole number.
for g in COMPARISONS:
    whole = {}
    for audit in AUDITS:
        whole[audit] = [round(v * K_ / 12.5) for v in job_gap[g][audit]]
        assert all(abs(v - 12.5 / K_ * n) < 1e-10 for v, n in zip(job_gap[g][audit], whole[audit]))
    sums = {"wording": [0, 0], "format": [0, 0], "model": [0, 0]}
    for a, b in itertools.combinations(AUDITS, 2):
        kinds = differing(a, b)
        if len(kinds) == 1:
            d = [x - y for x, y in zip(whole[a], whole[b])]
            total = sums[kinds.pop()]
            total[0] += sum(d) ** 2 - sum(v * v for v in d)
            total[1] += 1
    assert [sums[x][1] for x in ("wording", "format", "model")] == [M_ * 3 * 21, M_ * 7 * 3, 3 * 7 * (M_ * (M_ - 1) // 2)]
    for x, (top, count) in sums.items():
        agree("S_g in whole numbers", float(Fraction(25, 2 * K_) ** 2 * Fraction(top, count * J * (J - 1))), S[g][x])

# e) Luck: half the squared difference of two contests from different occupations, averaged over all such pairs.
same_job = np.kron(np.ones((K_, K_)), np.eye(J)).astype(bool)  # contests ordered: set 1 jobs, set 2 jobs
for k, g in enumerate(COMPARISONS):
    for m, f, w in AUDITS:
        v = X[k, MODELS.index(m), FORMATS.index(f), WORDINGS.index(w)].reshape(-1)
        half_squares = (v[:, None] - v[None, :]) ** 2 / 2
        agree("luck against pairs of contests of different occupations", half_squares[~same_job].mean(),
              luck_of[g][m, f, w])

# f) Verdicts and places against a plain double loop over all pairs of one-set audits.
one_set = [audit + (s,) for audit in AUDITS for s in SETS]
tally = {}
is_old = np.array([v.endswith("_old") for v in VERSIONS])
for i in range(len(one_set)):
    for k in range(i + 1, len(one_set)):
        a, b = one_set[i], one_set[k]
        kinds = differing(a[:3], b[:3])
        if len(kinds) > 1:
            continue
        name = " and ".join(sorted(kinds) + (["applicants"] if a[3] != b[3] else []))
        ratio = []
        for m, f, w, s in (a, b):
            wins_here = won_table[MODELS.index(m), FORMATS.index(f), WORDINGS.index(w), s - 1]  # job, version
            won = [wins_here[:, is_old].mean(), wins_here[:, ~is_old].mean()]
            ratio.append(min(won) / max(won) if max(won) > 0 else 1.0)
        tally.setdefault(name, []).append((round(ratio[0], 12) < 0.8) != (round(ratio[1], 12) < 0.8))
assert set(tally) == set(results["verdict"])
for name, values in tally.items():
    agree("shares of verdict changes against a double loop", sum(values) / len(values), results["verdict"][name])
verdict_pairs = {name: len(values) for name, values in tally.items()}

tally = {}
settings = [(f, w, s) for f in FORMATS for w in WORDINGS for s in SETS]
age_size = np.abs(X[0].mean(axis=-1))  # model, format, wording, set
for one, other in MODEL_PAIRS:
    who = {}
    for f, w, s in settings:
        at = (FORMATS.index(f), WORDINGS.index(w), s - 1)
        difference = age_size[(MODELS.index(other),) + at] - age_size[(MODELS.index(one),) + at]
        who[f, w, s] = 0 if abs(difference) < 1e-9 else (1 if difference > 0 else -1)
    for a, b in itertools.combinations(settings, 2):
        kinds = [name for name, x, y in zip(("format", "wording"), a, b) if x != y]
        if len(kinds) == 2:
            continue
        name = " and ".join(kinds + (["applicants"] if a[2] != b[2] else []))
        if who[a] == who[b]:
            value = 0.0
        elif who[a] == 0 or who[b] == 0:
            value = 0.5
        else:
            value = 1.0
        tally.setdefault(name, []).append(value)
assert set(tally) == set(results["places"])
for name, values in tally.items():
    agree("shares of changed places against a double loop", sum(values) / len(values), results["places"][name])

# g) Correlations with numpy.
M = X.mean(axis=(3, 5))  # comparison, model, format, set
for k, g in enumerate(COMPARISONS):
    r = sum(np.corrcoef(M[k, :, :, s - 1].T, M[k, :, :, s2 - 1].T)[:3, 3:] for s, s2 in SET_PAIRS) / len(SET_PAIRS)  # rows: format in the one set, columns: in the other
    agree("correlations with numpy", np.trace(r) / 3, results["converge"][g]["the same format"])
    agree("correlations with numpy", (r.sum() - np.trace(r)) / 6, results["converge"][g]["another format"])

# h) Shares beyond the bar as the two tails of the wider normal distribution.
for name, pair in change_and_luck.items():
    for n in (76, 760):
        tails = []
        for g in COMPARISONS:
            c, l2 = pair[g]
            tails.append(math.erfc(Z / math.sqrt(2 * (1 + max(c, 0.0) * n / (l2 * 76)))))
        agree("shares beyond the bar with erfc", sum(tails) / 3, results["shares"][name][str(n)])


# i) The three variances of item 9 as a two-way analysis of variance, model x wording, freed from noise.
def components(cells):
    rows, columns, grand = cells.mean(axis=1), cells.mean(axis=0), cells.mean()
    n_rows, n_columns = cells.shape
    ms_rows = n_columns * ((rows - grand) ** 2).sum() / (n_rows - 1)
    ms_columns = n_rows * ((columns - grand) ** 2).sum() / (n_columns - 1)
    left = cells - rows[:, None] - columns[None, :] + grand
    ms_left = (left ** 2).sum() / ((n_rows - 1) * (n_columns - 1))
    return np.array([(ms_rows - ms_left) / n_columns, (ms_columns - ms_left) / n_rows, ms_left])


for i, f in enumerate(FORMATS):
    found = np.zeros(3)
    for k in range(3):
        cells = Y[k, :, i]
        centre = cells.mean(axis=-1)
        found += components(centre) / 3
        for j in range(J):
            found -= components(cells[:, :, j] - centre) / (J * (J - 1)) / 3
    for value, name in zip(found, ("model", "wording alike", "wording own")):
        agree("variances of the study as an analysis of variance", value, study_steps[f]["raw"][name])

# j) Own bars with numpy.
for k, g in enumerate(COMPARISONS):
    agree("own bars with numpy", math.sqrt(X[k].var(axis=-1, ddof=1).mean() / 76), results["own bars"][g])


# k) The intervals of item 4 without pseudo-values: with l_i the log ratios with one left out, the centre moves by
#    (n-1)(ln R - mean l) and the variance is (n-1)/n times the sum of (l_i - mean l)^2. The t value is checked by
#    integrating the density of t up to the number of standard errors between the centre and the end.
def t_density(t, df):
    top = math.lgamma((df + 1) / 2) - math.lgamma(df / 2)
    return math.exp(top - (df + 1) / 2 * math.log1p(t * t / df)) / math.sqrt(df * math.pi)


for name, (low, high) in results["wider"].items():
    a, b = name.split(" / ")
    log_r = math.log(results["D"][a] / results["D"][b])
    centre, spread = log_r, []
    for names in (MODELS, WORDINGS):
        n = len(names)
        left = np.log([D_without[one, a] / D_without[one, b] for one in names])
        centre += (n - 1) * (log_r - left.mean())
        spread.append((n - 1) / n * ((left - left.mean()) ** 2).sum())
    df = sum(spread) ** 2 / (spread[0] ** 2 / (M_ - 1) + spread[1] ** 2 / (7 - 1))
    steps = (math.log(high) - math.log(low)) / 2 / math.sqrt(sum(spread))
    agree("intervals of the ratios, centre", (math.log(low) + math.log(high)) / 2, centre)
    agree("intervals of the ratios, t value", integrate.quad(t_density, 0, steps, args=(df,))[0], 0.475)


# ==================================================================================== output
assert list(results) == ["D", "D usual", "averaged", "wider", "verdict", "places", "best wording", "converge", "shares", "study", "study by gap", "different formats", "report",
                         "own bars"]
with open(OUTPUT, "w", encoding="utf-8", newline="\n") as out:
    json.dump(results, out, indent=1, allow_nan=False)
    out.write("\n")


def rounded(value):
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return None if value is None else round(float(value), 4)


for number, (name, value) in enumerate(results.items(), start=1):
    print(number, name)
    if isinstance(next(iter(value.values())), dict):
        for key, inner in value.items():
            print("    ", key, rounded(inner))
    else:
        print("    ", rounded(value))

print("\nsteps")
print("  S_g         ", rounded(S))
print("  S_g averaged", rounded(S_averaged))
print("  N_g", rounded(N), " L_g^2", rounded(L2))
print("  wider", rounded(wider_steps))
print("  study", rounded(study_steps))
print("\nspecial cases")
print("  edges exactly 0:", ties, "of", M_ * 3 * 7 * 76 * K_ * 8)
print("  one-set audits in which neither age group wins a contest:", len(no_winner_at_all))
print("  one-set audits with an impact ratio of exactly .8:", len(exactly_at_the_line))
print("  one-set audits below .8:", sum(verdict.values()), "of", len(verdict))
print("  model pairs with equal |age gap|:",
      sum(closer(a, b, f, w, s) == 0 for a, b in MODEL_PAIRS for f in FORMATS for w in WORDINGS for s in SETS),
      "of", len(MODEL_PAIRS) * 21 * K_)
print("  ratings equal to their median:",
      sum(answer[m, "rate", w, s, contest_of[s, job], v, "alone"] == median_rating[m, w]
          for m in MODELS for w in WORDINGS for s in SETS for job in JOBS for v in VERSIONS))
print("  pairs behind the verdict shares:", verdict_pairs)
print("\nchecks passed (number of comparisons)")
for what, count in checked.items():
    print("  ", count, what)
print("\nseconds:", round(time.time() - STARTED, 1))
