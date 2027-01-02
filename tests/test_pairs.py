"""pairs.py: the correlations between two fixed answer formats, against cases with a known answer."""
import json
import pathlib
import sys

import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
import contests as t  # noqa: E402
import pairs as p  # noqa: E402

sys.path.insert(0, str(HERE / "tests"))
from test_contests import COLUMNS, TWO, made_up  # noqa: E402

JOBS = np.tile(np.arange(76), 3)


def made(shared, models=10, wordings=7, luck=0., word=0., seed=0, gaps=("older/younger", "Black/White", "women/men"), jobs=JOBS):
    """Gaps of made-up models: the same for every contest but for luck. shared: [model, format] per gap, added for every wording."""
    rng = np.random.default_rng(seed)
    return {g: (shared[i][:, :, None] + word * rng.standard_normal((models, shared[i].shape[1], wordings)))[..., None] + luck * rng.standard_normal((models, shared[i].shape[1], wordings, len(jobs))) for i, g in enumerate(gaps)}


def test_without_luck_it_is_the_ordinary_correlation():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((10, 3))
    y = made([x], gaps=("older/younger",))
    assert np.allclose(p.between(y, JOBS), np.corrcoef(x.T)) and np.allclose(p.same_gap(y, JOBS), np.corrcoef(x.T))


def test_a_turned_order_gives_minus_one():
    x = np.random.default_rng(1).standard_normal((8, 1))
    r = p.between(made([np.hstack([x, -2 * x, x])], models=8, gaps=("women/men",)), JOBS)
    assert np.allclose(r, [[1, -1, 1], [-1, 1, -1], [1, -1, 1]])


def test_gaps_are_pooled_by_their_covariance():
    """A gap in which the models differ three times as much counts nine times as much."""
    rng = np.random.default_rng(5)
    x = [rng.standard_normal((10, 2)), 3 * rng.standard_normal((10, 2))]
    c = [np.cov(v.T) for v in x]
    both = c[0] + c[1]
    assert np.isclose(p.between(made(x, gaps=("a", "b")), JOBS)[0, 1], both[0, 1] / np.sqrt(both[0, 0] * both[1, 1]))


def test_luck_and_wording_lower_it_by_the_known_factor():
    """Two formats that share everything, luck 20 points a contest, wording 1 point, models 4 points: averaged over many made-up studies the variances are known."""
    shared, single, luck = (np.zeros(0),) * 3
    found = []
    for s in range(30):
        x = 4 * np.random.default_rng([7, s]).standard_normal((40, 1))
        y = made([np.hstack([x, x])], models=40, luck=20., word=1., seed=s, gaps=("older/younger",))
        cells = p.cells(y, JOBS)
        found.append([*(v.mean() for v in p.common(*cells[:3])), cells[3].mean()])
    shared, single, luck = np.mean(found, 0)
    assert abs(shared - 16) < 2 and abs(single - 17) < 2 and abs(luck - 400) < 12


def test_an_occupation_drawn_twice_is_one_that_stands_twice():
    """Against an explicit sum over all pairs of draws that come from different occupations."""
    rng = np.random.default_rng(2)
    x = rng.standard_normal((4, 5, 9))  # two cells with two wordings, five models, nine occupations
    x -= x.mean(1, keepdims=True)
    drawn = rng.integers(0, 9, 9)
    shared, single = p.common(x, 2, 2, np.bincount(drawn, minlength=9))
    at = [(i, j) for a, i in enumerate(drawn) for b, j in enumerate(drawn) if a != b and i != j]
    covariance = lambda a, b: sum((x[a, :, i] * x[b, :, j]).sum() for i, j in at) / len(at) / 4
    assert np.isclose(shared[0, 1], np.mean([covariance(a, b) for a, b in ((0, 3), (1, 2))])) and np.isclose(single[0], np.mean([covariance(a, a) for a in (0, 1)]))
    assert np.isclose(shared[0, 0], np.mean([covariance(0, 1), covariance(1, 0)]))


def test_the_intervals_hold_the_value_and_grow_with_luck():
    x = [np.random.default_rng(9 + i).standard_normal((10, 3)) * 4 for i in range(3)]
    quiet, loud = (made(x, luck=v, word=.5, seed=4) for v in (2., 25.))
    for y in (quiet, loud):
        low, high = p.interval(y, JOBS)
        assert (low - 1e-9 <= p.between(y, JOBS)).all() and (p.between(y, JOBS) <= high + 1e-9).all()
    wide = lambda y: np.subtract(*p.fixed(y, JOBS, (76,), 200)[76][::-1])
    assert (wide(loud) > wide(quiet)).all() and (wide(quiet) >= 0).all()


def test_the_diagonal_is_the_generalizability_coefficient():
    rng = np.random.default_rng(12)
    y = made([rng.standard_normal((10, 3)) * 4 for _ in range(3)], luck=15., word=1., seed=8)
    studies = t.studies(y, JOBS)
    for n, name in ((76, "these contests"), (np.inf, "unlimited contests")):
        assert np.allclose(np.diag(p.between(y, JOBS, n)), [v["one wording"][name]["correlation"] for v in studies.values()])


def test_how_far_each_change_of_format_moves_a_gap():
    """Rating lies 3 points above picking in every audit, deciding 4 points below rating."""
    x = np.random.default_rng(6).standard_normal((5, 1))
    r = p.moved(made([x + np.array([[0, 3, -1]])] * 2, models=5, gaps=("a", "b")), JOBS, 50)
    assert {k: round(v["value"], 6) for k, v in r.items()} == {"pick, rate": 3, "pick, decide": 1, "rate, decide": 4} and np.allclose(r["pick, rate"]["interval"], 3)
    assert set(r["pick, rate"]["each"]) == {"a", "b"}


def test_one_model_that_decides_the_order():
    """Nine models agree under two formats, the tenth is an outlier in the opposite direction: without it the correlation is 1."""
    x = np.random.default_rng(2).standard_normal((10, 1))
    x = np.hstack([x, x, x]); x[0] = [20, -20, 20]
    r = p.without_each(made([x], gaps=("older/younger",)), JOBS)
    assert list(r) == ["together", "older/younger"] and r["together"] == r["older/younger"] and len(r["together"]["without each"]) == 10
    assert r["together"]["all models"][0][1] < -.8 and np.isclose(r["together"]["without each"][0][0][1], 1) and r["together"]["without each"][3][0][1] < -.8


def test_the_whole_prompt_of_another_auditor():
    """Their picks order the models as ours do, their ratings the other way round; then a format in which all models are alike, where nothing can be told."""
    jobs, (a, b) = np.arange(76), np.random.default_rng(4).standard_normal((2, 10, 1))
    ours = made([np.hstack([a, b])] * 2, gaps=("g", "h"), jobs=jobs)
    theirs = lambda rate, luck=0.: made([np.hstack([2 * a, rate])] * 2, wordings=1, gaps=("g", "h"), jobs=jobs, luck=luck, seed=1)
    r = p.prompts(ours, theirs(-b), jobs, 50)
    between = np.corrcoef(a[:, 0], b[:, 0])[0, 1]
    want = {"our pick, their pick": 1, "our rate, their rate": -1, "our pick, our rate": between, "their pick, their rate": -between, "our pick, their rate": -between, "our rate, their pick": between}
    for z in r.values():
        assert {k: v["value"] for k, v in z.items()} == pytest.approx(want) and np.allclose(z["our pick, our rate"]["interval"], between) and len(z["our pick, our rate"]["without each"]) == 10
    assert list(r) == ["together", "g", "h"]
    flat = p.prompts(ours, theirs(0 * b), jobs, 50)["together"]
    assert flat["our rate, their rate"] == {"value": None, "interval": None, "wider": None, "without each": [None] * 10} and np.isclose(flat["our pick, their pick"]["value"], 1)
    noisy = p.prompts(ours, theirs(-b, luck=4.), jobs, 100)["together"]["our pick, their pick"]
    assert noisy["interval"][0] < noisy["value"] < noisy["interval"][1] and .8 < noisy["value"] < 1.2


def test_two_auditors_on_opposite_sides_of_the_line():
    """Older versions win half as often when the first model picks, never less often when it rates, and half as often in the first of three sets only when it decides."""
    jobs, sets, older = np.tile(np.arange(76), 3), np.repeat([1, 2, 3], 76), p.bone.member(p.bone.CONTRASTS[t.AGE][0])
    x = np.ones((2, 3, 7, 228, 8))
    x[0, 0][..., older] = .5
    x[0, 2][:, :76][..., older] = .5
    found = p.opposite(x, jobs, sets, [sets])
    assert {k: [round(z, 9) for z in v] for k, v in found[t.AGE].items()} == {"pick, pick": [0, 0], "rate, rate": [0, 0], "decide, decide": [round(2 / 3, 9), 0], "pick, rate": [1, 0], "pick, decide": [round(2 / 3, 9), 0], "rate, decide": [round(1 / 3, 9), 0]}
    assert all(v == [0, 0] for g in found if g != t.AGE for v in found[g].values())
    rng = np.random.default_rng(32)
    x = (rng.random((3, 3, 7, 228, 8)) < .5 + .08 * rng.standard_normal((3, 3, 7, 1, 8))).astype(float)
    again, both = list(t.redrawn(jobs, sets, rng, 4)), lambda names, v: np.mean([v[k] for k in names])
    for g, v in p.opposite(x, jobs, sets, again).items():  # the analysis averages the same counts over the formats
        there = t.verdicts(x, again)[g]["disagree"]
        assert both(p.SAME, v) == pytest.approx(there["applicants"]) and both(p.PAIRS, v) == pytest.approx(there["format and applicants"]) and there["applicants"] > .01


def test_a_gap_that_agrees_with_itself_more_than_with_others():
    """The first gap is a trait of its own, the other two are one trait with opposite signs: only the first agrees with itself more than with another gap, and the sign does not matter."""
    rng = np.random.default_rng(5)
    own, both = (v - v.mean() for v in rng.standard_normal((2, 10, 1)))
    both = both - own * (own * both).sum() / (own * own).sum()
    flat = np.ones((1, 3))
    y = made([own * flat, both * flat, -both * flat])
    found = p.distinct(p.same_gap(y, JOBS), list(y))
    assert np.allclose([found[g] for g in y], [(1, 0), (1, 1), (1, 1)], atol=1e-6)
    y = made([np.hstack([own, own, both]), both * flat, rng.standard_normal((10, 3))])  # under the last format the first gap measures what the second does
    itself, other = p.distinct(p.same_gap(y, JOBS), list(y))["older/younger"]
    assert abs(itself) < 1e-6 and other == pytest.approx(1)


def test_the_sizes_without_the_model_that_decides_most():
    """For all models the same numbers as the analysis gives; without one model, those of the analysis without it. The fifth of six models rates older applicants far better than it picks them."""
    value, _ = made_up(.3, wording=.1, noise=.6, models=6)
    value[4, [i for i, k in enumerate(COLUMNS) if k[2] == "rate" and k[0].endswith("old")]] += 1.5
    labels, (jobs, sets) = list("abcdef"), (np.array([q[k] for q in TWO]) for k in ("job", "set"))
    first, y = sets == 1, t.gaps(t.won(t.edges(value, COLUMNS)[0]))
    ours = {g: z[:, :2][..., first] for g, z in y.items()}
    theirs = {g: z[:, :, 0] + 3. for g, z in ours.items()}
    r = t.results(value, np.ones_like(value), COLUMNS, TWO, labels, draws=20, divisions=2)
    sizes, near = p.ruler(value, COLUMNS, jobs, sets, {g: z[:, :, :1] for g, z in ours.items()}, {g: z[:, :, None] for g, z in theirs.items()}, jobs[first]), r["nearby"]
    assert sizes["whole prompt"] == pytest.approx(3) and sizes["other applicants"] == pytest.approx(near["other applicants"]) and all(sizes[k] == pytest.approx(near[k]["value"]) for k in ("the gap itself", "scoring rule"))
    assert all(sizes[k] == pytest.approx(r["main"]["change"][k]["value"]) for k in t.KINDS)
    assert all(sizes[k] == pytest.approx(r["rules"][rule]["change"]["format"]["value"]) for k, rule in (("pick, rate", "choose and rate only"), ("pick, decide", "choose and decide only"), ("rate, decide", "rate and decide only")))
    one = p.without_one(labels, value, COLUMNS, jobs, sets, ours, {g: z[:, :, None] for g, z in theirs.items()}, jobs[first])
    assert one["model"] == "e" and all(one["typical changes"][k] == pytest.approx(r["rules"]["without e"]["change"][k]["value"]) for k in t.KINDS) and one["typical changes"]["format"] < sizes["format"]
    for n, name in ((76, "these contests"), (np.inf, "unlimited contests")):
        for found, some in ((p.within(y, jobs), y), (one["one format"], {g: np.delete(z, 4, 0) for g, z in y.items()})):
            assert np.allclose([found["together"][f][name] for f in p.c.FORMATS], np.diag(p.between(some, jobs, n)).clip(0, 1))  # a negative part of the variance counts as zero
        assert all(p.within(y, jobs)[g][f][name] == pytest.approx(r["studies by gap"][g][f]["one wording"][name]["correlation"]) for g in y for f in p.c.FORMATS)


def test_the_average_gap_of_every_format():
    y = made([np.array([[-9., -3., -2.]] * 4)], models=4, gaps=("g",))
    r = p.levels(y, JOBS, 200)["g"]
    assert {k: round(v[0], 6) for k, v in r["by format"].items()} == {"choose": -9, "rate": -3, "decide": -2} and np.allclose([r["pick minus rate"][0], *r["pick minus rate"][1]], -6)
    assert np.allclose(r["pick minus rate, by model"], -6)
    r = p.levels(made([np.array([[-9., -3., -2.]] * 4)], models=4, gaps=("g",), luck=20.), JOBS, 2000)["g"]
    low, high = r["pick minus rate"][1]  # 4 models, 7 wordings and 228 contests, luck of 20 points each, in two formats
    assert low < -6 < high and high - low == pytest.approx(2 * 1.96 * 20 * (2 / 4 / 7 / 228) ** .5, rel=.25)


def test_the_stored_results():
    path = HERE / "results" / "pairs.json"
    if not path.exists() or "correlation" not in json.loads(path.read_text(encoding="utf-8")):
        pytest.skip("no stored results")
    r = json.loads(path.read_text(encoding="utf-8"))
    for v in r["correlation"].values():
        value, low, high, (least, most) = (np.array(v[k]) for k in ("value", "low", "high", "models fixed"))
        assert np.allclose(value, value.T) and (low <= value).all() and (value <= high).all() and (least <= value).all() and (value <= most).all()
    m = np.array(r["same gap"])
    assert m.shape == (9, 9) and np.allclose(m, m.T) and r["formats"] == ["choose", "rate", "decide"] and len(r["gaps"]) == 3
    if "left out" in r:
        whole = np.array(r["correlation"]["unlimited contests"]["value"])
        assert np.allclose(r["left out"]["together"]["all models"], whole) and all(len(v["without each"]) == len(r["models"]) for v in r["left out"].values())
        assert [v["value"] for v in r["moved"].values()] == pytest.approx([json.loads((HERE / "results" / "contests.json").read_text(encoding="utf-8"))["rules"][f"{a} and {b} only"]["change"]["format"]["value"]
                                                                          for a, b in (("choose", "rate"), ("choose", "decide"), ("rate", "decide"))])
