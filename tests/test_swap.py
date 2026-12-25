"""The estimates against data whose answers are known."""
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import swap as w  # noqa: E402

TRUE = {"m": 3., "f": 1.5, "w": 1., "mf": 2.5, "mw": 1.2, "fw": .8, "mfw": 1.}


def world(rng, m=7, f=3, k=7, jobs=76, size=2, job=8., case=12., mix=6., own=0.):
    """Gaps in points with known components. The noise of a case is shared by all cells, and every cell adds its own; own: effects that belong to one occupation."""
    n = lambda *shape: rng.standard_normal(shape)
    y = 5 + TRUE["m"] * n(m, 1, 1, 1) + TRUE["f"] * n(1, f, 1, 1) + TRUE["w"] * n(1, 1, k, 1) + TRUE["mf"] * n(m, f, 1, 1)
    y = y + TRUE["mw"] * n(m, 1, k, 1) + TRUE["fw"] * n(1, f, k, 1) + TRUE["mfw"] * n(m, f, k, 1)
    index = np.repeat(np.arange(jobs), size)
    return y + job * n(1, 1, 1, jobs)[..., index] + own * n(1, 1, k, jobs)[..., index] + case * n(1, 1, 1, jobs * size) + mix * n(m, f, k, jobs * size), index


def test_pairs_differ_in_one_thing():
    shape = (4, 3, 5)
    place = np.array(list(np.ndindex(shape)))
    p = w.pairs(shape)
    assert {k: len(v) for k, v in p.items()} == {"wording": 4 * 3 * 10, "format": 4 * 5 * 3, "model": 3 * 5 * 6}
    for name, axis in w.AXES.items():
        differ = place[p[name][:, 0]] != place[p[name][:, 1]]
        assert (differ == [i == axis for i in range(3)]).all() and (p[name][:, 2] == place[p[name][:, 0]][:, 0]).all() and (p[name][:, 3] == place[p[name][:, 1]][:, 0]).all()


def test_components_and_floors_are_unbiased():
    rng = np.random.default_rng(1)
    found, floors, spreads = [], [], []
    for _ in range(300):
        y, index = world(rng)
        c = w.components({"a": y}, index)
        found.append([c[k] for k in w.PARTS])
        m = w.moves({"a": y}, index, draws=2)
        floors.append([m[k]["square"] for k in w.AXES])
        spreads.append(m["wording"]["spread"])
    found, floors = np.array(found), np.array(floors)
    truth = np.array([TRUE[k] ** 2 for k in w.PARTS])
    assert (np.abs(found.mean(0) - truth) < 4 * found.std(0) / 300 ** .5).all(), (found.mean(0), truth)
    v = {k: x ** 2 for k, x in TRUE.items()}
    expected = 2 * np.array([v["w"] + v["mw"] + v["fw"] + v["mfw"], v["f"] + v["mf"] + v["fw"] + v["mfw"], v["m"] + v["mf"] + v["mw"] + v["mfw"]])
    assert (np.abs(floors.mean(0) - expected) < 4 * floors.std(0) / 300 ** .5).all(), (floors.mean(0), expected)
    assert np.mean(spreads) == pytest.approx(2 * 36, rel=.02)


def test_weights_are_like_copies_of_an_occupation():
    """An occupation of weight two and its copy give the same, up to the product of the copies, which is left out."""
    rng = np.random.default_rng(9)
    y, index = world(rng, m=3, k=3, jobs=40, size=1)
    even = w.moves({"a": y}, index, 50)
    assert w.moves({"a": y}, index, 50, weight=np.full(40, 3.))["format"]["square"] == pytest.approx(even["format"]["square"])
    half = w.moves({"a": y}, index, 50, weight=(index < 20).astype(float) + 1e-12)["model"]["square"]
    assert half == pytest.approx(w.moves({"a": y[..., :20]}, index[:20], 50)["model"]["square"]) and half != pytest.approx(even["model"]["square"])


def test_changes_given_as_differences():
    """The same number as for swaps, and an interval that holds it."""
    rng = np.random.default_rng(8)
    y, index = world(rng, m=3, k=2)
    m = w.moves({"a": y}, index, 200)["wording"]
    c = w.change([y[:, :, 0] - y[:, :, 1]], index, 200)
    assert c["value"] == pytest.approx(w.typical(m)["value"]) and c["interval"] == pytest.approx(w.typical(m)["interval"])


def test_no_effect_gives_no_floor():
    rng = np.random.default_rng(2)
    index = np.arange(76)
    s = [w.moves({"a": rng.standard_normal((5, 3, 7, 76)) * 10 + rng.standard_normal(76) * 20}, index, 2)["wording"]["square"] for _ in range(200)]
    assert abs(np.mean(s)) < 4 * np.std(s) / 200 ** .5


def test_intervals_for_these_models():
    """New occupations and cases, the same models, formats and wordings."""
    rng = np.random.default_rng(3)
    level = world(rng, job=0, case=0, mix=0)[0][..., :1]
    cells = level.reshape(-1)
    truth = {k: np.sqrt(np.mean((cells[p[:, 0]] - cells[p[:, 1]]) ** 2)) for k, p in w.pairs(level.shape[:3]).items()}
    index, hits, runs = np.repeat(np.arange(76), 2), {k: 0 for k in truth} | {"ratio": 0}, 200
    for i in range(runs):
        own = 6 * rng.standard_normal((*level.shape[:3], 76))[..., index] + 6 * rng.standard_normal((*level.shape[:3], 152))
        m = w.moves({"a": level + own + 8 * rng.standard_normal(76)[index]}, index, draws=200, seed=i)
        for k in truth:
            low, high = w.typical(m[k])["interval"]
            hits[k] += low <= truth[k] <= high
        low, high = w.ratio(m, "format", "wording")["interval"]
        hits["ratio"] += low <= truth["format"] / truth["wording"] <= high
    assert min(hits.values()) >= .88 * runs, hits


def test_intervals_for_models_of_this_kind():
    """New models, the same formats and wordings: the ratio of the expected changes, three comparisons together, as in the paper."""
    rng = np.random.default_rng(5)
    v, hits, runs, index = {k: x ** 2 for k, x in TRUE.items()}, [0, 0], 200, np.arange(76)
    p = w.pairs((2, 3, 7))["format"]
    p = p[p[:, 2] == 0]
    for i in range(runs):
        gaps, expected = {}, []
        for j in range(3):
            fixed = TRUE["f"] * rng.standard_normal((1, 3, 1)) + TRUE["w"] * rng.standard_normal((1, 1, 7)) + TRUE["fw"] * rng.standard_normal((1, 3, 7))
            own = sum(TRUE[k] * rng.standard_normal([n if c in k else 1 for c, n in zip("mfw", (7, 3, 7))]) for k in ("m", "mf", "mw", "mfw"))
            gaps[str(j)] = (fixed + own)[..., None] + 8 * rng.standard_normal(76) + 6 * rng.standard_normal((7, 3, 7, 76))
            level = fixed.reshape(-1)
            expected.append([np.mean((level[p[:, 0]] - level[p[:, 1]]) ** 2) + 2 * (v["mf"] + v["mfw"]), 2 * (v["m"] + v["mf"] + v["mw"] + v["mfw"])])
        truth = np.sqrt(np.divide(*np.mean(expected, 0)))
        r = w.ratio(w.moves(gaps, index, draws=200, seed=i), "format", "model")
        hits = [h + (low <= truth <= high) for h, (low, high) in zip(hits, (r["models"], r["jackknife"]))]
    assert min(hits) >= .88 * runs, hits


def test_a_jackknife_over_models_and_wordings():
    """For a mean of models plus a mean of wordings (on the log scale) the two variances and their degrees of freedom are known; and the interval holds the truth in new worlds."""
    rng = np.random.default_rng(7)
    a, b = rng.standard_normal(10), .5 * rng.standard_normal(7)
    less = lambda x: (x.sum() - x) / (len(x) - 1)
    low, high = np.log(w.both_ways(np.exp(a.mean() + b.mean()), np.exp(less(a) + b.mean()), np.exp(a.mean() + less(b))))
    square = np.array([a.var(ddof=1) / 10, b.var(ddof=1) / 7])
    half = w.student.ppf(.975, square.sum() ** 2 / (square ** 2 / [9, 6]).sum()) * square.sum() ** .5
    assert (low, high) == pytest.approx((a.mean() + b.mean() - half, a.mean() + b.mean() + half)) and w.both_ways(2., [2., 2.], [2., 2., 2.]) == pytest.approx([2., 2.])
    one = w.both_ways(np.exp(a.mean()), np.exp(less(a)))
    assert np.log(one) == pytest.approx([a.mean() - w.student.ppf(.975, 9) * square[0] ** .5, a.mean() + w.student.ppf(.975, 9) * square[0] ** .5])  # one list alone: the plain jackknife
    held = []
    for _ in range(2000):
        a, b = rng.standard_normal(10), .8 * rng.standard_normal(7)
        low, high = w.both_ways(np.exp(a.mean() + b.mean()), np.exp(less(a) + b.mean()), np.exp(a.mean() + less(b)))
        held.append(low <= 1 <= high)
    assert np.mean(held) == pytest.approx(.95, abs=.02)


def test_one_occupation_moves_more_than_all_of_them():
    rng = np.random.default_rng(6)
    y, index = world(rng, own=5., m=20, case=2., mix=2.)
    over, one = w.typical(w.moves({"a": y}, index, 2)["wording"])["value"], w.inside({"a": y}, index)["wording"]
    assert one ** 2 - over ** 2 == pytest.approx(2 * 25, rel=.15)


def test_a_swap_and_the_dependability_say_the_same():
    """Without noise 1 - (swap the wording)^2 / (swap wording and model)^2 is the share of the model: the dependability of one question in a fixed format."""
    rng = np.random.default_rng(4)
    y = np.concatenate([world(rng, m=12, f=1, k=8, jobs=2, job=0, case=0, mix=0, size=1)[0] for _ in range(400)], 1)[..., 0]  # [model, world, wording]
    wording = np.mean([(y[:, :, a] - y[:, :, b]) ** 2 for a in range(8) for b in range(a)])
    both = np.mean([(y[i, :, a] - y[j, :, b]) ** 2 for i in range(12) for j in range(i) for a in range(8) for b in range(8) if a != b])
    v = {k: x ** 2 for k, x in TRUE.items()}
    model, rest = v["m"] + v["mf"], v["w"] + v["mw"] + v["fw"] + v["mfw"]
    assert 1 - wording / both == pytest.approx(model / (model + rest), abs=.02)


def test_components_for_occupations_and_models_drawn_anew():
    """The first result does not change, the draws lie around it, and in most studies their middle 95% holds the share of the variance that belongs to the models."""
    rng, held = np.random.default_rng(5), 0
    truth = (TRUE["m"] ** 2 + TRUE["mf"] ** 2) / sum(v ** 2 for k, v in TRUE.items() if k != "f")
    for study in range(12):
        y, index = world(rng, m=12, jobs=40, size=1)
        found, again = w.components({"a": y}, index, 200)
        assert found == w.components({"a": y}, index) and set(again) == set(w.PARTS)
        share = (again["m"] + again["mf"]) / np.maximum(sum(np.maximum(v, 0) for k, v in again.items() if k != "f"), 1e-9)
        low, high = np.quantile(share, (.025, .975))
        held += low <= truth <= high
        assert abs(np.median(again["mfw"]) - found["mfw"]) < 1.5 and np.isfinite(share).all()
    assert held >= 9


def textbook(x):
    """Variance components for models x wordings x occupations from mean squares (random effects, one value per cell). x: [model, wording, occupation]"""
    m, k, j = x.shape
    mean = lambda *axes: x.mean(axes, keepdims=True)
    all_, a, b, c = mean(0, 1, 2), mean(1, 2), mean(0, 2), mean(0, 1)
    ab, ac, bc = mean(2), mean(1), mean(0)
    ms_m = k * j * ((a - all_) ** 2).sum() / (m - 1)
    ms_w = m * j * ((b - all_) ** 2).sum() / (k - 1)
    ms_mw = j * ((ab - a - b + all_) ** 2).sum() / (m - 1) / (k - 1)
    ms_mo = k * ((ac - a - c + all_) ** 2).sum() / (m - 1) / (j - 1)
    ms_wo = m * ((bc - b - c + all_) ** 2).sum() / (k - 1) / (j - 1)
    ms_e = ((x - ab - ac - bc + a + b + c - all_) ** 2).sum() / (m - 1) / (k - 1) / (j - 1)
    return {"m": (ms_m - ms_mw - ms_mo + ms_e) / (k * j), "w": (ms_w - ms_mw - ms_wo + ms_e) / (m * j), "mw": (ms_mw - ms_e) / j}


def test_one_format_at_a_time():
    """The study of one format gives what the analysis of variance in the textbooks gives, and on average the truth."""
    rng, found, noise = np.random.default_rng(21), [], []
    for _ in range(200):
        y, index = world(rng, m=6)
        r = w.within({"a": y}, index)
        for f, v in enumerate(r[:1]):
            x = w.by_job(y[:, f], index)[0]
            assert v == pytest.approx(textbook(x), abs=1e-9)
        found.append([[v[k] for k in ("m", "w", "mw")] for v in r])
        noise.append(w.luck(y, index))
    found = np.array(found).mean(1)
    truth = np.array([TRUE["m"] ** 2 + TRUE["mf"] ** 2, TRUE["w"] ** 2 + TRUE["fw"] ** 2, TRUE["mw"] ** 2 + TRUE["mfw"] ** 2])
    assert (np.abs(found.mean(0) - truth) < 4 * found.std(0) / 200 ** .5).all(), (found.mean(0), truth)
    assert np.mean(noise) == pytest.approx(8 ** 2 + 12 ** 2 + 6 ** 2, rel=.04)  # occupations, contests, and what a cell adds


def test_one_format_for_several_comparisons():
    rng = np.random.default_rng(22)
    (y, index), (z, _) = world(rng, m=5, jobs=40, size=1), world(rng, m=5, jobs=40, size=1)
    both, one, two = (w.within(g, index) for g in ({"a": y, "b": z}, {"a": y}, {"b": z}))
    for f in range(3):
        assert both[f] == pytest.approx({k: (one[f][k] + two[f][k]) / 2 for k in ("m", "w", "mw")})
