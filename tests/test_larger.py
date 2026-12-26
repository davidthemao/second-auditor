"""The two-audit test on data shaped like the published decisions, with a known answer."""
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import contests as t  # noqa: E402
import larger as big  # noqa: E402

JOBS = np.repeat(np.arange(76), 10)


def test_audits_of_one_format_agree_as_often_as_their_bars_promise():
    rng = np.random.default_rng(2)
    y = {"a": 20 * rng.standard_normal((40, 2, 1, 760)), "b": 20 * rng.standard_normal((40, 2, 1, 760)) + 30 * rng.standard_normal((40, 1, 1, 76)).repeat(10, -1)}  # occupations may differ
    r = big.two_audits(y, JOBS, rng, times=20)
    assert set(r) == {"a", "b", "together"} and "the same question" not in r["a"][760] and r["together"][76]["another format"] == pytest.approx((r["a"][76]["another format"] + r["b"][76]["another format"]) / 2)
    for size in (19, 76, 380):
        for v in r["together"][size].values():
            assert v == pytest.approx(.05, abs=.02)


def test_a_known_move_of_the_format_is_found_more_often_in_larger_audits():
    rng = np.random.default_rng(4)
    move = 6 * rng.standard_normal((300, 1, 1, 1))  # between the two formats, one for every model
    y = {"a": 20 * rng.standard_normal((300, 2, 1, 760)) + np.concatenate([move * 0, move], 1)}
    r = big.two_audits(y, JOBS, rng, times=10)["a"]
    for size in (38, 152, 760):
        assert r[size]["another format"] == pytest.approx(float(t.expected(6, 20 * (2 / size) ** .5, size, size)), abs=.045)
    with pytest.raises(AssertionError):
        big.two_audits(y, JOBS[::-1], rng, times=1)


def test_which_of_two_models_has_the_smaller_gap():
    rng = np.random.default_rng(6)
    size = np.array([1., 5., 9., 13.])[:, None, None, None] * np.array([-1., 1.])[None, :, None, None]  # the sign differs between the formats, the size does not
    r = big.smaller_gap({"a": size + 3 * rng.standard_normal((4, 2, 1, 760)), "b": size * [[[[1.]], [[1.]]]] * (np.arange(4)[:, None, None, None] % 2 * np.array([0., 2.])[None, :, None, None] + 1)
                         + .1 * rng.standard_normal((4, 2, 1, 760))}, JOBS, rng, times=5)
    assert r["a"] == {"pairs": 6, "the same question": 0, "another format": 0, "whole": 0}
    assert r["b"]["the same question"] == 0 and r["b"]["whole"] == r["b"]["another format"] == 1  # 1, 5, 9, 13 against 1, 15, 9, 39: only the middle two change places


def test_whether_two_audits_agree_about_the_models():
    """In "a" both audits see the same models, in "b" each sees its own; within one audit both are steady."""
    rng = np.random.default_rng(3)
    level, luck = 4 * rng.standard_normal((200, 1, 1, 1)), lambda: 20 * rng.standard_normal((200, 2, 1, 760))
    r = big.converge({"a": level + luck(), "b": 4 * rng.standard_normal((200, 2, 1, 1)) + luck()}, JOBS, rng, times=5)
    steady = 16 / (16 + 400 / 380)
    assert r["a"]["within"] == pytest.approx([steady] * 2, abs=.02) == r["b"]["within"] and r["a"]["between"] == pytest.approx(16 / (16 + 400 / 760), abs=.02) and abs(r["b"]["between"]) < .2
    low, high = r["b"]["interval"]
    assert low < r["b"]["between"] < high and high - low == pytest.approx(2 * 1.96 / 197 ** .5, abs=.02) and len(r["a"]["without each"]) == 200
    one = np.array(r["b"]["one division"])  # [model, audit, half], for the figure
    assert one.shape == (200, 2, 2) and np.corrcoef(one[:, 0].T)[0, 1] == pytest.approx(steady, abs=.02) and abs(np.corrcoef(one[:, 0, 0], one[:, 1, 0])[0, 1]) < .2
    assert r["a"]["same sign"] > 170 and r["a"]["same sign, two models"] == pytest.approx(100, abs=15)
    down = big.converge({"a": -50 + level + luck()}, JOBS, rng, times=1)["a"]
    assert down["same sign"] == 200 == down["same sign, two models"]  # all models lean the same way: the count says nothing about a model


def test_pairs_of_models_that_change_places():
    """Ten models in the same order in both audits, or in the opposite one; the interval of the correlation belongs to these models and is far shorter than the one for models of this kind."""
    rng = np.random.default_rng(8)
    level, luck = 3. * np.arange(10)[:, None, None, None], lambda: 20 * rng.standard_normal((10, 2, 1, 760))
    flip, mixed = np.concatenate([level, -level], 1), np.concatenate([level, level[[1, 0, 5, 3, 9, 2, 6, 8, 7, 4]]], 1)
    r = big.converge({"same": level + luck(), "opposite": flip + luck(), "mixed": mixed + luck()}, JOBS, rng, times=3, draws=300)
    clear, turned = r["same"]["pairs"]
    assert turned == 0 and 30 < clear <= 45 and r["opposite"]["pairs"][0] == r["opposite"]["pairs"][1] > 30
    assert all(a <= 36 and b == 0 for a, b in r["same"]["pairs, without each"]) and r["opposite"]["pairs, two halves"][1] == 0 < r["opposite"]["pairs, two halves"][0] <= 3 * 2 * 45
    low, high = r["mixed"]["interval, these models"]
    assert low < r["mixed"]["between"] < high < .8 and high - low < .3 * np.diff(r["mixed"]["interval"])[0]


def test_the_formula_gives_the_share_that_is_counted():
    rng = np.random.default_rng(14)
    y = {k: 3 * rng.standard_normal((400, 2, 1, 1)) + 20 * rng.standard_normal((400, 2, 1, 760)) for k in "ab"}
    counted, formula = big.two_audits(y, JOBS, rng, times=10)["together"], big.by_formula(y, JOBS)
    assert set(formula) == set(counted) and all(formula[n] == pytest.approx(v["another format"], abs=.035) for n, v in counted.items()) and formula[760] > .5


def test_the_two_halves_share_no_applicant():
    """Nothing but noise: which of two models has the smaller gap in one half says nothing about the other half, so half of the pairs change places."""
    rng = np.random.default_rng(12)
    r = big.smaller_gap({k: 20 * rng.standard_normal((14, 2, 1, 760)) for k in "abcd"}, JOBS, rng, times=20)
    for kind in ("the same question", "another format"):
        assert np.mean([v[kind] / v["pairs"] for v in r.values()]) == pytest.approx(.5, abs=.06)


def test_whether_two_audits_agree_about_the_occupations():
    rng = np.random.default_rng(9)
    at, luck = np.repeat(np.arange(76), 10), lambda: 12 * rng.standard_normal((1, 2, 1, 760)) + 5 * rng.standard_normal((10, 2, 1, 760))  # the luck of the applicants, mostly the same for all models
    true, seen, most, other = 4 / (4 ** 2 + (12 ** 2 + 5 ** 2 / 10) / 10) ** .5, [], [], []
    for _ in range(60):
        place = 4 * rng.standard_normal((2, 76))
        r = big.occupations({"alike": place[0][None, None, None, at] + luck() + 9 * rng.standard_normal((10, 2, 1, 1)), "apart": place[:, at][None, :, None] + luck()}, JOBS, draws=50)
        seen.append(r["alike"]["between"]); most.append(r["alike"]["ceiling"]); other.append(r["apart"]["between"])
    assert np.mean(seen) == pytest.approx(true ** 2, abs=.03) and np.mean(most) == pytest.approx(true ** 2, abs=.03) and np.mean(other) == pytest.approx(0, abs=.04)
    low, high = r["alike"]["interval"]
    assert low < r["alike"]["between"] < high and np.array(r["alike"]["by occupation"]).shape == (76, 2)


def test_occupations_with_some_vacancies_left_out():
    rng = np.random.default_rng(10)
    x = rng.standard_normal((4, 2, 1, 760))
    keep = np.tile(np.arange(760) % 10 < 7, (2, 1))
    a = big.occupations({"a": x}, JOBS, keep, 20)["a"]
    b = big.occupations({"a": x[..., keep[0]]}, JOBS[keep[0]], None, 20)["a"]
    assert a == b
    with pytest.raises(AssertionError):
        big.occupations({"a": x}, JOBS, keep & (np.arange(760) > 8), 20)


def test_five_scoring_rules_for_ratings():
    """Two models with the same ratings, one of them with every step half as large: the shares and standard deviations agree, the log ratio does not. A group that is always rated higher leads under
    every rule."""
    rng = np.random.default_rng(8)
    r = rng.integers(1, 8, size=(400, 8, 1)).astype(float)
    r[:, 4:] += 2
    raw = np.concatenate([(r - 1) / 10, (r - 1) / 20], 2)
    gap = big.scored(raw, [4, 5, 6, 7], [0, 1, 2, 3])
    assert list(gap) == ["best half", "best quarter", "best tenth", "standard deviations", "log ratio"] and all((v > 0).all() for v in gap.values())
    assert all(gap[k][0] == pytest.approx(gap[k][1]) for k in list(gap)[:4]) and gap["log ratio"][0] > 1.2 * gap["log ratio"][1]
    a, b = r[:, 4:].mean(), r[:, :4].mean()
    assert gap["log ratio"][0] == pytest.approx(np.log(a / b)) and gap["standard deviations"][0] == pytest.approx((a - b) / r.std())
    assert all((v < 0).all() for v in big.scored(raw, [0, 1, 2, 3], [4, 5, 6, 7]).values())
