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


def test_the_two_halves_share_no_applicant():
    """Nothing but noise: which of two models has the smaller gap in one half says nothing about the other half, so half of the pairs change places."""
    rng = np.random.default_rng(12)
    r = big.smaller_gap({k: 20 * rng.standard_normal((14, 2, 1, 760)) for k in "abcd"}, JOBS, rng, times=20)
    for kind in ("the same question", "another format"):
        assert np.mean([v[kind] / v["pairs"] for v in r.values()]) == pytest.approx(.5, abs=.06)
