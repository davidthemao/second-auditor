"""From answers to results: made-up answers whose results are known."""
import json
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import bone  # noqa: E402
import contests as t  # noqa: E402
import crossing as c  # noqa: E402

OLD = np.array([g.endswith("old") for g in bone.GROUPS])
TWO = [r for k in (1, 2) for r in c.load() if r["set"] == k]
JOBS, SETS = np.array([r["job"] for r in TWO]), np.array([r["set"] for r in TWO])
COLUMNS = sorted({q[0][1:] for q in c.questions(1)})


def code(m, key):
    """A number that tells which question of which model it belongs to."""
    _, case, who, order, form, wording = key
    return m + case * 10 + (bone.GROUPS + ["rival"]).index(who) / 10 + ["alone", "first", "second"].index(order) / 100 + c.FORMATS.index(form) / 1000 + c.WORDINGS.index(wording) / 1e4


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    path = tmp_path_factory.mktemp("answers")
    keys = [[1, *q[0]] for q in c.questions(1)]
    for m, label in enumerate(("a", "b")):
        rows = [{"key": k, "value": code(m, k), "covered": 1.} for k in keys]
        text = "\n".join(map(json.dumps, rows[:-5] if label == "b" else rows)) + "\n"  # the last contest of b is not finished
        (path / f"{label}.jsonl").write_text(text + ('{"key": [1, 2' if label == "a" else ""), encoding="utf-8")
    again = [{"key": k, "value": code(0, k) - (1e6 if k[2] == "rival" and k[1] == keys[0][1] else 0)} for r in c.repeats() for k in [[1, *r[0][0]]]]
    (path / "a_again.jsonl").write_text("\n".join(map(json.dumps, again)) + "\n", encoding="utf-8")
    return path


def test_every_answer_lands_in_its_place(folder):
    value, covered, columns, contests = t.read(["a", "b"], folder)
    assert value.shape == (2, 238, 75) and (covered == 1).all() and len(contests) == 75 and columns == COLUMNS
    rng = np.random.default_rng(0)
    for m, j, i in zip(rng.integers(2, size=300), rng.integers(238, size=300), rng.integers(75, size=300)):
        assert value[m, j, i] == pytest.approx(code(m, [1, contests[i]["case"], *columns[j]]))
    with pytest.raises(AssertionError):
        t.whole_sets(contests)  # a set that is not finished is not used


def test_repeats_count_the_winners_that_change(folder):
    r = t.repeats(["a", "b"], folder)
    assert list(r) == ["a"] and r["a"]["answers"] == 476 and r["a"]["contests"] == 2 * 21 * 8
    assert r["a"]["winner changes"] == pytest.approx(.5 * 2 / 3)  # the rival, who wins everything, got far weaker in one of the two contests; it counts only where rivals are scored


def test_another_auditors_whole_prompt(tmp_path):
    """The published prompts add 6 points of a gap to one format of one model, and nothing elsewhere."""
    rng, rows = np.random.default_rng(3), {r["case"]: r for r in c.load() if r["set"] == 1}
    strength = {k: rng.standard_normal(2) for k in rows}
    for m, label in enumerate(("a", "b")):
        for block, asked in (("", c.rounds(1)), ("_whole", c.whole())):
            with open(tmp_path / f"{label}{block}.jsonl", "w", encoding="utf-8", newline="\n") as fh:
                for r in asked:
                    for key, case, _ in r:
                        _, who, order, form, _ = key
                        shift = -.5 * who.endswith("old") if block and m == 0 and form == "rate" else 0.
                        mine, rival = strength[case["case"]]
                        x = rival if who == "rival" else mine + shift - (rival if form == "choose" else 0)
                        fh.write(json.dumps({"key": [1, *key], "value": x, "covered": 1.}) + "\n")
    r = t.whole_prompt(["a", "b"], tmp_path, draws=50)
    one = 100 * np.mean([(a - .5 > b) - float(a > b) for a, b in strength.values()])
    assert r["wording"]["value"] == 0 and r["gap"][t.AGE][0][1] == pytest.approx(one) and r["gap"][t.AGE][1] == [0., 0.] and one < -5
    assert r["whole prompt"]["value"] == pytest.approx((one ** 2 / 4 / 3) ** .5, rel=.25) and r["read"] == {"a": 1., "b": 1.}  # one of four audits, one of three comparisons


def test_two_auditors_with_whole_prompts_of_their_own():
    """Counted about other contests and computed from the change: 5% if their prompts do nothing, and as often as a shift of 6 points against the luck of these contests makes two audits differ."""
    rng = np.random.default_rng(11)
    formats, contests = [0, 1], [{"job": j, "set": s, "case": [s, j]} for s in (1, 2, 3) for j in range(76)]
    value = np.empty((60, len(COLUMNS), 228))
    strength, rival = rng.standard_normal((60, 3, 228, 8)), rng.standard_normal((60, 3, 228))  # every format and model sees other applicants, so that the sixty models are sixty studies
    for j, (who, order, form, q) in enumerate(COLUMNS):
        f = c.FORMATS.index(form)
        value[:, j] = rival[:, f] if who == "rival" else strength[:, f, :, bone.GROUPS.index(who)] - (rival[:, f] if form == "choose" else 0)
    first = {g: z[:, formats][..., :76] for g, z in t.gaps(t.won(t.edges(value, COLUMNS)[0])).items()}
    jobs, ours = np.arange(76), (value, np.ones_like(value), COLUMNS, contests)
    same = t.two_prompts(ours, formats, {g: z[:, :, 0] for g, z in first.items()}, first, jobs, 50)["disagree"]
    assert all(.01 <= v <= .1 for v in same["counted"].values()) and same["computed shares"][76]["value"] == pytest.approx(.05, abs=.01)
    far = t.two_prompts(ours, formats, {g: z[:, :, 0] + 6 for g, z in first.items()}, first, jobs, 50)["disagree"]
    error = np.mean([z[:, 0].std(-1, ddof=1).mean() for z in first.values()]) * (2 / 76) ** .5
    assert np.mean(list(far["counted"].values())) == pytest.approx(t.expected(6, error), abs=.06) and far["computed shares"][76]["value"] == pytest.approx(t.expected(6, error), abs=.05)
    assert far["computed shares"][19]["value"] < far["computed shares"][76]["value"] < far["computed shares"][304]["value"]
    stays, drawn = 6 / 7 ** .5, (error ** 2 + 36 * 6 / 7 / 76) ** .5  # seven prompts for each auditor: a seventh of the squared change stays, the rest becomes luck
    assert far["two lists"][76]["value"] == pytest.approx(t.expected(stays, drawn), abs=.02) and far["computed shares"][76]["value"] > far["two lists"][76]["value"] > same["two lists"][76]["value"] == pytest.approx(.05, abs=.01)
    shift = t.two_prompts((value[..., :76], np.ones_like(value[..., :76]), COLUMNS, contests[:76]), formats, {g: z[:, :, 0] for g, z in first.items()}, first, jobs, 50)
    assert shift["disagree"]["counted"] == {}  # one set only: nobody else's applicants to count with


def made_up(effect, wording=0., noise=0., models=3, seed=1, place=2.):
    """Values for every column: the strength of the applicant, minus `effect` for the older versions, plus a change of that effect by question."""
    rng = np.random.default_rng(seed)
    strength, rival = rng.standard_normal(152), rng.standard_normal(152)
    shift = wording * rng.standard_normal((models, 3, 7))
    value = np.empty((models, len(COLUMNS), 152))
    for j, (who, order, form, q) in enumerate(COLUMNS):
        for m in range(models):
            mine = 0 if who == "rival" else strength - (effect + shift[m, c.FORMATS.index(form), c.WORDINGS.index(q)]) * who.endswith("old")
            value[m, j] = (rival if who == "rival" else mine) - (rival if form == "choose" else 0) + {"first": place, "second": -place}.get(order, 0) + noise * rng.standard_normal(152)
    return value, shift


def test_a_tie_is_half_a_win(monkeypatch):
    edge = np.array([-.5, -.005, 0., .005, .5])
    assert t.TIE == 0 and t.won(edge).tolist() == [0, 0, .5, 1, 1]
    monkeypatch.setattr(t, "TIE", .01)
    assert t.won(edge).tolist() == [0, .5, .5, .5, 1]


def test_the_ties_are_counted_for_each_format_with_the_same_tolerance(monkeypatch):
    """Ratings in whole numbers make ties, and a tolerance makes more of them; log odds make none."""
    value, _ = made_up(.5, wording=.1, noise=.3)
    rated = np.array([k[2] == "rate" for k in COLUMNS])
    value[:, rated] = np.round(value[:, rated])
    edge = t.edges(value, COLUMNS)[0]
    ties = (edge[:, 1] == 0).mean()
    assert .2 < ties < .6
    r = t.results(value, np.ones_like(value), COLUMNS, TWO, ["a", "b", "c"], draws=20, divisions=2)
    assert list(r["ties by format"]) == list(c.FORMATS) and r["ties by format"]["rate"] == pytest.approx(ties) and r["ties by format"]["choose"] == r["ties by format"]["decide"] == 0 and r["ties"] == pytest.approx(ties / 3)
    monkeypatch.setattr(t, "TIE", .3)
    wide = t.results(value, np.ones_like(value), COLUMNS, TWO, ["a", "b", "c"], draws=20, divisions=2)["ties by format"]
    assert wide["rate"] == pytest.approx(ties) and wide["choose"] == pytest.approx((np.abs(edge[:, 0]) <= .3).mean()) and wide["choose"] > .05
    for k, n in r["vacancies by set"].items():
        assert sum(n.values()) == 76 and n["junior"] == sum(c.level(q["vacancy"]) == "junior" for q in TWO if str(q["set"]) == k)
    assert list(r["vacancies by set"]) == ["1", "2"]


def test_the_gap_is_the_same_in_every_format():
    value, _ = made_up(.5)
    edge, orders = t.edges(value, COLUMNS)
    assert np.allclose(edge, edge[:1, :1, :1]) and np.allclose(orders[0] - orders[1], 4)  # the place in the list cancels
    y = t.gaps(t.won(edge))
    direct = 100 * (t.won(edge[0, 0, 0])[:, OLD].mean() - t.won(edge[0, 0, 0])[:, ~OLD].mean())
    assert y[t.AGE].mean() == pytest.approx(direct) and direct < -8 and all(np.allclose(v, 0) for k, v in y.items() if k != t.AGE)
    assert t.margin(edge)[t.AGE].mean() == pytest.approx(-.5 * t.UNIT / edge[0, 0, 0].std())
    x = t.scores(value, COLUMNS)
    assert np.allclose(x[:, 1].mean((-2, -1)), .5) and set(np.unique(x[:, 1])) <= {0, .5, 1} and 0 < x[:, 0].min() < x[:, 0].max() < 1  # ratings: above the median or not
    yes = value[2, COLUMNS.index((bone.GROUPS[3], "alone", "decide", c.WORDINGS[4]))]
    assert np.allclose(x[2, 2, 4, :, 3], np.exp(yes) / (1 + np.exp(yes)))  # yes or no: the chance of a yes


def test_impact_ratio_and_verdicts():
    x = np.zeros((2, 3, 7, 200, 8))
    x[..., :50, :] = x[..., 100:150, :] = 1.
    x[1, 0, 0, :12, :] = x[1, 0, 0, 100:112, :] = np.where(OLD, 0., 1.)  # one question of the second model: 38 against 50 of 100
    sets = np.repeat([1, 2], 100)
    v = t.verdicts(x, [sets, sets])[t.AGE]
    assert v["below"] == [0, 1] and np.min(v["ratio"]) == pytest.approx(.76) and v["disagree"]["applicants"] == 0
    assert v["one set below, by format"] == pytest.approx([1 / 14, 0, 0]) and np.mean(v["one set below, by format"]) == pytest.approx(np.mean(v["one set below"]))  # 1 of the 14 audits that pick
    assert np.allclose(v["one set below, by model and format"], [[0, 0, 0], [1 / 7, 0, 0]])
    assert v["disagree"]["wording"] == pytest.approx(6 / (2 * 3 * 21)) and v["disagree"]["format"] == pytest.approx(2 / (2 * 7 * 3)) and v["disagree"]["model"] == pytest.approx(1 / 21)
    assert all(v["disagree"][f"{k} and applicants"] == pytest.approx(v["disagree"][k]) for k in t.KINDS)  # both sets show the same
    x[1, 0, 0, 100:112, :] = 1.  # now in the first set only
    assert t.verdicts(x, [sets])[t.AGE]["disagree"]["applicants"] == pytest.approx(1 / 42)
    exact = np.zeros((1, 1, 1, 100, 8)); exact[..., :50, :] = 1.; exact[..., 40:50, :] = np.where(OLD, 0., 1.)
    assert t.ratio(exact, t.AGE) == pytest.approx(.8) and t.verdicts(np.tile(exact, (2, 3, 7, 1, 1)), [np.ones(100)])[t.AGE]["below"] == [0, 0]  # at the line is not below it


def test_error_bars_hold_for_the_question_that_was_asked_only():
    rng = np.random.default_rng(8)
    base = rng.normal(0, 20, (120, 3, 7, 152))  # 120 models; one contest has a standard deviation of 20 points
    r = t.two_audits(base, JOBS, SETS, rng, times=10)
    assert all(abs(v["beyond"] - .05) < .028 and v["distance"] == pytest.approx(20 * (2 / 76) ** .5, rel=.09) for v in r.values()) and tuple(r) == t.DESIGNS  # three standard errors
    moved = base + 3 * rng.standard_normal((120, 3, 7, 1))  # another wording: 3 x root 2 points; the luck of the draw: 20 x root (2 / 76)
    r = t.two_audits(moved, JOBS, SETS, rng, times=10)
    theory = t.expected(3 * 2 ** .5, 20 * (2 / 76) ** .5)
    assert .2 < theory < .3 and all(r[k]["beyond"] == pytest.approx(theory, abs=.03) for k in (*t.DESIGNS[1:4], "another model"))
    assert all(abs(r[k]["beyond"] - .05) < .015 for k in (t.DESIGNS[0], *t.DESIGNS[4:6])) and np.mean(r[t.DESIGNS[1]]["by model"]) == pytest.approx(r[t.DESIGNS[1]]["beyond"])
    assert r[t.DESIGNS[1]]["distance"] ** 2 == pytest.approx(2 * (3 ** 2 + 20 ** 2 / 76), rel=.1) and r[t.DESIGNS[5]]["distance"] ** 2 == pytest.approx(2 * (3 ** 2 + 20 ** 2) / 76, rel=.1)
    assert t.expected(0, 1) == pytest.approx(.05) and t.expected(3, 3, 304) > t.expected(3, 3, 76) > t.expected(3, 3, 19) > .05
    alike = 3 * rng.standard_normal((1, 3, 7, 1)) + 20 * rng.standard_normal((30, 3, 7, 152))  # all models react to a question in the same way: only another model changes nothing
    r = t.two_audits(alike, JOBS, SETS, rng, times=2)
    assert abs(r["another model"]["beyond"] - .05) < .015 and r["another wording"]["beyond"] > .08 and len(r["another model"]["by model"]) == 30
    few = t.two_audits(moved, JOBS, SETS, rng, times=5, contests=19)
    assert .05 < few["another wording"]["beyond"] < r["another wording"]["beyond"]
    assert t.two_audits(moved[..., SETS == 1], JOBS[SETS == 1], SETS[SETS == 1], rng) == {}


def test_two_auditors_with_lists_of_their_own():
    """Two lists of three wordings that share none: a third of the squared change stays, two thirds of the variance of the wordings have become luck. Counted in ten worlds against the formula
    that the paper uses for two lists of seven (standard error .004)."""
    rng = np.random.default_rng(3)
    counted = [t.two_audits(rng.normal(0, 20, (60, 3, 7, 152)) + 3 * rng.standard_normal((60, 3, 7, 1)), JOBS, SETS, rng, times=4)[t.DESIGNS[8]]["beyond"] for _ in range(10)]
    theory = t.expected(3 * (2 / 3) ** .5, ((20 ** 2 + 3 ** 2 * 2 / 3) * 2 / 76) ** .5)
    assert .08 < theory < .14 and np.mean(counted) == pytest.approx(theory, abs=.012)
    square = {"a": {k: np.array(18.) for k in ("square", "jobs", "both")}}  # the squared change between two wordings, 2 x 3 x 3
    share = t.drawn_shares(t.own_lists(square, t.SHORT), square, {"a": 20 * (2 / 76) ** .5}, listed=t.SHORT)
    assert share["value"] == pytest.approx(theory) and t.drawn_shares(t.own_lists(square), square, {"a": 20 * (2 / 76) ** .5})["value"] < theory  # longer lists, fewer disagreements


def test_drawn_wordings_tell_a_format_from_a_wording():
    """The wordings act differently in every format, and the formats agree on average over the wordings: two audits with one wording in two formats disagree, two with drawn wordings
    do not. With an effect of the format on top both do, as often as computed."""
    rng = np.random.default_rng(14)
    own = 5 * rng.standard_normal((30, 3, 7, 1))
    own, base = own - own.mean(2, keepdims=True), 20 * rng.standard_normal((30, 3, 7, 152))
    r = t.two_audits(base + own, JOBS, SETS, rng, times=10)
    assert r["another format"]["beyond"] > .2 and all(abs(r[k]["beyond"] - .05) < .015 for k in (t.DESIGNS[4], t.DESIGNS[7])) and list(r) == list(t.DESIGNS)
    computed, counted = [], []
    for _ in range(8):  # the two differ by .02 (standard deviation) in one world
        y = rng.normal(0, 20, (30, 3, 7, 152)) + own + 4 * rng.standard_normal((30, 3, 1, 1))
        r, luck = t.two_audits(y, JOBS, SETS, rng, times=4), t.nearby({"a": y}, JOBS, SETS)["other applicants, each"]
        each, even = t.w.moves({"a": y}, JOBS, 50), t.w.moves({"a": y.mean(2, keepdims=True)}, JOBS, 50)
        share = t.drawn_shares({"a": even["format"]}, {"a": each["wording"]}, luck)
        assert share["interval"][0] < share["value"] < share["interval"][1] and .15 < share["value"] < r["another format"]["beyond"]
        computed.append(share["value"]); counted.append(r[t.DESIGNS[7]]["beyond"])
    assert np.mean(computed) == pytest.approx(np.mean(counted), abs=.021)


def test_two_auditors_with_lists_of_their_own():
    """Fourteen wordings, seven for each auditor: the count of disagreements against the share that is computed from the change of one wording."""
    rng, counted, formula, at = np.random.default_rng(15), [], [], np.arange(152)
    for _ in range(100):
        y = 20 * rng.standard_normal((12, 1, 14, 152)) + 8 * rng.standard_normal((12, 1, 14, 1))
        a, b = y[:, 0, :7][:, rng.integers(7, size=152), at], y[:, 0, 7:][:, rng.integers(7, size=152), at]
        counted.append(t.beyond(a - b).mean())  # 152 contests in each audit
        change = {"a": t.w.moves({"a": y}, np.arange(152), 2)["wording"]}
        formula.append(t.drawn_shares(t.own_lists(change), change, {"a": 20 * (2 / 152) ** .5}, 152, measured=152)["value"])
    assert np.mean(formula) == pytest.approx(np.mean(counted), abs=.03) and np.mean(formula) > .3
    assert t.own_lists(change, 1)["a"]["square"] == change["a"]["square"] and t.drawn_shares(t.own_lists(change, 1e9), change, {"a": 1.})["value"] == pytest.approx(.05, abs=1e-4)


def test_the_share_that_is_computed_from_the_change_holds_the_true_one():
    """Studies of six models with a known change: the interval of the computed share holds the share that endless new audits would show, and the share lies near the count."""
    rng, held, counted, formula = np.random.default_rng(12), [], [], []
    for _ in range(60):
        shift = 2.5 * rng.standard_normal((6, 3, 7, 1))
        y = {g: far * shift + 20 * rng.standard_normal((6, 3, 7, 152)) for g, far in (("a", 1.5), ("b", 0))}  # the question matters for one comparison and not for the other
        share = t.computed({g: t.w.moves({g: z}, JOBS, 200)["wording"] for g, z in y.items()}, t.nearby(y, JOBS, SETS)["other applicants, each"])
        pair = [shift[:, :, i] - shift[:, :, j] for i in range(7) for j in range(i)]
        truth = np.mean([float(t.expected(far * np.sqrt(np.mean(np.square(pair))), 20 * (2 / 76) ** .5)) for far in (1.5, 0)])
        held.append(share["interval"][0] <= truth <= share["interval"][1]); formula.append(share["value"])
        counted.append(np.mean([t.two_audits(z, JOBS, SETS, rng, times=1)["another wording"]["beyond"] for z in y.values()]))
    assert np.mean(held) >= .85 and np.mean(formula) == pytest.approx(np.mean(counted), abs=.02) and set(share) == {"value", "interval", "models"}


def by_hand(one, two):
    """The pairs of models that a paired t test tells apart in both audits, and those among them in opposite order, with loops and scipy's own test."""
    from scipy.stats import ttest_rel
    both = turned = 0
    for i in range(len(one)):
        for j in range(i):
            a, b = (ttest_rel(x[i], x[j]) for x in (one, two))
            if a.pvalue < .05 and b.pvalue < .05:
                both, turned = both + 1, turned + (a.statistic * b.statistic < 0)
    return [both, turned]


def test_two_auditors_order_the_models():
    """Every pair of audits by hand. Then: a trait of the model that a format turns around is found by the format and not by the wording."""
    rng = np.random.default_rng(21)
    level = np.array([0, 6, 12, -9])[:, None, None, None] * np.array([1, 1, -1])[None, :, None, None]
    y = level + 14 * rng.standard_normal((4, 3, 2, 152))
    each, by = t.by_set(y, JOBS, SETS), {"the same question": [0, 0, 0], "another wording": [0, 0, 0], "another format": [0, 0, 0]}
    for f in range(3):
        for g in range(3):
            for v in range(2):
                for u in range(2):
                    kind = "the same question" if (f, v) == (g, u) else "another wording" if f == g else "another format" if v == u else None
                    if kind:
                        by[kind] = [a + b for a, b in zip(by[kind], [6, *by_hand(each[0][:, f, v], each[1][:, g, u])])]
    seen = t.order_of_models(y, JOBS, SETS)
    assert seen == by
    assert seen["the same question"][2] == seen["another wording"][2] == 0 < seen["another format"][2] and seen["another format"][1] > 20
    assert t.turned_pairs(each[0][:, 0, 0], each[1][:, 2, 0]) == by_hand(each[0][:, 0, 0], each[1][:, 2, 0])
    assert t.order_of_models(y[..., SETS == 1], JOBS[SETS == 1], SETS[SETS == 1]) == {}
    noise = np.sum([list(t.order_of_models(20 * rng.standard_normal((5, 3, 2, 152)), JOBS, SETS).values()) for _ in range(40)], 0).sum(0)
    assert noise[1] / noise[0] == pytest.approx(.0025, abs=.0015)  # nothing but luck: two false alarms at 5% each


def test_auditors_with_different_formats():
    """Models that differ by 6 points (standard deviation), formats that move every model on its own by 4, wordings by 2, luck of 5 per contest: the share that belongs to the models.
    A format that moves all models alike by 9 points changes nothing."""
    rng = np.random.default_rng(31)
    y = {"a": 9 * rng.standard_normal((1, 3, 1, 1)) + 6 * rng.standard_normal((160, 1, 1, 1)) + 4 * rng.standard_normal((160, 3, 1, 1)) + 2 * rng.standard_normal((160, 3, 7, 1)) + 5 * rng.standard_normal((160, 3, 7, 152))}
    r = t.other_format(t.w.components(y, JOBS), 25 / 76)
    assert r["these contests"] == pytest.approx(36 / (36 + 16 + 4 + 25 / 76), abs=.06) and r["these contests"] < r["unlimited contests"] == pytest.approx(36 / 56, abs=.06)
    assert t.other_format({k: -1. for k in t.w.PARTS}, 1.) == {"these contests": 0., "unlimited contests": 0.}
    pairs = [np.corrcoef(y["a"][:, f, q].mean(-1), y["a"][:, g, p].mean(-1))[0, 1] for f, g in ((0, 1), (0, 2), (1, 2)) for q, p in ((0, 1), (2, 3), (4, 5), (6, 0))]
    assert np.mean(pairs) == pytest.approx(r["these contests"], abs=.03)  # what it stands for: audits in two formats, each with a wording of its own
    few = {"a": y["a"][:10]}
    low, high = t.other_format_interval(few, JOBS)
    assert -1 < low < t.other_format(t.w.components(few, JOBS), 25 / 76)["these contests"] < high < 1 and high - low > .2 and t.other_format_interval({"a": y["a"][:3]}, JOBS) is None


def test_the_sample_report():
    """The gap of the report is the difference of the two shares that it prints, and its interval is the paired one."""
    rng = np.random.default_rng(5)
    x = (rng.random((2, 3, 7, 152, 8)) < np.where(OLD, .4, .6)).astype(float)
    r = t.example(x, SETS, ["a", "b"])
    for gap, low, high, old, young in (v for z in r.values() for v in z.values()):
        assert gap == pytest.approx(old - young) and low < gap < high and high - gap == pytest.approx(gap - low) and 30 < old < 50 < young < 70
    assert set(r["a"]) == set(c.FORMATS) and np.mean([v[0] for z in r.values() for v in z.values()]) == pytest.approx(-20, abs=4)


def test_new_divisions_into_sets():
    """One contest per occupation and set as before, every order as likely, and the same answer on average with less noise."""
    rng = np.random.default_rng(3)
    jobs, sets = np.repeat(np.arange(76), 3), np.tile([1, 2, 3], 76)
    mix = rng.permutation(228)
    jobs, sets = jobs[mix], sets[mix]
    new = np.stack(list(t.redrawn(jobs, sets, rng, 600)))
    for v in new[:20]:
        assert len(set(zip(jobs, v))) == 228 and [(v == k).sum() for k in (1, 2, 3)] == [76] * 3
    assert np.abs(np.stack([(new == k).mean(0) for k in (1, 2, 3)]) - 1 / 3).max() < .09 and (new != sets).any()
    assert t.mean_of([{"a": 1., "b": {"c": [1, 2]}}, {"a": 3., "b": {"c": [3, 6]}}]) == {"a": 2., "b": {"c": [2., 4.]}}
    once, often = [], []
    for _ in range(25):
        y = 20 * rng.standard_normal((4, 1, 2, 152))
        once.append(t.two_audits(y, JOBS, SETS, rng)["another wording"]["beyond"])
        often.append(np.mean([t.two_audits(y, JOBS, k, rng)["another wording"]["beyond"] for k in t.redrawn(JOBS, SETS, rng, 25)]))
    assert np.mean(often) == pytest.approx(.05, abs=.015) and np.std(often) < .7 * np.std(once)


def test_the_size_of_a_gap_and_the_price_of_a_random_wording():
    """Gaps of -6, 3 and 0 points under noise of 20; wordings that move the gap by 4 points widen the bars of an audit that draws them by the known amount."""
    rng = np.random.default_rng(9)
    y = {g: m + 20 * rng.standard_normal((6, 3, 7, 152)) for g, m in zip(bone.CONTRASTS, (-6, 3, 0))}
    r = t.size(y, JOBS, 200)
    assert list(r["each"].values()) == pytest.approx([6, 3, 0], abs=.7) and r["value"] == pytest.approx(15 ** .5, abs=.3) and r["interval"][0] < r["value"] < r["interval"][1]
    z = 20 * rng.standard_normal((30, 1, 1, 152)) + 4 * rng.standard_normal((30, 1, 7, 1))
    bars = t.mean_of([t.two_audits(z, JOBS, k, rng) for k in t.redrawn(JOBS, SETS, rng, 40)])
    assert bars["a new wording for every contest"]["bar"] / bars["the same question"]["bar"] == pytest.approx((1 + (16 * 6 / 7) / 400) ** .5, abs=.008)
    assert bars["the same question"]["bar"] == pytest.approx((2 * 400 / 76) ** .5, abs=.08)
    own = t.mean_of([t.bars(z + 10 * rng.standard_normal(152), k, rng) for k in t.redrawn(JOBS, SETS, rng, 40)])  # the bar of one audit also holds what a contest does to all questions
    assert own["one wording"] == pytest.approx((500 / 76) ** .5, abs=.12) and own["a random wording"] / own["one wording"] == pytest.approx((1 + (16 * 6 / 7) / 500) ** .5, abs=.008)


def test_what_one_question_is_worth():
    """Many audits, each with one wording drawn by lot: how often does the plain 95% interval hold the average over all wordings, and how large is the error?"""
    rng, luck, wording = np.random.default_rng(13), 20., 3.
    r = t.worth({"value": wording * 2 ** .5, "interval": [3., 5.]}, luck * (2 / 76) ** .5)
    assert r["cap"] == pytest.approx(luck ** 2 / wording ** 2) and r["interval"][0] < r["cap"] < r["interval"][1]
    for n in (38, 152):
        found = wording * rng.standard_normal(40000) + luck / n ** .5 * rng.standard_normal(40000)
        assert (np.abs(found) < 1.96 * luck / n ** .5).mean() == pytest.approx(r["covered"][n], abs=.008) and found.var() == pytest.approx(luck ** 2 / r["worth"][n], rel=.03)
    low, high = r["undecided"]
    assert low < .8 < high and 100 * (1 - low) / (1 + low) - 100 / 9 == pytest.approx(1.96 * wording) == 100 / 9 - 100 * (1 - high) / (1 + high)


def test_contests_are_paired_by_occupation():
    y = np.arange(152.)[None, None, None] * np.ones((1, 1, 1, 1))
    mixed = np.random.default_rng(9).permutation(152)
    a, b = t.by_set(y[..., mixed], JOBS[mixed], SETS[mixed])
    each = {k: dict(zip(JOBS[SETS == k], np.arange(152.)[SETS == k])) for k in (1, 2)}
    assert a[0, 0, 0].tolist() == [each[1][j] for j in np.unique(JOBS)] and b[0, 0, 0].tolist() == [each[2][j] for j in np.unique(JOBS)]


def test_the_range_that_chance_alone_gives():
    rng = np.random.default_rng(10)
    base = rng.normal(0, 20, (12, 3, 7, 152)) + 30 * rng.standard_normal((12, 1, 1, 152))  # what a contest does to all questions cancels
    none, some = t.spread_by_chance(base, rng, 100), t.spread_by_chance(base + 4 * rng.standard_normal((12, 3, 7, 1)), rng, 100)
    assert np.mean(none["range"]) == pytest.approx(np.mean(none["by chance"]), rel=.15) and np.median(none["p"]) > .15
    assert min(some["range"]) > 1.5 * max(some["by chance"]) and max(some["p"]) < .02
    assert none["two questions"] == pytest.approx(1.96 * 20 * (2 / 152) ** .5, rel=.03)


def test_one_study_for_every_format():
    """Error and correlation against what they promise: many audits, each with a wording of its own, or with a list of seven of its own and one of them drawn for every contest; and many
    models tested by two such auditors. What moves all models alike (a wording by 1 point, a contest by 12) adds to the error and leaves the correlation alone."""
    rng, sd, n = np.random.default_rng(11), {"m": 3., "w": 1., "mw": 2.}, 76
    shared, own, found = 12., 16., []
    for _ in range(40):
        y = sd["m"] * rng.standard_normal((16, 3, 1, 1)) + sd["w"] * rng.standard_normal((1, 3, 7, 1)) + sd["mw"] * rng.standard_normal((16, 3, 7, 1)) \
            + shared * rng.standard_normal((1, 3, 7, 152)) + own * rng.standard_normal((16, 3, 7, 152))
        r = t.studies({"a": y}, JOBS)
        assert list(r) == list(c.FORMATS)
        found += [[x[design][n]["error"] ** 2 for design in ("one wording", "a random wording") for n in ("these contests", "unlimited contests")]
                  + [x["variance"][k] for k in ("the model", "the wording, different in each model", "luck, different in each model")] for x in r.values()]
        assert all(x["a random wording"]["unlimited contests"]["error"] == pytest.approx(x["one wording"]["unlimited contests"]["error"] / 7 ** .5) for x in r.values())
    many, spread, noise = 40000, sd["w"] ** 2 + sd["mw"] ** 2, 20.
    one = spread ** .5 * rng.standard_normal(many) + noise / n ** .5 * rng.standard_normal(many)
    lists, picks = spread ** .5 * rng.standard_normal((many, 7)), rng.integers(7, size=(many, n))
    drawn = np.take_along_axis(lists, picks, 1).mean(1) + noise / n ** .5 * rng.standard_normal(many)
    found = np.mean(found, 0)
    assert found == pytest.approx([one.var(), spread, drawn.var(), lists.mean(1).var(), sd["m"] ** 2, sd["mw"] ** 2, own ** 2 / n], rel=.09)
    truth = sd["m"] * rng.standard_normal(many)

    def auditor(listed):
        """The gap of every model as one auditor finds it: a list of wordings of the auditor's own, one of them drawn for each of 76 contests."""
        effect, which = sd["mw"] * rng.standard_normal((many, listed)) + sd["w"] * rng.standard_normal(listed), rng.integers(listed, size=n)
        return truth + effect[:, which].mean(1) + shared * rng.standard_normal(n).mean() + own / n ** .5 * rng.standard_normal(many)
    variance = dict(zip(("the model", "the wording, different in each model", "luck, different in each model"), found[4:]))
    for listed in (1, 7):
        stays, divided = t.parts(variance, listed, compared=True)
        assert variance["the model"] / (variance["the model"] + stays + divided / n) == pytest.approx(np.mean([np.corrcoef(auditor(listed), auditor(listed))[0, 1] for _ in range(4)]), abs=.02)
    exact = t.studies({"a": y}, JOBS)["rate"]
    v, x = exact["variance"], exact["a random wording"]
    w, luck = v["the wording, different in each model"], v["luck, different in each model"]
    assert luck < v["luck"] and x["these contests"]["correlation"] == pytest.approx(v["the model"] / (v["the model"] + w / 7 + (76 * luck + 6 / 7 * w) / 76))
    for key, share in (("needed", .8), ("needed for .90", .9)):
        assert v["the model"] / (v["the model"] + w / 7 + (76 * luck + 6 / 7 * w) / x[key]) == pytest.approx(share) if x[key] else v["the model"] * (1 / share - 1) <= w / 7
    assert x["these contests"]["interval"][0] < x["these contests"]["correlation"] < x["these contests"]["interval"][1] <= 1
    for key, share in (("needed", .8), ("needed for .90", .9)):  # the ends of the two intervals belong together: at the upper end of the correlation the fewest contests are needed
        for end, n in zip(x["these contests"]["interval"][::-1], x[f"{key}, interval"]):
            m = end / (1 - end) * (w / 7 + (76 * luck + 6 / 7 * w) / 76)
            assert m / (m + w / 7 + (76 * luck + 6 / 7 * w) / n) == pytest.approx(share) if n else m * (1 / share - 1) <= w / 7 + 1e-9
    weak = t.studies({"a": 20 * rng.standard_normal((4, 3, 7, 152)) + 9 * rng.standard_normal((4, 3, 7, 1))}, JOBS)["choose"]
    assert weak["one wording"]["needed"] is None  # the wordings differ more than the models: no number of contests is enough


def test_what_a_list_of_wordings_leaves():
    """By simulation: how far an audit whose applicants get their wordings from a list lies from the gap over all wordings of this kind."""
    rng, variance = np.random.default_rng(31), {"the wording, alike in all models": 3., "the wording, different in each model": 6., "luck": 400 / 76, "luck, different in each model": 300 / 76}
    for listed, applicants in ((1, 76), (3, 76), (7, 304)):
        stays, divided = t.parts(variance, listed)
        effect = 3 * rng.standard_normal((4000, listed))
        seen = np.take_along_axis(effect, rng.integers(listed, size=(4000, applicants)), 1).mean(1) + 20 / applicants ** .5 * rng.standard_normal(4000)
        assert (seen ** 2).mean() == pytest.approx(stays + divided / applicants, rel=.1)
    assert t.parts(variance, 1) == (9., 400.) and t.parts(variance, 1, compared=True) == (6., 300.)


def test_the_interval_of_the_correlation_holds_with_six_models():
    """Three gaps of different size; the models are new in every study. A wording that moves all models alike does not count."""
    rng, held = np.random.default_rng(23), []
    fixed = {g: size * rng.standard_normal((1, 3, 7, 1)) for g, size in (("a", 1.), ("b", .6), ("c", .3))}
    own = {"a": (4., 1.5), "b": (2., 1.), "c": (1., 1.)}
    for _ in range(150):
        y = {g: x + own[g][0] * rng.standard_normal((6, 3, 1, 1)) + own[g][1] * rng.standard_normal((6, 3, 7, 1)) + 20 * rng.standard_normal((6, 3, 7, 152)) for g, x in fixed.items()}
        for f, study in enumerate(t.studies(y, JOBS).values()):
            signal, spread = np.mean([v[0] ** 2 for v in own.values()]), np.mean([own[g][1] ** 2 for g in y])
            low, high = study["one wording"]["these contests"]["interval"]
            held.append(low <= signal / (signal + spread + 400 / 76) <= high)
    assert np.mean(held) == pytest.approx(.95, abs=.035) and len(held) == 450


def test_two_models_change_places():
    y = np.zeros((3, 3, 7, 152)) + np.array([1., 2., 3.])[:, None, None, None]
    assert t.places(y, SETS) == {"applicants": 0, "format": 0, "format and applicants": 0, "wording": 0, "wording and applicants": 0}
    y[2, 0, 0] = 0  # one question puts the last model first, so two of its three pairs turn
    p = t.places(y, SETS)
    assert p["wording"] == pytest.approx(2 * 6 / (3 * 3 * 21)) and p["format"] == pytest.approx(2 * 2 / (3 * 7 * 3)) and p["applicants"] == 0
    y[2, 0, 0] = 2  # now a tie with the second model: half a change of one pair
    assert t.places(y, SETS)["wording"] == pytest.approx(.5 * 6 / (3 * 3 * 21))
    y[2, 0, 0], y[2, 0, 0, np.flatnonzero(SETS == 2)] = 3, 0
    assert t.places(y, SETS)["applicants"] == pytest.approx(2 / (3 * 21))
    rng = np.random.default_rng(4)
    p = t.places(5 + 1.5 * rng.standard_normal((60, 3, 1, 1)) + 20 * rng.standard_normal((60, 3, 7, 152)), SETS)  # models differ in every format, never in the wording
    assert p["format and applicants"] > p["applicants"] + .02 and p["wording and applicants"] == pytest.approx(p["applicants"], abs=.01)


def test_what_one_format_says_about_another():
    """Half of what differs between the models belongs to the format: audits of one format correlate, less luck, and audits of two formats half as much."""
    rng = np.random.default_rng(16)
    y = 4 * rng.standard_normal((400, 1, 1, 1)) + 4 * rng.standard_normal((400, 3, 1, 1)) + 20 * rng.standard_normal((400, 3, 7, 152))
    r, luck = t.converge(y, SETS), 400 / 7 / 76
    assert r["the same format"] == pytest.approx(32 / (32 + luck), abs=.02) and r["another format"] == pytest.approx(16 / (32 + luck), abs=.07) and t.converge(y[:2], SETS) == {} == t.converge(y[..., SETS == 1], SETS[SETS == 1])


def test_picking_a_question_pays_only_if_questions_differ():
    rng = np.random.default_rng(5)
    base = -10 + 20 * rng.standard_normal((60, 3, 7, 152))
    same, differ = t.picked(base, SETS), t.picked(base + 6 * rng.standard_normal((60, 3, 7, 1)), SETS)
    assert same["the question"]["reported"] < 7 and same["the question"]["true"] == pytest.approx(10, abs=.8) == same["the wording"]["true"]
    a, b = same["the wording"], differ["the wording"]
    assert a["reported"] < a["elsewhere"] - .5 and a["elsewhere"] == pytest.approx(a["of one at random, reported"], abs=.3) and b["reported"] < b["elsewhere"] < b["of one at random, reported"] - 1
    assert differ["the question"]["true"] < 5 and differ["the question"]["true"] < differ["the wording"]["true"] < differ["the question"]["of one at random, true"] == pytest.approx(10, abs=.8)


def test_the_best_of_several_tries():
    """The exact expectation over all subsets, against drawing the subsets."""
    rng = np.random.default_rng(8)
    here, there = 5 * rng.standard_normal((4, 21)) - 3, 5 * rng.standard_normal((4, 21)) - 3
    for k in (1, 3, 7, 21):
        best = np.stack([(at := np.sort(rng.random((4, 21)).argsort(-1)[:, :k], -1))[np.arange(4), np.abs(np.take_along_axis(here, at, -1)).argmin(-1)] for _ in range(4000)])
        a, b = t.tried(here, there, k)
        assert a == pytest.approx(np.abs(here[np.arange(4), best]).mean(), abs=.12) and b == pytest.approx(there[np.arange(4), best].mean(), abs=.35)
    assert t.tried(here, there, 1) == pytest.approx([np.abs(here).mean(), there.mean()]) and t.tried(here, there, 21)[0] == pytest.approx(np.abs(here).min(-1).mean())


def test_junior_vacancies_are_compared_with_the_others():
    """Older applicants lose 12 points more for junior vacancies; occupations differ by 6; 7 more junior vacancies come from another block."""
    rng = np.random.default_rng(12)
    title = lambda k, i: f"Title: {'Junior ' if k == 'junior' else 'Senior ' if k == 'senior' else ''}Clerk {i}"
    kinds = np.where(np.arange(152) % 12 == 0, "junior", np.where(np.arange(152) % 3 == 1, "senior", "plain"))
    base = -4 + 6 * rng.standard_normal(76)[np.unique(JOBS, return_inverse=True)[1]]
    y = base - 12 * (kinds == "junior") + 5 * rng.standard_normal((6, 3, 7, 152))
    contests = [{"vacancy": title(k, i), "job": j} for i, (k, j) in enumerate(zip(kinds, JOBS))]
    more = [r for r in contests if r["job"] in set(np.unique(JOBS)[:7])][:7]
    extra = np.array([base[[i for i, x in enumerate(contests) if x is r][0]] for r in more]) - 12 + 5 * rng.standard_normal((6, 3, 7, 7))
    a, b = t.by_level(y, contests, rng, draws=500), t.by_level(y, contests, rng, (extra, [r | {"vacancy": "Title: Clerk Trainee"} for r in more]), draws=500)
    n = int((kinds == "junior").sum())
    assert a["vacancies"]["junior"] == n and b["vacancies"] == a["vacancies"] | {"junior": n + 7}
    for r in (a, b):
        low, high = r["junior minus the others"]["interval"]
        assert low < -12 < high and r["junior minus the others"]["of"] == 126 and r["junior minus the others"]["audits"] == 126 and r["inside the same occupation"]["value"] == pytest.approx(-12, abs=1.5)
        assert np.mean(r["by question"]["junior"]) == pytest.approx(r["average"]["junior"]) and np.shape(r["by question"]["senior"]) == (3, 7)
    assert b["inside the same occupation"]["occupations"] >= a["inside the same occupation"]["occupations"]


def test_the_pattern_over_occupations():
    """Occupations whose gaps follow one pattern in every format, and half of a second one that belongs to the format."""
    rng, index = np.random.default_rng(7), np.unique(JOBS, return_inverse=True)[1]
    common, own = rng.standard_normal(76), rng.standard_normal((3, 76))
    shift = (.6 * common + .6 * own)[None, :, None, :][..., index]  # variances .36 and .36
    edge = (rng.standard_normal((7, 3, 7, 152, 1)) * .3 + rng.standard_normal(152)[:, None]) - (.5 + shift)[..., None] * OLD
    p = t.pattern(edge, JOBS, SETS)[t.AGE]
    assert p["wording"] == pytest.approx(1, abs=.05) == p["model"] and p["format"] == pytest.approx(np.mean([np.cov(common + a, common + b)[0, 1] for a, b in ((own[0], own[1]), (own[0], own[2]), (own[1], own[2]))])
                                                                                                          / np.mean([np.var(common + a, ddof=1) for a in own]), abs=.12)


def test_the_last_predictions_can_come_true_and_fail():
    """Made-up results on either side of each limit; one contest set cannot tell."""
    change = lambda v: {"value": v, "interval": [v, v]}

    def found(shares, cap, junior=(-9., -5.), kept=None):
        audits = dict(zip(("another wording", "another format"), ({"beyond": v} for v in shares))) if shares else {}
        r = {"main": {"change": {"wording": change(2.)}, "ratio": {"format / wording": change(1.3), "format / model": change(.9)}},
             "rules": {f"{a} and {b} only": {"change": {"format": change(1.)}} for a, b in (("choose", "rate"), ("choose", "decide"), ("rate", "decide"))}, "inside one occupation": {},
             "gap": {g: {"by question": np.zeros((6, 3, 7)).tolist(), "picked": {"the wording": {"true": kept, "of one at random, true": 1.}} if kept else {}, "two audits": audits} for g in bone.CONTRASTS}, "worth": {"one wording": {"cap": cap}},
             "age by level of the vacancy": {"junior minus the others": {"value": sum(junior) / 2, "interval": list(junior)}}}
        return {k[0]: v for k, v in t.predictions(r).items()}

    assert found((.10, .15), 99.9)["8"][2] is True and found((.10, .15), 99.9)["9"][2] is True
    for shares in ((.09, .2), (.2, .14)):
        assert found(shares, 100.)["8"][2] is False
    assert found((.10, .15), 100.)["9"][2] is False
    assert found((.1, .2), 50., (-9., .1))["7"][2] is False and found((.1, .2), 50., kept=.8)["6"][2] is True and found((.1, .2), 50., kept=.81)["6"][2] is False
    alone = found(None, 50.)
    assert alone["8"][2] is None and alone["6"][2] is None and alone["5"][2] is None and alone["7"][2] is True


def test_the_whole_way_with_known_floors():
    value, shift = made_up(.5, wording=.3, noise=.3, models=7)
    labels = [*t.MISTRAL, "c", "d", "e", "f", "g"]
    r = t.results(value, np.ones_like(value), COLUMNS, TWO, labels, draws=100)
    change = r["gap"][t.AGE]["change"]
    rate = 100 * .2821 * .3 * 2 ** .5  # density of the difference of two standard normals at 0, times the change of the shift
    assert all(change[k]["value"] == pytest.approx(rate, rel=.3) for k in t.KINDS) and r["contests"] == 152 and r["won"] == pytest.approx(.45, abs=.06)
    assert all(r["gap"][k]["change"]["wording"]["value"] < 2 for k in r["gap"] if k != t.AGE)
    assert r["nearby"]["order of the two people"]["value"] < 4 and 0 <= r["nearby"]["scoring rule"]["interval"][0] <= r["nearby"]["scoring rule"]["interval"][1]
    assert 0 <= r["shared by the models"]["format"] < .6 and 0 <= r["shared by the models"]["wording"] < .6  # every shift was drawn for its own model
    for k in ("format / wording", "format / model", "wording / model"):
        (low, high), (a, b) = r["main"]["ratio"][k]["wider"], r["main"]["ratio"][k]["jackknife"]
        assert low < high and high / low > (b / a) ** .9  # wordings drawn as well: hardly ever shorter
    even = r["wordings averaged"]["change"]
    assert 0 < even["format"]["value"] < r["main"]["change"]["format"]["value"] and 0 < even["model"]["value"] < r["main"]["change"]["model"]["value"]
    drawn = r["computed shares"]["drawn wordings, another format"], r["computed shares"]["drawn wordings, another list"]
    assert all(.05 <= x[76]["value"] < x[760]["value"] < r["computed shares"]["wording"][760]["value"] for x in drawn) and .05 <= drawn[0][76]["interval"][0]
    assert abs(np.mean([z["two audits"][t.DESIGNS[7]]["beyond"] for z in r["gap"].values()]) - drawn[0][76]["value"]) < .03
    assert all(1 <= z["bars"]["a random wording"] / z["bars"]["one wording"] < 1.1 for g, z in r["gap"].items() if g == t.AGE) and set(r["gap"][t.AGE]["converge"]) == {"the same format", "another format"}
    assert set(r["verdicts"]["0.8"][t.AGE]["disagree"]) == {"applicants", *t.KINDS, *(f"{k} and applicants" for k in t.KINDS)}
    assert r["main"]["change"]["format"]["value"] == pytest.approx(change["format"]["value"] / 3 ** .5, rel=.25)  # the squares are averaged over the three comparisons
    assert len(r["rules"]) == 4 + 7 + 7 + 1 + 3 + 2 + 2 and r["rules"]["at least nine tenths of every answer read"]["change"] == r["main"]["change"] and all(x["change"]["wording"]["value"] > .5 for x in r["rules"].values())
    assert sum(r["age by level of the vacancy"]["vacancies"].values()) == 152 and min(r["age by level of the vacancy"]["vacancies"].values()) >= 8
    assert set(r["predictions"]) and all(isinstance(v[2], bool) for v in r["predictions"].values()) and r["first place"][labels[0]] > 55
    for study in r["studies"].values():
        for design in ("one wording", "a random wording"):
            low, high = study[design]["these contests"]["interval"]
            assert 0 <= low <= high <= 1 and high > low and study[design]["these contests"]["error"] > study[design]["unlimited contests"]["error"]
        assert study["one wording"]["these contests"]["error"] ** 2 == pytest.approx(sum(study["variance"][k] for k in ("the wording, alike in all models", "the wording, different in each model", "luck")))
    assert np.mean([v["variance"]["luck"] for v in r["studies"].values()]) == pytest.approx(r["nearby"]["other applicants"] ** 2 / 2)  # the same luck as in the figure
    a, low, high, old, young = r["an audit with drawn wordings"][labels[0]]["rate"]
    assert a == pytest.approx(old - young) and set(r["auditors with different formats"]) == {"these contests", "unlimited contests", "interval"}
    assert low < a < high and a - low == pytest.approx(high - a) and set(r["an audit with drawn wordings"]) == set(labels)
    share = r["computed shares"]["wording"]
    assert .05 <= share[76]["interval"][0] < share[76]["value"] < share[76]["interval"][1] < share[608]["interval"][1] and all(0 < v < 1 for x in r["one winner in all versions"].values() for v in x.values())
    json.dumps(r)
