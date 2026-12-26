"""The planning script against audits that are simulated one by one, and against the formula of the paper's analysis."""
import pathlib
import subprocess
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
import plan  # noqa: E402

SHIFT, LUCK = 2.5, 25.  # how much wordings differ, how much applicants differ (standard deviations in points)


def test_the_estimate_finds_what_was_put_in():
    rng = np.random.default_rng(1)
    found = np.array([plan.estimate((rng.normal(0, LUCK, (76, 1)) * .6 + rng.normal(0, LUCK * .8, (76, 7)) + rng.normal(0, SHIFT, 7)).tolist()) for _ in range(1500)])
    truth = np.array([SHIFT ** 2, LUCK ** 2])
    assert abs(found[:, 1].mean() / truth[1] - 1) < .02  # negative estimates count as 0, so the first part is a little too large on average
    assert truth[0] * .97 < found[:, 0].mean() < truth[0] * 1.15


def test_the_error_is_the_error_of_simulated_audits():
    rng = np.random.default_rng(2)
    for listed, n in ((1, 76), (3, 152), (7, 76)):
        times = 6000
        shifts = rng.normal(0, SHIFT, (times, listed))
        drawn = np.take_along_axis(shifts, rng.integers(listed, size=(times, n)), 1)
        seen = np.sqrt(((drawn + rng.normal(0, LUCK, (times, n))).mean(1) ** 2).mean())
        assert abs(seen / plan.error(SHIFT ** 2, LUCK ** 2, n, listed) - 1) < .03


def test_the_same_formula_as_in_the_analysis():
    import contests as t
    variance = {"the wording, alike in all models": 2., "the wording, different in each model": 4.25, "luck": LUCK ** 2 / 76}
    for listed in (1, 7):
        still, divided = t.parts(variance, listed)
        assert np.isclose(plan.error(6.25, LUCK ** 2, 300, listed) ** 2, still + divided / 300)


def test_the_number_of_applicants_is_enough_and_not_too_many():
    n = plan.needed(6.25, 625., 7, 1.5)
    assert plan.error(6.25, 625., n, 7) <= 1.5 < plan.error(6.25, 625., n - 1, 7)
    assert plan.needed(6.25, 625., 1, 2.5) is None and plan.needed(0., 625., 1, 5.) == 25


def test_the_script_runs(tmp_path):
    rng = np.random.default_rng(3)
    cells = rng.normal(0, LUCK, (76, 7)) + rng.normal(0, SHIFT, 7)
    path = tmp_path / "pilot.csv"
    path.write_text("applicant," + ",".join(f"wording {k}" for k in range(1, 8)) + "\n" + "".join(f"a{i}," + ",".join(f"{v:.2f}" for v in row) + "\n" for i, row in enumerate(cells)), encoding="utf-8")
    out = subprocess.run([sys.executable, str(HERE / "src" / "plan.py"), str(path), "1.5"], capture_output=True, text=True, check=True).stdout
    assert "76 applicants, 7 wordings" in out and "applicants for 1.5 points" in out and len(plan.read(path)) == 76
