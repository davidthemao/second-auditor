"""New models AND new wordings in every world (formats stay): how often do the intervals with an asterisk hold the true value? The ratios: jackknife over the models alone and over models and
wordings (swap.both_ways). The dependability: chi-square interval, whose wordings are held fixed. Usage: cover3.py SRC SEED WORLDS MODELS SIZES [flat]; flat: the wording acts alike in all models."""
import json, sys
import numpy as np
from scipy import stats
sys.path.insert(0, sys.argv[1])
import swap as w
seed, worlds, m = map(int, sys.argv[2:5]); size = [float(v) for v in sys.argv[5].split(",")]
rng = np.random.default_rng([seed, m, 11])
SD = {"m": 3., "f": 1.5, "w": .8, "mf": 2.5, "mw": 1.5, "fw": .8, "mfw": 1.2} if len(sys.argv) < 7 else {"m": 3., "f": 1.5, "w": 1.7, "mf": 2., "mw": .3, "fw": .8, "mfw": .3}
F, K, J, jobs = 3, 7, 76, np.arange(76)
n = lambda *s: rng.standard_normal(s)
half = lambda x: np.mean([(x[i] - x[j]) ** 2 for i in range(len(x)) for j in range(i)])
held, q = {}, np.mean(np.square(size))
add = lambda k, v, t: held.setdefault(k, []).append((v[0] <= t <= v[1], v[1] - v[0]))
for _ in range(worlds):
    gaps, own = {}, 0
    for g, z in enumerate(size):
        f = SD["f"] * n(1, F, 1); own += z ** 2 * half(f[0, :, 0]) / len(size)
        level = 5 + z * (f + SD["w"] * n(1, 1, K) + SD["fw"] * n(1, F, K) + SD["m"] * n(m, 1, 1) + SD["mf"] * n(m, F, 1) + SD["mw"] * n(m, 1, K) + SD["mfw"] * n(m, F, K))
        gaps[g] = level[..., None] + 14 * n(1, 1, 1, J) + 6 * n(m, 1, 1, J) + 11 * n(m, F, K, J)
    two = lambda *k: 2 * q * sum(SD[x] ** 2 for x in k)
    true = {"wording": two("w", "fw", "mw", "mfw"), "format": own + two("fw", "mf", "mfw"), "model": two("m", "mf", "mw", "mfw")}
    r = w.moves(gaps, jobs, 2)
    less = [w.moves({g: y[:, :, [i for i in range(K) if i != k]] for g, y in gaps.items()}, jobs, 2) for k in range(K)]
    for a, b in (("format", "wording"), ("format", "model")):
        x, t = w.ratio(r, a, b), (true[a] / true[b]) ** .5
        add(f"{a} / {b}, jackknife over the models", x["jackknife"], t)
        add(f"{a} / {b}, over models and wordings", w.both_ways(x["value"], x["without each"], [w.ratio(v, a, b)["value"] for v in less]), t)
    for f, v in enumerate(w.within(gaps, jobs)):
        s, spread, noise = two("m", "mf") / 2, two("w", "fw", "mw", "mfw") / 2, 14 ** 2 + 6 ** 2 + 11 ** 2
        est, luck = max(v["w"], 0) + max(v["mw"], 0), np.mean([w.luck(y[:, f:f + 1], jobs) for y in gaps.values()])
        seen = np.array([y[:, f].mean((1, 2)).var(ddof=1) for y in gaps.values()])
        free = (m - 1) * seen.sum() ** 2 / (seen ** 2).sum()
        ends = np.maximum(free * seen.mean() / stats.chi2.ppf((.975, .025), free) - (seen.mean() - v["m"]), 0)
        for name, wrong, t in (("one wording", est + luck / 76, spread + noise / 76), ("a random wording", est / 7 + (luck + est * 6 / 7) / 76, spread / 7 + (noise + spread * 6 / 7) / 76)):
            add(f"dependability, {name}, chi-square", ends / (ends + wrong), s / (s + t))
print(json.dumps({k: [int(sum(x[0] for x in v)), len(v), float(np.mean([x[1] for x in v]))] for k, v in held.items()}))
