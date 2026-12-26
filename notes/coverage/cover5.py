"""How often does the interval for the correlation between two auditors with different answer formats (contests.other_format_interval) hold the true value, if the models are new in every
simulated study? Two contests per occupation, three gaps of different size. Usage: cover5.py SRC SEED WORLDS MODELS KIND
KIND: usual | formats (the format acts mostly in each model on its own) | models (the models differ more than anything else)."""
import json, sys, time
import numpy as np
sys.path.insert(0, sys.argv[1])
import contests as t
seed, worlds, m, kind = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
rng = np.random.default_rng([seed, m, 17])
SD = {"usual": (3., 3., 1., 1.5), "formats": (1.5, 4., 1., 1.5), "models": (4., 1.5, 1., 1.)}[kind]  # standard deviations in points, each model on its own: model, format, wording, format and wording
size, F, K, jobs, n = (1., .6, .3), 3, 7, np.tile(np.arange(76), 2), lambda *s: rng.standard_normal(s)
SHARED, OWN = (8., 12.), (5., 11.)  # luck by occupation and by contest: alike in all models, and in each model on its own
q, own, held, began = float(np.mean(np.square(size))), (OWN[0] ** 2 + OWN[1] ** 2) / 76, [], time.time()
true = q * SD[0] ** 2 / (q * sum(s ** 2 for s in SD) + own)
for _ in range(worlds):
    luck = lambda s, d: s[0] * n(d, F, K, 76)[..., jobs] + s[1] * n(d, F, K, 152)
    y = {str(g): (z * (SD[0] * n(m, 1, 1) + SD[1] * n(m, F, 1) + SD[2] * n(m, 1, K) + SD[3] * n(m, F, K) + 2 * n(1, F, 1) + n(1, F, K)))[..., None] + luck(SHARED, 1) + luck(OWN, m) for g, z in enumerate(size)}
    parts = t.w.components(y, jobs)
    found = t.other_format(parts, np.mean([t.w.luck(v, jobs, compared=True) for v in y.values()]) / 76)["these contests"]
    low, high = t.other_format_interval(y, jobs)
    held.append((low <= true <= high, found, high - low))
h = np.array(held, float)
print(json.dumps({"kind": kind, "holds": round(float(h[:, 0].mean()), 3), "studies": worlds, "truth": round(true, 3), "mean estimate": round(float(h[:, 1].mean()), 3), "sd": round(float(h[:, 1].std(ddof=1)), 3), "mean length": round(float(h[:, 2].mean()), 3), "seconds": round(time.time() - began)}))
