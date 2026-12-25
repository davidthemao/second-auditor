"""How often does the interval for the correlation between two auditors (Table 1, contests.studies) hold the true value, if the models AND the wordings are new in every simulated study?
Two contests per occupation, three gaps of different size. Usage: cover4.py SRC SEED WORLDS MODELS KIND
KIND: usual | flat (the wording acts alike in all models) | strong (the wording acts mostly in each model on its own) | alike (models that hardly differ)."""
import json, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import contests as t
seed, worlds, m, kind = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
rng = np.random.default_rng([seed, m, 13])
SD = {"usual": (3., .8, 1.8), "flat": (3., 1.7, .4), "strong": (3., .5, 3.), "alike": (1., .8, 1.8)}[kind]  # standard deviations in points: model, wording alike, wording in each model
size, F, K, jobs, n = (1., .6, .3), 3, 7, np.tile(np.arange(76), 2), lambda *s: rng.standard_normal(s)
SHARED, OWN = (8., 12.), (5., 11.)  # luck by occupation and by contest: alike in all models, and in each model on its own
q, held = float(np.mean(np.square(size))), {}
for _ in range(worlds):
    luck = lambda s, d: s[0] * n(d, F, K, 76)[..., jobs] + s[1] * n(d, F, K, 152)
    y = {str(g): (5 + z * (SD[0] * n(m, F, 1) + SD[1] * n(1, F, K) + SD[2] * n(m, F, K)))[..., None] + luck(SHARED, 1) + luck(OWN, m) for g, z in enumerate(size)}
    own = (OWN[0] ** 2 + OWN[1] ** 2) / 76
    for study in t.studies(y, jobs).values():
        for design, listed in (("one wording", 1), ("a random wording", 7)):
            wrong = q * SD[2] ** 2 / listed + own + q * SD[2] ** 2 * (1 - 1 / listed) / 76
            true, found = q * SD[0] ** 2 / (q * SD[0] ** 2 + wrong), study[design]["these contests"]
            held.setdefault(design, []).append((found["interval"][0] <= true <= found["interval"][1], found["correlation"], true, found["interval"][1] - found["interval"][0]))
print(json.dumps({k: {"holds": round(float(np.mean([x[0] for x in v])), 4), "studies": len(v), "mean estimate": round(float(np.mean([x[1] for x in v])), 3), "truth": round(v[0][2], 3),
                      "mean length": round(float(np.mean([x[3] for x in v])), 3)} for k, v in held.items()}))
