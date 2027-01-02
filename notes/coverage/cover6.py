"""How often does the interval for the correlation between two fixed answer formats (src/pairs.py, `interval`) hold the truth, if the models are new in every simulated study?
Ten models, three gaps, seven wordings, 228 contests in 76 occupations. The two formats differ like picking and judging one person alone.

    python cover6.py SEED STUDIES KIND        KIND: none, some or much (what the two formats share)

1,000 studies of each kind, seed 7: 96, 96 and 96% with 76 applicants, 96, 96 and 98% with unlimited applicants. The same jackknife without Fisher's scale: 92 to 94%."""
import json
import sys
import time

import numpy as np

import pairs as p

seed, studies, kind = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
rng = np.random.default_rng([seed, 29])
n = lambda *s: rng.standard_normal(s)
rho = {"none": 0., "some": .5, "much": .8}[kind]
MODELS, WORDINGS, JOBS = 10, 7, np.tile(np.arange(76), 3)
apart, word, sizes = np.array([5.5, 2.5]), np.array([.8, .8]), (1.3, .8, .6)  # in points: between models, by wording; the three gaps
OWN = (7., 12.)  # luck by occupation and by contest, each model on its own
luck = (OWN[0] ** 2 + OWN[1] ** 2) / 76
L = np.linalg.cholesky(np.array([[1, rho], [rho, 1]]))
s2 = float(np.mean(np.square(sizes)))
V = s2 * (apart ** 2 + word ** 2)
truth = {76: s2 * rho * apart.prod() / np.sqrt((V + luck).prod()), np.inf: s2 * rho * apart.prod() / np.sqrt(V.prod())}
held, found, began = {c: [] for c in truth}, {c: [] for c in truth}, time.time()
for _ in range(studies):
    y = {}
    for g, z in enumerate(sizes):
        both = (n(MODELS, 2) @ L.T) * apart
        gap = z * (both[:, :, None] + word[None, :, None] * n(MODELS, 2, WORDINGS)) + n(1, 2, 1) * 3
        y[str(g)] = gap[..., None] + OWN[0] * n(MODELS, 2, 1, 76)[..., JOBS] + OWN[1] * n(MODELS, 2, 1, 228) + 5 * n(1, 2, 1, 228)
    for c in truth:
        low, high = p.interval(y, JOBS, c)
        found[c].append(p.between(y, JOBS, c)[0, 1])
        held[c].append(low[0, 1] <= truth[c] <= high[0, 1])
print(json.dumps({"kind": kind, "studies": studies, "seconds": round(time.time() - began)} | {str(c): {"truth": round(float(truth[c]), 2), "mean": round(float(np.mean(found[c])), 2), "holds": round(float(np.mean(held[c])), 3)} for c in truth}))
