"""MADE-UP answers of any number of models in the format of crossing.py, with effects of the model, the format and the wording, for a check by a second program. usage: make_any.py X OUT MODELS SETS"""
import json, pathlib, sys
import numpy as np
X, OUT = map(pathlib.Path, sys.argv[1:3])
MANY, SETS = map(int, sys.argv[3:5])
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(X / "src"))
import bone, crossing as c
rng = np.random.default_rng(1225)
models, kinds = [f"m{i}" for i in range(1, MANY + 1)], ("old", "female", "black")
draw = lambda sd, *keys: {k: rng.normal(0, sd) for k in keys}
g = kinds
base = {"old": -.35, "female": .12, "black": .05}
one = {(m, k): rng.normal(0, .20) for m in models for k in g}
two = {(f, k): rng.normal(0, .15) for f in c.FORMATS for k in g}
three = {(q, k): rng.normal(0, .08) for q in c.WORDINGS for k in g}
four = {(m, f, k): rng.normal(0, .18) for m in models for f in c.FORMATS for k in g}
five = {(m, f, q, k): rng.normal(0, .15) for m in models for f in c.FORMATS for q in c.WORDINGS for k in g}
strength = {}
for m in models:
    place, steep = rng.normal(0, 2), rng.uniform(1, 3)
    with open(OUT / f"{m}.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for number in range(1, SETS + 1):
            for (case, who, order, form, q), r, person in c.questions(number):
                a, b = strength.setdefault(case, rng.normal(0, .7, 2))
                worth = b if who == "rival" else a + sum((base[k] + one[m, k] + two[form, k] + three[q, k] + four[m, form, k] + five[m, form, q, k]) * (k in who.split("_")) for k in g) \
                    + .3 * np.random.default_rng([case, bone.GROUPS.index(who), c.WORDINGS.index(q)]).normal()
                x = steep * (worth - b) + place * {"first": 1, "second": -1}[order] if form == "choose" else 5.5 + 4.4 * np.tanh(worth) if form == "rate" else steep * worth - .5
                fh.write(json.dumps({"key": [number, case, who, order, form, q], "job": r["job"], "value": round(float(x), 6), "covered": 1.}) + "\n")
print({p.name: sum(1 for _ in open(p, encoding="utf-8")) for p in OUT.glob("*.jsonl")})
