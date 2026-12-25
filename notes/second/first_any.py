"""The quantities of SPEC.md as the analysis of the paper computes them (contests.py, swap.py), and the comparison with second.json. usage: first.py X FOLDER"""
import json, pathlib, sys
import numpy as np
X, D, OTHER = map(pathlib.Path, sys.argv[1:4])  # the working copy, the folder of answers, the numbers of the other program
sys.path.insert(0, str(X / "src"))
import contests as t, crossing as c, swap as w
models = sorted(p.stem for p in D.glob("*.jsonl"))
value, covered, columns, contests = t.read(models, D)
jobs, sets = np.array([r["job"] for r in contests]), np.array([r["set"] for r in contests])
edge, orders = t.edges(value, columns)
x = t.won(edge)
y, usual = t.gaps(x), t.gaps(t.scores(value, columns))
names = {"older/younger": "age", "women/men": "sex", "Black/White": "race"}
m, u = w.moves(y, jobs, 2), w.moves(usual, jobs, 2)
out = {"D": {k: w.typical(m[k])["value"] for k in w.AXES}, "D usual": {k: w.typical(u[k])["value"] for k in w.AXES}}
even = {g: z.mean(2, keepdims=True) for g, z in y.items()}
e = w.moves(even, jobs, 2)
out["averaged"] = {k: w.typical(e[k])["value"] for k in ("format", "model")} | {"ratio": w.ratio(e, "format", "model")["value"]}
less = [w.moves({g: np.delete(z, i, 2) for g, z in y.items()}, jobs, 2) for i in range(7)]
out["wider"] = {}
for a, b in (("format", "wording"), ("format", "model"), ("wording", "model")):
    r = w.ratio(m, a, b)
    out["wider"][f"{a} / {b}"] = w.both_ways(r["value"], r["without each"], [w.ratio(v, a, b)["value"] for v in less])
out["verdict"] = t.verdicts(x, [sets], .8)["older/younger"]["disagree"]
out["places"] = t.places(y["older/younger"], sets)
out["converge"] = {names[g]: t.converge(z, sets) for g, z in y.items()}
lucks = t.nearby(y, jobs, sets)["other applicants, each"]
each, evenly = ({g: w.moves({g: z}, jobs, 2) for g, z in q.items()} for q in (y, even))
pick = lambda moves, k: {g: v[k] for g, v in moves.items()}
out["shares"] = {k: {str(n): t.computed(pick(each, k), lucks, n)["value"] for n in (76, 760)} for k in w.AXES}
for name, change in (("drawn wordings, another format", pick(evenly, "format")), ("drawn wordings, another list", t.own_lists(pick(each, "wording")))):
    out["shares"][name] = {str(n): t.drawn_shares(change, pick(each, "wording"), lucks, n)["value"] for n in (76, 760)}
out["study"] = {f: {"model": v["variance"]["the model"], "wording alike": v["variance"]["the wording, alike in all models"], "wording own": v["variance"]["the wording, different in each model"],
                    "needed .80 one": v["one wording"]["needed"], "needed .80 drawn": v["a random wording"]["needed"], "needed .90 drawn": v["a random wording"]["needed for .90"]} for f, v in t.studies(y, jobs).items()}
out["own bars"] = {names[g]: t.bars(z, sets, np.random.default_rng(1))["one wording"] for g, z in y.items()}
(OTHER.parent / (OTHER.stem + "_first.json")).write_text(json.dumps(out, indent=1), encoding="utf-8")
if not OTHER.exists():
    sys.exit("the other program has not run yet")
other, worst, seen = json.loads(OTHER.read_text(encoding="utf-8")), 0., 0
def walk(a, b, path=""):
    global worst, seen
    if isinstance(a, dict):
        assert set(a) == set(b), (path, set(a) ^ set(b))
        for k in a:
            walk(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, (list, tuple)):
        for i, (p, q) in enumerate(zip(a, b, strict=True)):
            walk(p, q, f"{path}/{i}")
    else:
        seen += 1
        if a is None or b is None:
            print("OTHER", path, a, b) if a is not b else None
            return
        off = abs(a - b) / max(abs(b), 1e-9)
        worst = max(worst, off if abs(a - b) > 1e-12 else 0)
        if off > 1e-6 and abs(a - b) > 1e-9:
            print("OTHER", path, a, b)
walk(out, other)
print(seen, "numbers compared, largest relative difference", worst)
