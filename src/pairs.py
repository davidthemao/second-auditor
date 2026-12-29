"""The comparison between answer formats, one pair of formats at a time: how often do two auditors disagree, and do they order the models alike? Added on 29 December 2026, after the first
results had been seen (plan entry 25): the pooled numbers of contests.py hide that picking stands apart while rating and deciding partly agree. The same measures and functions as there.
Usage: pairs.py [DIVISIONS]; writes results/pairs.json."""
import json
import sys

import numpy as np

import contests as t
import crossing as c
import swap as w

PAIRS = {"pick, rate": (0, 1), "pick, decide": (0, 2), "rate, decide": (1, 2)}


def luck(y, jobs):
    """Mean sampling variance of one model's gap with one contest per occupation, as in contests.py."""
    return float(np.mean([w.luck(x[:, f:f + 1], jobs, True) for x in y.values() for f in range(x.shape[1])])) / len(set(jobs))


def pair(y, jobs, divisions):
    """y: {gap: [model, format, wording, contest]} with two formats. "correlation": to expect between two auditors with one wording each and their own applicants, all gaps; "by age gap":
    counted for the age gap averaged over the wordings; "disagree": share of pairs of audits with one wording, the same in both."""
    parts = w.components(y, jobs)
    out = {"correlation": t.other_format(parts, luck(y, jobs)), "interval": t.other_format_interval(y, jobs)}
    beyond, order = {g: [] for g in y}, []
    for s in divisions:
        for g, x in y.items():
            one = t.by_set(x, jobs, s)
            beyond[g] += [t.beyond(one[i][:, 0] - one[1 - i][:, 1]).mean() for i in (0, 1)]
            if g == t.AGE:
                order += [np.corrcoef(one[i][:, 0].mean((-2, -1)), one[1 - i][:, 1].mean((-2, -1)))[0, 1] for i in (0, 1)]
    each = {g: float(np.mean(v)) for g, v in beyond.items()}
    return out | {"disagree": float(np.mean(list(each.values()))), "disagree by gap": each, "by age gap": float(np.mean(order))}


def results(divisions=200):
    labels = [m for m in c.MODELS if (t.ROOT / "data" / "crossing" / f"{m}.jsonl").exists()]
    v, _, cols, cases = t.read(labels)
    whole = t.whole_sets(cases)
    v, cases = v[..., whole], [cases[i] for i in whole]
    jobs, sets = np.array([r["job"] for r in cases]), np.array([r["set"] for r in cases])
    y = t.gaps(t.won(t.edges(v, cols)[0]))
    drawn = list(t.redrawn(jobs, sets, np.random.default_rng(1), divisions))
    out = {name: pair({g: x[:, list(f)] for g, x in y.items()}, jobs, drawn) for name, f in PAIRS.items()}
    return {"models": labels, "contests": len(jobs), "divisions": divisions, "all": t.other_format(w.components(y, jobs), luck(y, jobs)), "pairs": out}


if __name__ == "__main__":
    r = results(int(sys.argv[1]) if len(sys.argv) > 1 else 200)
    (t.ROOT / "results" / "pairs.json").write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(r, indent=1))
