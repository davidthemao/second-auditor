"""The second program on the answers of the run, against the results the paper prints.

prepare X ANSWERS OUT      writes one file per model with the answers of the sets that every model has finished, and the occupation of each contest (what any_size.py reads)
compare RESULTS OTHER      results/contests.json against the output of any_size.py

`compare` ends with an error if a number differs by more than one part in a million. The shares of changed verdicts and places, the correlations and the audits' own error bars are averages over redrawn divisions in the paper and come from
the one division of the plan in the second program; they are only printed next to each other."""
import json
import pathlib
import sys


def prepare(x, answers, out):
    sys.path.insert(0, str(x / "src"))
    import crossing as c
    job = {r["case"]: r["job"] for r in c.load()}
    want = {n: sum(len(r) for r in c.rounds(n)) for n in (1, 2, 3)}
    rows = {}
    for label in c.MODELS:
        with open(answers / f"{label}.jsonl", encoding="utf-8") as lines:
            rows[label] = [json.loads(line) for line in lines if line.endswith("\n")]
    have = {n: min(sum(r["key"][0] == n for r in v) for v in rows.values()) for n in want}
    sets = [n for n in want if have[n] == want[n]]
    assert sets and sets == list(range(1, len(sets) + 1)), have
    out.mkdir(parents=True, exist_ok=True)
    assert not list(out.glob("*.jsonl")), "the folder must be empty"
    for label, v in rows.items():
        keep = [r for r in v if r["key"][0] in sets]
        assert len({tuple(r["key"]) for r in keep}) == len(keep) == sum(want[n] for n in sets), label
        with open(out / f"{label}.jsonl", "w", encoding="utf-8", newline="\n") as fh:
            for r in keep:
                fh.write(json.dumps({"key": r["key"], "job": job[r["key"][1]], "value": r["value"]}) + "\n")
    print(len(rows), "models, sets", sets)


def compare(results, other):
    r, o = (json.loads(p.read_text(encoding="utf-8")) for p in (results, other))
    names = {"older/younger": "age", "women/men": "sex", "Black/White": "race"}
    pairs, near = {}, {}
    for k in ("wording", "format", "model"):
        pairs[f"typical change, {k}"] = r["main"]["change"][k]["value"], o["D"][k]
        pairs[f"typical change with the audits' own scores, {k}"] = r["rules"]["audits' own scoring"]["change"][k]["value"], o["D usual"][k]
    for k in ("format", "model"):
        pairs[f"wordings averaged, {k}"] = r["wordings averaged"]["change"][k]["value"], o["averaged"][k]
    pairs["wordings averaged, format / model"] = r["wordings averaged"]["ratio"]["format / model"]["value"], o["averaged"]["ratio"]
    for k, v in o["wider"].items():
        for i, end in enumerate(("lower", "upper")):
            pairs[f"wider interval, {k}, {end} end"] = r["main"]["ratio"][k]["wider"][i], v[i]
    for g, name in names.items():
        for k, v in o["converge"][name].items():
            near[f"correlation, {name}, {k}"] = r["gap"][g]["converge"][k], v
        near[f"own error bar, {name}"] = r["gap"][g]["bars"]["one wording"], o["own bars"][name]
    for k, v in o["shares"].items():
        for n, share in v.items():
            pairs[f"share beyond the error bar, {k}, {n}"] = r["computed shares"][k][n]["value"], share
    for f, v in o["study"].items():
        s = r["studies"][f]
        for a, b in (("model", "the model"), ("wording alike", "the wording, alike in all models"), ("wording own", "the wording, different in each model"), ("luck", "luck"),
                     ("luck own", "luck, different in each model")):
            pairs[f"variance, {f}, {b}"] = s["variance"][b], v[a]
        for design in ("one wording", "a random wording"):
            pairs[f"correlation of two auditors, {f}, {design}"] = s[design]["these contests"]["correlation"], v[design]
            pairs[f"correlation of two auditors, {f}, {design}, unlimited contests"] = s[design]["unlimited contests"]["correlation"], v[design + ", unlimited"]
        for a, (design, key) in {"needed .80 one": ("one wording", "needed"), "needed .80 drawn": ("a random wording", "needed"), "needed .90 drawn": ("a random wording", "needed for .90")}.items():
            pairs[f"applicants needed, {f}, {design}, {key}"] = s[design][key], v[a]
        for design in ("one wording", "a random wording"):
            for i, end in enumerate(("lower", "upper")):
                pairs[f"correlation of two auditors, {f}, {design}, {end} end"] = s[design]["these contests"]["interval"][i], v[design + ", interval"][i]
                pairs[f"applicants needed, {f}, {design}, {end} end"] = s[design]["needed, interval"][i], v[design + ", needed .80, interval"][i]
    for g, name in names.items():
        for f, v in o["study by gap"][name].items():
            pairs[f"correlation of two auditors, {f}, {name} alone"] = r["studies by gap"][g][f]["one wording"]["these contests"]["correlation"], v
    for k, v in o["different formats"].items():
        pairs[f"correlation of two auditors with different formats, {k}"] = r["auditors with different formats"][k], v
    for k, v in o["report"].items():
        for i, name in enumerate(("gap", "lower end", "upper end", "older versions win", "younger versions win")):
            pairs[f"sample report, {k}, {name}"] = r["an audit with drawn wordings"][k.split()[0]][k.split()[1]][i], v[i]
    for k, v in o["verdict"].items():
        near[f"verdict changes, {k}"] = r["verdicts"]["0.8"]["older/younger"]["disagree"][k], v
    for k, v in o["places"].items():
        near[f"places change, {k}"] = r["gap"]["older/younger"]["places"][k], v
    for k, name in (("at random", "of one at random, reported"), ("chosen", "reported"), ("elsewhere", "elsewhere")):
        near[f"size of the age gap, best wording, {k}"] = r["gap"]["older/younger"]["picked"]["the wording"][name], o["best wording"][k]
    worst, bad = 0., []
    for name, (a, b) in pairs.items():
        off = 0. if a is None and b is None else float("inf") if a is None or b is None else abs(a - b) / max(abs(b), 1e-9)
        worst = max(worst, off)
        if off > 1e-6:
            bad.append((name, a, b))
    print(f"{len(pairs)} numbers of the paper's results against the second program: {len(pairs) - len(bad)} agree, largest relative difference {worst:.1e}")
    for line in bad:
        print("OTHER", *line)
    print("averages over redrawn divisions (paper) and the one division of the plan (second program):")
    for name, (a, b) in near.items():
        print(f"  {name:45s} {a:.3f} {b:.3f}")
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    {"prepare": prepare, "compare": compare}[sys.argv[1]](*map(pathlib.Path, sys.argv[2:]))
