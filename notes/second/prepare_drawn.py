"""Claude's answers for the second program, read anew from the raw texts (plan, entry 27); shares only the list of contests with drawn.py.
prepare_drawn.py X OUT ROUNDS"""
import collections, gzip, json, math, pathlib, re, sys
x, out, rounds = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), int(sys.argv[3])
sys.path.insert(0, str(x / "src"))
import crossing as c
cases = {r["case"]: r for r in c.load()}
out.mkdir(parents=True, exist_ok=True)
assert not list(out.glob("*.jsonl"))
for label in ("haiku-5.5", "sonnet-5.5", "opus-5"):
    said = collections.defaultdict(dict)
    for path in sorted((x / "data" / "drawn").glob(f"{label}_s[12]_d*.jsonl.gz")):  # later attempts come later
        attempt = int(re.search(r"_(\d+)\.jsonl", path.name).group(1))
        with gzip.open(path, "rt", encoding="utf-8") as lines:
            for r in map(json.loads, lines):
                if r["draw"] > rounds or r["result"] != "succeeded":
                    continue
                number, case, person, order, form, wording = r["key"]
                try:
                    (value,) = json.loads(r["text"]).values()
                except (ValueError, AttributeError):
                    value = None
                if form == "rate":
                    value = value if value in range(1, 11) else None
                elif form == "decide":
                    value = {"yes": 1, "no": 0}.get(str(value).lower())
                elif value is not None:
                    people = {p["version"]: p["profile"] for p in cases[case]["versions"]}
                    mine, theirs = value in people[person], value in cases[case]["rival"]["profile"]
                    value = int(mine) if mine != theirs else None
                said[tuple(r["key"])].setdefault(r["draw"], {})[attempt] = value
    lines, unread = [], 0
    for k, draws in said.items():
        assert len(draws) == rounds
        v = [a[max(a)] for a in draws.values()]
        unread += v.count(None)
        v = [a for a in v if a is not None]
        assert v, k
        if k[4] == "rate":
            value = sum(v) / len(v)
        else:
            yes = rounds * sum(v) / len(v)
            value = math.log((yes + .5) / (rounds - yes + .5))
        lines.append(json.dumps({"key": list(k), "job": cases[k[1]]["job"], "value": value}))
    assert len(lines) == 36176
    (out / f"{label}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(label, len(lines), "questions; without a valid answer:", unread)
