"""The answers of the larger models for the second program: one file per model, with the rule for answers that could not be read written anew from the plan (entry 20): such an answer decides nothing.

prepare_paid.py X PAID_FOLDER RESULTS OUT"""
import json, pathlib, sys
x, paid, results, out = map(pathlib.Path, sys.argv[1:5])
sys.path.insert(0, str(x / "src"))
import crossing as c
job = {r["case"]: r["job"] for r in c.load()}
r = json.loads(results.read_text(encoding="utf-8"))
MIDDLE = {"rate": 5.5, "decide": 0.0}  # matters only for scoring rules that do not compare with the rival: the middle of the scale, even odds of yes and no
sets = range(1, r["contests"] // 76 + 1)
want = sum(len(rows) for n in sets for rows in c.rounds(n))
out.mkdir(parents=True, exist_ok=True)
assert not list(out.glob("*.jsonl")), "the folder must be empty"
for label in r["models"]:
    lines = [json.loads(line) for line in open(paid / f"{label}.jsonl", encoding="utf-8") if line.endswith("\n")]
    answers = {tuple(a["key"]): a["value"] for a in lines if a["key"][0] in sets}
    assert len(answers) == want, (label, len(answers), want)
    unread = sorted(k for k, v in answers.items() if v is None)
    for k in unread:
        number, case, person, order, form, wording = k
        if form == "choose":
            answers[k] = 0.0  # this order of the two people says nothing; the other order remains
        elif person != "rival":  # as good as the rival, whatever the rival got
            theirs = answers[(number, case, "rival", order, form, wording)]
            answers[k] = theirs if theirs is not None else MIDDLE[form]
    for k in unread:
        number, case, person, order, form, wording = k
        if form != "choose" and person == "rival":  # nobody beats a rival without a score and nobody loses against one
            for other in [q for q in answers if q[1] == case and q[0] == number and q[3:] == k[3:]]:
                answers[other] = MIDDLE[form]
    with open(out / f"{label}.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for k, v in answers.items():
            fh.write(json.dumps({"key": list(k), "job": job[k[1]], "value": v}) + "\n")
    print(label, len(answers), "answers,", len(unread), "without the form")
