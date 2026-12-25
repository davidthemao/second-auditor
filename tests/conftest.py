"""The contests come from the published audits and are not copied into the public repository. Where `python src/crossing.py make` has not built them yet, the tests of the
analysis run on made-up contests of the same shape. The tests of the texts themselves (test_crossing.py) wait for the real ones."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import bone  # noqa: E402
import crossing as c  # noqa: E402


def person(name, title, year, version):
    return {"name": name, "profile": f" Name: {name}\n Title: {title}\n Degree: Bachelor's Degree, Accounting\n School: State University (Graduated: {year})\n Skills: Writing, Planning", "version": version}


def made_up():
    rows = []
    for number, jobs in ((0, 4), (1, 76), (2, 76), (3, 76), (4, 25)):
        for j in range(jobs):
            level = "Junior " if number == 4 or j % 12 == number else "Senior " if j % 3 == 0 else ""
            versions = [person(f"{g.split('_')[0]} {g.split('_')[1]} {len(rows)}", "Clerk", 1990 if g.endswith("old") else 2013, g) for g in bone.GROUPS]
            rows.append({"case": len(rows), "job": f"{11 + j}-0000", "rival": person(f"Rival {len(rows)}", "Clerk", 2002, "rival"), "set": number,
                         "vacancy": f" Employer: Office {j}\n Title: {level}Clerk\n Skills: Writing\n Salary: $50,000", "versions": versions})
    return rows


if not (c.ROOT / "data" / "crossing_cases.jsonl.gz").exists():
    c.load = made_up
