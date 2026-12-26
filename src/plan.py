"""How many applicants and how many wordings does an audit need? Answers from a pilot, with nothing but the standard library.

usage: python src/plan.py PILOT.csv [TARGET]

PILOT.csv holds one audit of one model in one answer format: a row for every applicant (first cell: a name for the row) and a column for every wording of the question (first row:
names for the columns). A cell is the gap of this applicant under this wording in percentage points: how often the versions of one group win minus how often those of the other do.
TARGET is the typical error that you can accept, in points (1 if left out).

The typical error is the distance between the result of an audit and the average gap over all applicants and all wordings of this kind. It has two parts. Luck shrinks with the number
of applicants. The choice of the wordings shrinks only with their number. In the audits planned here every applicant gets a wording drawn at random from a list; a list of one is an
audit with one question. An estimate from few wordings is rough: with seven, the part of the wording is easily wrong by a third. What another answer format would show is no part of it.
"""
import csv
import itertools
import math
import statistics
import sys

LISTS, SIZES = (1, 3, 7, 20), (76, 152, 304, 760, 1520)


def read(path):
    """The cells as numbers: [applicant][wording]"""
    with open(path, encoding="utf-8-sig", newline="") as fh:
        rows = [row[1:] for row in csv.reader(fh) if any(cell.strip() for cell in row)][1:]
    cells = [[float(cell) for cell in row] for row in rows]
    if len(cells) < 3 or len(cells[0]) < 2 or len({len(row) for row in cells}) != 1:
        raise SystemExit("needed: at least three applicants and two wordings, and a number in every cell")
    return cells


def estimate(cells):
    """(variance of the gap between wordings, variance between applicants under one wording), both in points squared. Products of the changes of two different applicants leave out
    the luck of the draw (equation 1 of the paper); half the mean squared change between two wordings is their variance."""
    n = len(cells)
    moves = []
    for a, b in itertools.combinations(range(len(cells[0])), 2):
        change = [row[a] - row[b] for row in cells]
        moves.append((math.fsum(change) ** 2 - math.fsum(x * x for x in change)) / (n * (n - 1)))
    return max(statistics.fmean(moves) / 2, 0.0), statistics.fmean(statistics.variance(column) for column in zip(*cells))


def error(wording, luck, applicants, listed):
    """The typical error in points if every applicant gets a wording drawn from a list of this length."""
    return math.sqrt(wording / listed + (luck + wording * (1 - 1 / listed)) / applicants)


def needed(wording, luck, listed, target):
    """Applicants for this typical error, or None if no number is enough with so few wordings."""
    room = target ** 2 - wording / listed
    return math.ceil((luck + wording * (1 - 1 / listed)) / room - 1e-9) if room > 0 else None


def report(cells, target):
    wording, luck = estimate(cells)
    lines = [f"{len(cells)} applicants, {len(cells[0])} wordings. Another wording moves the gap by about {math.sqrt(2 * wording):.1f} points, luck removed.", "",
             "typical error in points", "applicants" + "".join(f"{f'list of {k}':>13s}" for k in LISTS)]
    lines += [f"{n:>10,}" + "".join(f"{error(wording, luck, n, k):13.1f}" for k in LISTS) for n in SIZES]
    enough = [needed(wording, luck, k, target) for k in LISTS]
    return "\n".join([*lines, "", f"applicants for {target:g} point{'' if target == 1 else 's'}" + "".join(f", list of {k}: {f'{n:,}' if n else 'no number is enough'}" for k, n in zip(LISTS, enough))])


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    print(report(read(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) == 3 else 1.0))
