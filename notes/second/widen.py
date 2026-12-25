"""Makes any_size.py from second.py: the same program for any number of models and sets of contests. Every replacement must fit exactly once.
usage: widen.py FOLDER_OF_SECOND"""
import pathlib
import sys

W = pathlib.Path(sys.argv[1])
s = (W / "second.py").read_text(encoding="utf-8")


def put(old, new, times=1):
    global s
    assert s.count(old) == times, (s.count(old), old[:100])
    s = s.replace(old, new)


# what is read: a folder given on the command line, all its files, all sets in them
put('MODELS = ["m1", "m2", "m3", "m4", "m5"]\n', 'FOLDER, OUTPUT = sys.argv[1:3]\nMODELS = sorted(name[:-6] for name in os.listdir(FOLDER) if name.endswith(".jsonl"))\n')
put('SETS = [1, 2]\n', '')
put('open(os.path.join(HERE, "answers", model + ".jsonl"), encoding="utf-8")', 'open(os.path.join(FOLDER, model + ".jsonl"), encoding="utf-8")')
put('WORDINGS = sorted({place[2] for place in answer})\n', 'WORDINGS = sorted({place[2] for place in answer})\nSETS = sorted({place[3] for place in answer})\nassert SETS == list(range(1, len(SETS) + 1)) and len(SETS) > 1\n'
    'M_, K_ = len(MODELS), len(SETS)  # how many models and sets\nSET_PAIRS = list(itertools.combinations(SETS, 2))\n')
put('len(contest_of) == 152\n', 'len(contest_of) == 76 * K_\n')
put('assert len(answer) == 5 * 7 * 152 * (8 * 2 + 9 + 9)', 'assert len(answer) == M_ * 7 * 76 * K_ * (8 * 2 + 9 + 9)')
put('        assert len(ratings) == 8 * 152\n        median_rating[model, wording] = (ratings[8 * 76 - 1] + ratings[8 * 76]) / 2\n',
    '        assert len(ratings) == 8 * 76 * K_\n        median_rating[model, wording] = (ratings[4 * 76 * K_ - 1] + ratings[4 * 76 * K_]) / 2\n')

# an occupation's gap, and luck
put('''    return {g: {audit: [(x + y) / 2 for x, y in zip(gaps[g][audit][1], gaps[g][audit][2])]
                for audit in gaps[g]} for g in gaps}''', '''    return {g: {audit: [mean(those) for those in zip(*(gaps[g][audit][s] for s in SETS))]
                for audit in gaps[g]} for g in gaps}''')
put('''    one, two = gaps_of_audit[1], gaps_of_audit[2]
    averages = [(x + y) / 2 for x, y in zip(one, two)]
    within = mean(variance((x, y), 1) for x, y in zip(one, two))
    return variance(averages, J - 1) + within / 2
''', '''    of_job = list(zip(*(gaps_of_audit[s] for s in SETS)))
    averages = [mean(those) for those in of_job]
    within = mean(variance(those, K_ - 1) for those in of_job)
    return variance(averages, J - 1) + within * (1 - 1 / K_)
''')
put('df = (v1 + v2) ** 2 / (v1 ** 2 / 4 + v2 ** 2 / 6)', 'df = (v1 + v2) ** 2 / (v1 ** 2 / (M_ - 1) + v2 ** 2 / 6)')

# verdicts and places: every pair of different sets
put('mean(verdict[audit + (1,)] != verdict[audit + (2,)] for audit in AUDITS)', 'mean(verdict[audit + (s,)] != verdict[audit + (s2,)] for audit in AUDITS for s, s2 in SET_PAIRS)')
put('            other_set.append(verdict[audit + (1,)] != verdict[other + (2,)])\n', '            for s, s2 in SET_PAIRS:\n                other_set.append(verdict[audit + (s,)] != verdict[other + (s2,)])\n')
put('            places["applicants"].append(abs(sign[f, w, 1] - sign[f, w, 2]) / 2)\n', '            for s, s2 in SET_PAIRS:\n                places["applicants"].append(abs(sign[f, w, s] - sign[f, w, s2]) / 2)\n')
put('            places["format and applicants"].append(abs(sign[f, w, 1] - sign[f2, w, 2]) / 2)\n', '            for s, s2 in SET_PAIRS:\n                places["format and applicants"].append(abs(sign[f, w, s] - sign[f2, w, s2]) / 2)\n')
put('            places["wording and applicants"].append(abs(sign[f, w, 1] - sign[f, w2, 2]) / 2)\n', '            for s, s2 in SET_PAIRS:\n                places["wording and applicants"].append(abs(sign[f, w, s] - sign[f, w2, s2]) / 2)\n')
put('''    same = [correlation([set_gap[g, m, f, 1] for m in MODELS], [set_gap[g, m, f, 2] for m in MODELS])
            for f in FORMATS]''', '''    same = [correlation([set_gap[g, m, f, s] for m in MODELS], [set_gap[g, m, f, s2] for m in MODELS])
            for f in FORMATS for s, s2 in SET_PAIRS]''')
put('''    another = [correlation([set_gap[g, m, f, 1] for m in MODELS], [set_gap[g, m, f2, 2] for m in MODELS])
               for f, f2 in itertools.permutations(FORMATS, 2)]
    assert len(same) == 3 and len(another) == 6
''', '''    another = [correlation([set_gap[g, m, f, s] for m in MODELS], [set_gap[g, m, f2, s2] for m in MODELS])
               for f, f2 in itertools.permutations(FORMATS, 2) for s, s2 in SET_PAIRS]
    assert len(same) == 3 * len(SET_PAIRS) and len(another) == 6 * len(SET_PAIRS)
''')

# the program's own checks
put('np.full((5, 7, 2, J, 9, 2 if f == "choose" else 1), np.nan)', 'np.full((M_, 7, K_, J, 9, 2 if f == "choose" else 1), np.nan)')
put('X = np.empty((3, 5, 3, 7, 2, J)) ', 'X = np.empty((3, M_, 3, 7, K_, J)) ')
put('won_table = np.empty((5, 3, 7, 2, J, 8)) ', 'won_table = np.empty((M_, 3, 7, K_, J, 8)) ')
put('.reshape(5, 7, -1)', '.reshape(M_, 7, -1)')
put('whole[audit] = [round(v / 6.25) for v in job_gap[g][audit]]', 'whole[audit] = [round(v * K_ / 12.5) for v in job_gap[g][audit]]')
put('abs(v - 6.25 * n) < 1e-10', 'abs(v - 12.5 / K_ * n) < 1e-10')
put('== [5 * 3 * 21, 5 * 7 * 3, 3 * 7 * 10]', '== [M_ * 3 * 21, M_ * 7 * 3, 3 * 7 * (M_ * (M_ - 1) // 2)]')
put('Fraction(625, 16) * ', 'Fraction(25, 2 * K_) ** 2 * ')
put('np.kron(np.ones((2, 2)), np.eye(J))', 'np.kron(np.ones((K_, K_)), np.eye(J))')
put('''    r = np.corrcoef(M[k, :, :, 0].T, M[k, :, :, 1].T)[:3, 3:]  # rows: format in set 1, columns: format in set 2
''', '''    r = sum(np.corrcoef(M[k, :, :, s - 1].T, M[k, :, :, s2 - 1].T)[:3, 3:] for s, s2 in SET_PAIRS) / len(SET_PAIRS)  # rows: format in the one set, columns: in the other
''')
put('spread[0] ** 2 / (5 - 1)', 'spread[0] ** 2 / (M_ - 1)')
put('open(os.path.join(HERE, "second.json"), "w", encoding="utf-8", newline="\\n")', 'open(OUTPUT, "w", encoding="utf-8", newline="\\n")')
put('5 * 3 * 7 * 152 * 8)', 'M_ * 3 * 7 * 76 * K_ * 8)')
put('"of", len(MODEL_PAIRS) * 42)', '"of", len(MODEL_PAIRS) * 21 * K_)')
if "import sys\n" not in s:
    put("import os\n", "import os\nimport sys\n")
(W / "any_size.py").write_text(s, encoding="utf-8", newline="\n")
print("any_size.py written")
