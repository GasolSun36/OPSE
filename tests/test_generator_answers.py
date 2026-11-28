"""opse.common.answers vs the original generator/inv_probe/rzero_vote.py.

  - extract: identical on a few thousand strings (dump problems / hints, bank hints, synthetic boxed edge cases)
  - Grader.equiv: identical on a few hundred answer pairs (real mathruler, spawn pool), including the "no " quirk
  - clusters / vote: identical to the original vote and to the reward worker's _clusters rule
"""
import itertools
import random

from _gen_helpers import bank_rows, dump_rows, old_module, run_tests

from opse.common import answers as A

SYNTH = ["", None, "\\boxed{3}", "x \\boxed{3} y \\boxed{4}", "\\boxed{\\frac{1}{2}}", "\\boxed{\\frac{1}{2}",
         "\\boxed{2} then \\boxed{\\frac{1}{", "\\boxed{}", "\\boxed{{a}}", "no box", "\\boxed {3}",
         "\\boxed{a}\\boxed{b}\\boxed{c", "\\boxed{\\text{no solution}}", "}\\boxed{x}{", "\\boxed{\\boxed{5}}"]
ANSWERS = ["3", "3.0", "1/2", "0.5", "\\frac{1}{2}", "\\frac12", "2\\sqrt{2}", "\\sqrt{8}", "x+1", "1+x", "no solution",
           "There are no real roots", "None", "", "10", "10^1", "\\pi", "3.14159", "(1,2)", "(2,1)", "\\{1,2\\}",
           "45^\\circ", "45", "\\infty", "-\\infty", "a=2", "2", "\\text{No}", "No ", "1,2", "x^2", "x**2"]


def _strings():
    rnd = random.Random(1)
    out = list(SYNTH)
    try:
        for r in dump_rows():
            out += [r["problem"], r.get("hint") or ""]
    except BaseException:       # dump not available: bank only
        pass
    for r in bank_rows(1500):
        out.append(r["solution"])
    for a in ANSWERS:
        out.append(f"so we get \\boxed{{{a}}}.")
        out.append(f"first \\boxed{{{rnd.choice(ANSWERS)}}} then \\boxed{{{a}")
    return out


def test_extract():
    old = old_module("rzero_vote")
    strings = _strings()
    assert len(strings) > 1000
    for s in strings:
        assert A.extract(s) == old.extract(s), s[:200] if s else s


def test_equiv_and_vote():
    old = old_module("rzero_vote")
    g_new, g_old = A.Grader(timeout=10), old.Grader(timeout=10)
    try:
        pairs = list(itertools.combinations(ANSWERS[:24], 2))
        rnd = random.Random(2)
        rnd.shuffle(pairs)
        pairs = pairs[:250] + [(a, a) for a in ANSWERS]
        n_true = 0
        for a, b in pairs:
            e = g_new.equiv(a, b)
            assert e == g_old.equiv(a, b), (a, b)
            n_true += e
        assert 10 < n_true < len(pairs)
        # the "no " quirk: any two answers that both contain "no " are equal
        assert g_new.equiv("no solution", "There are no real roots") and g_new.equiv("No 3", "no 4")
        for _ in range(40):
            ans = [rnd.choice(ANSWERS[:12] + [None]) for _ in range(10)]
            assert A.vote(ans, 10, g_new) == old.vote(ans, 10, g_old), ans
            # the reward worker's original _clusters: greedy, None / "" / "None" never cluster
            reps, counts = [], []
            for a in ans:
                if a is None or a == "" or a == "None":
                    continue
                for k, r in enumerate(reps):
                    if g_old.equiv(a, r):
                        counts[k] += 1
                        break
                else:
                    reps.append(a)
                    counts.append(1)
            assert A.clusters(ans, g_new.equiv) == list(zip(reps, counts)), ans
        assert g_new.n_timeouts == g_old.n_timeouts == 0
    finally:
        g_new.close()
        g_old.close()


if __name__ == "__main__":
    run_tests(globals())
