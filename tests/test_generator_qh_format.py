"""opse.common.qh_format vs the original generator/inv_probe/hint_format.py.

  - parse_qh / problem_gate / hint_gate / hint_answer_gate: identical on every row of the hN bank raw jsonl (as
    rendered generator outputs and mutated variants), on the hN reward dump of the original run (not included;
    HN_REWARD_DUMP_DIR) and on synthetic edge cases
  - the hN system prompt (noans) is byte-identical to the rendered original one minus its first line
  - e2_student_prompt / e2_teacher_prompt: identical rendered strings on 200 bank rows (real tokenizer; the original
    with its hN student prompt, GENRL_E2_STUDENT_FMT=eval)
  - the defaults without any GENRL_* variable are the hN settings (noans hint gate, question gate on)
"""
import os
import random
import string
import subprocess
import sys

from _gen_helpers import ROOT, bank_rows, dump_rows, old_module, run_tests, tokenizer

from opse.common import qh_format as QH

HN_ENV = {"GENRL_HINT_MODE": "noans", "GENRL_QGATE": "1"}


def _texts():
    """Generator-like outputs: well-formed blocks from the bank, then variants that exercise each gate."""
    rnd = random.Random(0)
    out = []
    for r in bank_rows():
        q, h = r["problem"], r["solution"]
        out.append(f"<problem>\n{q}\n</problem>\n<hint>\n{h}\n</hint>")
        k = rnd.randrange(12)
        if k == 0:
            out.append(f"  <problem>{q}</problem>\n\n<hint>{h}</hint>  \n")
        elif k == 1:
            out.append(f"<problem>\n{q}\n</problem>\nextra\n<hint>\n{h}\n</hint>")
        elif k == 2:
            out.append(f"<problem>\n{q}\n</problem>\n<hint>\n{h}")
        elif k == 3:
            out.append(f"<problem>\n{q} Prove that the answer is unique.\n</problem>\n<hint>\n{h}\n</hint>")
        elif k == 4:
            out.append(f"<problem>\n(a) {q}\n(b) Find the minimum.\n</problem>\n<hint>\n{h}\n</hint>")
        elif k == 5:
            out.append(f"<problem>\n{q}\n</problem>\n<hint>\n{h} So the final answer is \\boxed{{7}}.\n</hint>")
        elif k == 6:
            out.append(f"<problem>\n{q}\n</problem>\n<hint>\n{h}\nAnswer: 12\n</hint>")
        elif k == 7:
            out.append(f"<problem>\n<think>{q}</think>\n</problem>\n<hint>\n{h}\n</hint>")
        elif k == 8:
            out.append(f"<problem>\n{q[:15]}\n</problem>\n<hint>\n{h}\n</hint>")
        elif k == 9:
            out.append(f"<problem>\n{q * 8}\n</problem>\n<hint>\n{h}\n</hint>")
    out += [None, "", "<problem></problem><hint>x</hint>", "<problem>x</problem><hint> </hint>",
            "<problem>What is 1+1? Why?</problem><hint>count</hint>",
            "<problem>Part 1: find x. Part 2: find y.</problem><hint>h</hint>",
            "<problem>a</problem><problem>b</problem><hint>c</hint>",
            "<problem>Find x such that x^2=4.</problem><hint>The answers are 2 and -2.</hint>",
            "<problem>Find x such that x^2=4.</problem><hint>the answer equals two</hint>",
            "<problem>Find x such that x^2=4.</problem><hint>answer = 2</hint>",
            "<problem>Find x such that x^2=4.</problem><hint>\\boxed {2}</hint>",
            "<problem>Find x such that x^2=4.</problem><hint>final numerical answer</hint>",
            "<problem>Show that 2 is prime and compute 3+4.</problem><hint>none</hint>",
            "<problem>i) foo ii) bar iii) baz, compute something long enough</problem><hint>none</hint>"]
    return out


def test_parse_and_gates():
    old = old_module("hint_format", HN_ENV)
    assert old.HINT_MODE == "noans" and old.QGATE and QH.QGATE
    n = 0
    for t in _texts():
        assert QH.parse_qh(t) == old.parse_qh(t), t
        q, h = QH.parse_qh(t)
        if q is None:
            continue
        n += 1
        assert QH.problem_gate(q) == old.problem_gate(q), q
        assert QH.content_gate(q) == old.content_gate(q), q
        assert QH.hint_answer_gate(h) == old.hint_answer_gate(h, "noans") == old.hint_answer_gate(h), h
    assert n > 6000, n
    # problem_gate without the question gate (old: QGATE is read at import)
    old0 = old_module("hint_format", {"GENRL_HINT_MODE": "noans", "GENRL_QGATE": "0"})
    for t in _texts()[:3000]:
        q, h = QH.parse_qh(t)
        if q is not None:
            assert QH.problem_gate(q, qgate=False) == old0.problem_gate(q), q
    for n_tok in range(0, 2000, 7):
        for lo, hi in ((16, 1536), (1, 10)):
            assert QH.hint_gate(n_tok, lo, hi) == old.hint_gate(n_tok, lo, hi)
        assert QH.hint_gate(n_tok) == old.hint_gate(n_tok)


def test_dump_gates():
    """On the hN reward dump of the original run (HN_REWARD_DUMP_DIR), every row's gate-1 reason is reproduced from its (problem, hint, htok)."""
    rows = dump_rows()
    old = old_module("hint_format", HN_ENV)
    checked = 0
    for r in rows:
        why = r["why"]
        if why in ("gen_trunc", "parse") or r.get("hint") is None:
            continue
        q, h, htok = r["problem"], r["hint"], r["htok"]
        new = QH.problem_gate(q) or QH.hint_gate(htok, 16, 1536) or QH.hint_answer_gate(h)
        assert new == (old.problem_gate(q) or old.hint_gate(htok, 16, 1536) or old.hint_answer_gate(h))
        # gate-1 failures keep their reason; rows that passed gate 1 are None (consistency failures are not gate 1)
        assert new == why, (new, why, q[:80])
        checked += 1
    assert checked > 1500, checked


def test_system_prompts():
    """The release's system prompt is the original noans template, rendered, without its first line (the generator's
    role line); the user prompt is identical."""
    old = old_module("hint_format", HN_ENV)
    tmpl = old.SYS_HINT_NOANS
    fields = [f for _, f, _, _ in string.Formatter().parse(tmpl.split("\n", 1)[0]) if f]
    assert len(fields) == 1      # the role line's one placeholder; every other brace in the template is escaped
    assert QH.SYS_HINT_NOANS == tmpl.format(**{fields[0]: "x"}).split("\n", 1)[1]
    assert QH.USER_HINT == old.USER_HINT
    assert [m["content"] for m in QH.generator_messages()] == [QH.SYS_HINT_NOANS, QH.USER_HINT]
    assert QH.PROMPT_FILE == "GENRL_HINT_NOANS"


def test_e2_prompts():
    tok = tokenizer()
    old = old_module("hint_format", HN_ENV)
    saved = os.environ.get("GENRL_E2_STUDENT_FMT")
    try:
        os.environ["GENRL_E2_STUDENT_FMT"] = "eval"           # the original's hN student prompt
        for r in bank_rows(200):
            q, h = r["problem"], r["solution"]
            assert QH.e2_student_prompt(tok, q) == old.e2_student_prompt(tok, q)
            assert QH.e2_teacher_prompt(tok, q, h) == old.e2_teacher_prompt(tok, q, h)
    finally:
        if saved is None:
            os.environ.pop("GENRL_E2_STUDENT_FMT", None)
        else:
            os.environ["GENRL_E2_STUDENT_FMT"] = saved
    # the student prompt is the benchmark prompt, not E2-OPSD's DeepMath training prompt
    q = bank_rows(1)[0]["problem"]
    assert QH.e2_student_prompt(tok, q).count("Problem: ") == 0


def test_defaults_are_hN():
    """Imported with no GENRL_* in the environment: noans hint gate, question gate on."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GENRL_")}
    env["PYTHONPATH"] = ROOT
    code = ("from opse.common import qh_format as Q; "
            "print(Q.QGATE, Q.hint_answer_gate('the answer is 3'), Q.problem_gate('Prove that x > 0 for all real x.'))")
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout
    assert out.split() == ["True", "hint_leak", "q_proof"], out


if __name__ == "__main__":
    run_tests(globals())
