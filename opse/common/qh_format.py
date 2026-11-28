"""The <problem>/<hint> format of the generator: system prompts, parsing, gates, and the student / teacher prompts the
reward samples under.

One module so the generator prompt (opse.generator.build_prompts), the reward worker, harvesting and the bank all
use the same text and the same gates. The generator's prompt is fixed: [system: SYS_HINT_NOANS, user: USER_HINT]
(generator_messages); its samples differ only through sampling.

Hint rule: the hint must not reveal the final answer (SYS_HINT_NOANS); hint_answer_gate rejects hints that contain
\\boxed or an answer statement ("hint_leak").

Question hygiene (GENRL_QGATE, default 1 = the hN recipe): problem_gate also rejects proof questions ("q_proof") and
multi-part questions ("q_multi"). GENRL_QGATE=0 keeps only the length / <think> checks.
"""
import os
import re

# The hN prompt is written as the original free-content prompt with its one sentence on the hint's content replaced by
# the no-answer rule (the original's construction, so that the text stays byte-identical).
_SYS_HINT_FREE = (
    "Your job has two parts.\n"
    "PART 1 - PROBLEM. Design one brand-new, non-trivial mathematical reasoning problem. It may come from any field "
    "of mathematics (algebra, geometry, number theory, combinatorics, probability, calculus, ...). Aim for a "
    "difficulty such that fewer than 30% of advanced high-school students could solve it. It must be "
    "self-contained, have a single well-defined final answer, and require several non-obvious reasoning steps "
    "that build on each other. Avoid textbook cliches and famous contest problems. The problem statement itself "
    "must not contain the answer or any solution steps.\n"
    "PART 2 - HINT. A student will attempt the problem WITHOUT seeing your hint. Separately, an expert tutor will "
    "read the problem together with your hint and then check the student's work step by step, deciding at every "
    "step what the student should have written instead. Write the hint that best equips the tutor to spot and "
    "correct the student's mistakes. You decide what it contains: for example a complete worked solution, the key "
    "idea or lemma, the traps a student is likely to fall into, intermediate results, and/or the final answer. "
    "Be precise and correct. Keep the hint under 1000 words.\n"
    "Output format (nothing before, between, or after the two blocks; no other commentary):\n"
    "<problem>\n...problem statement...\n</problem>\n<hint>\n...hint for the tutor...\n</hint>"
)
USER_HINT = "Generate one new, challenging mathematical problem and its tutor hint now."

_FREE = ("You decide what it contains: for example a complete worked solution, the key idea or lemma, the traps a "
         "student is likely to fall into, intermediate results, and/or the final answer. ")
assert _FREE in _SYS_HINT_FREE
SYS_HINT_NOANS = _SYS_HINT_FREE.replace(_FREE, (
    "You decide what it contains, for example the key idea or lemma, the plan of attack, the traps a student is "
    "likely to fall into, or intermediate results, but it must NOT reveal the final answer: do not state the final "
    "answer anywhere, do not write \\boxed{}, do not write 'the answer is' or 'final answer', and stop any worked "
    "steps before the last computation that produces the final result. "))
del _SYS_HINT_FREE

# name of the generator's train file, data/prompts/<name>.parquet (opse.generator.build_prompts)
PROMPT_FILE = "GENRL_HINT_NOANS"


def generator_messages():
    """The generator's chat messages [system, user]."""
    return [{"role": "system", "content": SYS_HINT_NOANS}, {"role": "user", "content": USER_HINT}]

_LEAK = re.compile(r"\\boxed|\bfinal\s+(?:numerical\s+)?answer\b|\banswers?\s+(?:is|are|equals|should\s+be|will\s+be|"
                   r"turns\s+out\s+to\s+be)\b|\banswer\s*[:=]", re.I)


def hint_answer_gate(h):
    """'hint_leak' if the hint contains \\boxed or an answer statement, else None."""
    return "hint_leak" if _LEAK.search(h) else None


_QH = re.compile(r"^\s*<problem>(.*?)</problem>\s*<hint>(.*?)</hint>\s*$", re.S)
Q_MIN, Q_MAX = 20, 3000          # characters


def parse_qh(text):
    """(problem, hint) or (None, None). Exactly one well-formed block of each, nothing outside them; both non-empty
    after strip()."""
    if text is None:
        return None, None
    if text.count("<problem>") != 1 or text.count("</problem>") != 1 or text.count("<hint>") != 1 \
            or text.count("</hint>") != 1:
        return None, None
    m = _QH.match(text)
    if not m:
        return None, None
    q, h = m.group(1).strip(), m.group(2).strip()
    return (q, h) if q and h else (None, None)


QGATE = os.environ.get("GENRL_QGATE", "1") == "1"
_PROOF = re.compile(r"\b(prove|proof|show that|show rigorously|demonstrate that|justify that|verify that)\b", re.I)
_PART = re.compile(r"(?:^|\s)\(?\s*(?:[a-d]|i{1,3}|iv)\s*\)\s|^\s*(?:part\s+)?(?:[a-d]|[1-4])[\).:]\s", re.I | re.M)


def content_gate(q):
    """'q_proof' / 'q_multi' / None. Proof = asks to prove/show something; multi = several asks (enumerated
    sub-parts, or more than one question mark)."""
    if _PROOF.search(q):
        return "q_proof"
    if q.count("?") >= 2 or len(_PART.findall(q)) >= 2:
        return "q_multi"
    return None


def problem_gate(q, qgate=None):
    """None if the problem passes, else the reason ('q_len', 'q_think', 'q_proof', 'q_multi'). Cheap single-text
    checks only. qgate defaults to GENRL_QGATE (on)."""
    if not (Q_MIN <= len(q) <= Q_MAX):
        return "q_len"
    if "<think>" in q or "</think>" in q:
        return "q_think"
    if QGATE if qgate is None else qgate:
        return content_gate(q)
    return None


def hint_gate(n_tok, lo=16, hi=1536):
    """'hint_len' unless lo <= (hint length in tokens) <= hi."""
    return None if lo <= n_tok <= hi else "hint_len"


# --- student / teacher prompts of the reward: the stage-4 distillation's own prompts (opse.common.prompts), so
# the generator is rewarded on exactly the contexts the distillation will train with. Student = the benchmark prompt
# (the stage-4 trainer gives syn_* rows the same prompt). Teacher = E2-OPSD's reference-solution message with the hint as the
# reference block (privileged_text_mode=solution_only: no "Correct final answer" line). Neither passes enable_thinking:
# Qwen3-4B-Instruct-2507 has no thinking mode.


def e2_student_prompt(tok, q):
    """Rendered chat prompt of the student (problem only, the benchmark prompt)."""
    from opse.common import prompts as P
    return tok.apply_chat_template([{"role": "user", "content": P.build_eval_rollout_prompt(q)}], tokenize=False,
                                   add_generation_prompt=True)


def e2_teacher_prompt(tok, q, h):
    """Rendered chat prompt of the hinted teacher (problem + hint as the reference solution)."""
    from opse.common import prompts as P
    _, msgs, _ = P.build_teacher_messages(problem=q, answer="", solution=h, mode="solution_only")
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
