# Adapted from E2-OPSD (https://github.com/orionfei/E2-OPSD), MIT License, see licenses/E2-OPSD-MIT.txt.
"""OPSD-style math prompts (student and teacher) and the boxed-answer grader.

Every stage that renders a math prompt uses this module, so the student sees the same text during generator RL,
selection scoring, distillation training and evaluation:

* Student prompt. Benchmark rows (amc23 / aime24 / aime25 / hmmt25) and synthetic rows (data_source ``syn_*``) get
  the evaluation prompt ``"<problem>\\n\\nPlease reason step by step, and put your final answer within \\boxed{}."``;
  any other math source gets the training prompt ``"Problem: <problem>\\n\\n<instruction>"``. Training on synthetic
  rows with the evaluation prompt means the student is distilled on exactly the format it is evaluated with.
* Teacher prompt. The problem, then a privileged "reference solution" block, then the boxed-answer instruction. For
  synthetic (problem, hint) rows the block is the generator's hint alone (``privileged_text_mode=solution_only``):
  the rows have no verified answer, so there is no "Correct final answer:" line.
* Grading. ``extract_boxed_answer`` takes the last ``\\boxed{...}``; ``grade_boxed_answer`` compares simple numbers
  exactly and everything else with math_verify, falling back to a normalised string comparison.

The chat template decides thinking; the ``thinking`` arguments are accepted for API compatibility and have no effect
on the messages.
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Optional


LEGACY_DAPO_INSTRUCTION = (
    "Solve the following math problem step by step. "
    "The last line of your response should be of the form Answer: $Answer "
    '(without quotes) where $Answer is the answer to the problem.\n\n'
    'Remember to put your answer on its own line after "Answer:".'
)

BOXED_ANSWER_INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."

# Optional explicit reasoning instruction (only stripped from stored prompts by strip_legacy_math_prompt).
THINKING_BOXED_ANSWER_INSTRUCTION = (
    "Please first think step by step inside <think>...</think> tags, "
    "and then put your final answer within \\boxed{}."
)

TEACHER_TRANSITION_PROMPT = (
    "\n\nAfter reading the reference solution above, make sure you understand "
    "the reasoning behind each step.\n"
)
EVAL_DATA_SOURCES = {"amc23", "aime24", "aime25", "hmmt25"}
SYNTHETIC_DATA_SOURCE_PREFIX = "syn_"

_SIMPLE_NUMBER_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$")
_DEGREE_SUFFIX_RE = re.compile(r"(?:\^\{?\\circ\}?|\\degree|\\deg|°)$")


def is_eval_prompt_source(data_source: Optional[str]) -> bool:
    """True for the rows whose student prompt is the evaluation prompt: the benchmarks and every ``syn_*`` bank."""
    ds = str(data_source or "").lower()
    return ds in EVAL_DATA_SOURCES or ds.startswith(SYNTHETIC_DATA_SOURCE_PREFIX)


def strip_legacy_math_prompt(text: str) -> str:
    """Strip known prompt wrappers and keep only the raw problem text."""
    if text is None:
        return ""

    text = str(text).strip()
    legacy_prefix = f"{LEGACY_DAPO_INSTRUCTION}\n\n"
    if text.startswith(legacy_prefix):
        return text[len(legacy_prefix):].strip()

    train_prefix = "Problem: "
    for instruction in (BOXED_ANSWER_INSTRUCTION, THINKING_BOXED_ANSWER_INSTRUCTION):
        suffix = f"\n\n{instruction}"
        if text.startswith(train_prefix) and text.endswith(suffix):
            return text[len(train_prefix):-len(suffix)].strip()
        if text.endswith(suffix):
            return text[:-len(suffix)].strip()

    return text


def _answer_instruction(thinking: bool = False) -> str:
    return THINKING_BOXED_ANSWER_INSTRUCTION if thinking else BOXED_ANSWER_INSTRUCTION


def build_train_rollout_prompt(problem: str, thinking: bool = False) -> str:
    """Training-style student prompt: ``Problem: <problem>\\n\\n<instruction>``."""
    return f"Problem: {strip_legacy_math_prompt(problem)}\n\n{_answer_instruction(thinking)}"


def build_eval_rollout_prompt(problem: str, thinking: bool = False) -> str:
    """Benchmark-style student prompt: ``<problem>\\n\\n<instruction>``."""
    return f"{strip_legacy_math_prompt(problem)}\n\n{_answer_instruction(thinking)}"


def build_rollout_prompt(problem: str, data_source: Optional[str] = None, thinking: bool = False) -> str:
    """Student prompt text for a row of ``data_source`` (evaluation prompt for benchmarks and ``syn_*`` banks)."""
    problem = strip_legacy_math_prompt(problem)
    if is_eval_prompt_source(data_source):
        return build_eval_rollout_prompt(problem, thinking=thinking)
    return build_train_rollout_prompt(problem, thinking=thinking)


def build_rollout_messages(problem: str, data_source: Optional[str] = None, thinking: Optional[bool] = None) -> list[dict]:
    """Single-turn student chat messages. The native chat template controls thinking, so ``thinking`` is ignored."""
    del thinking
    return [{"role": "user", "content": build_rollout_prompt(problem, data_source=data_source)}]


def normalize_privileged_text_mode(mode: str) -> str:
    """Canonical name of the teacher's reference-block mode.

    solution_answer (aliases solution+answer, solution_and_answer): reference solution + "Correct final answer:" line
    answer_only     (alias answer):                                 only the "Correct final answer:" line
    solution_only   (aliases hint, hint_only, solution):            the reference text alone; used for synthetic
                                                                    (problem, hint) rows, which have no verified answer
    """
    normalized = str(mode or "solution_answer").strip().lower().replace("-", "_")
    if normalized in {"solution+answer", "solution_and_answer"}:
        normalized = "solution_answer"
    if normalized in {"answer", "answer_only"}:
        normalized = "answer_only"
    if normalized in {"hint", "hint_only", "solution"}:
        normalized = "solution_only"
    if normalized not in {"solution_answer", "answer_only", "solution_only"}:
        raise ValueError(
            f"Unsupported privileged_text_mode={mode!r}. "
            "Supported values: solution_answer (alias: solution+answer), answer_only, solution_only (alias: hint)."
        )
    return normalized


def build_teacher_privileged_text(answer: str, solution: str, mode: str) -> tuple[str, str]:
    """Body of the teacher's reference block and the normalised mode."""
    mode = normalize_privileged_text_mode(mode)
    answer = str(answer).strip()
    solution = str(solution or "").strip()
    if mode == "solution_answer":
        if not solution:
            raise ValueError("privileged_text_mode=solution_answer requires a non-empty GT solution")
        return f"{solution}\n\nCorrect final answer: {answer}", mode
    if mode == "solution_only":
        if not solution:
            raise ValueError("privileged_text_mode=solution_only requires a non-empty solution / hint")
        return solution, mode
    return f"Correct final answer: {answer}", mode


def build_teacher_messages(
    problem: str, answer: str, solution: str, mode: str,
    transition_prompt: Optional[str] = None,
    framing_prompt: Optional[str] = None,
    thinking: bool = False,
) -> tuple[str, list[dict], str]:
    """Teacher chat messages: problem, reference block, boxed-answer instruction.

    Returns (privileged_text, messages, effective_mode).
    """
    if framing_prompt is None:
        framing_prompt = "Here is a reference solution to this problem:"
    if transition_prompt is None:
        transition_prompt = TEACHER_TRANSITION_PROMPT
    problem = strip_legacy_math_prompt(problem)
    privileged_text, effective_mode = build_teacher_privileged_text(answer=answer, solution=solution, mode=mode)
    del thinking
    user_content = (
        f"Problem: {problem}\n\n"
        f"{framing_prompt}\n"
        "=== Reference Solution Begin ===\n"
        f"{privileged_text}\n"
        "=== Reference Solution End ==="
        f"{transition_prompt}\n"
        f"{BOXED_ANSWER_INSTRUCTION}"
    )
    messages = [{"role": "user", "content": user_content}]
    return privileged_text, messages, effective_mode


def extract_boxed_answer(text: str) -> Optional[str]:
    """Content of the last ``\\boxed{...}`` (brace-matched, as in the official OPSD grader), or None."""
    if text is None:
        return None

    idx = text.rfind("\\boxed")
    if idx < 0:
        return None

    i = idx
    num_left_braces = 0
    right_brace_idx = None
    while i < len(text):
        if text[i] == "{":
            num_left_braces += 1
        if text[i] == "}":
            num_left_braces -= 1
            if num_left_braces == 0:
                right_brace_idx = i
                break
        i += 1

    if right_brace_idx is None:
        return None

    boxed_str = text[idx : right_brace_idx + 1]
    if boxed_str.startswith("\\boxed{") and boxed_str.endswith("}"):
        return boxed_str[7:-1].strip()
    return None


def _normalize_fallback_string(text: str) -> str:
    return str(text).replace("$", "").replace(" ", "").lower().strip()


def _strip_answer_wrappers(text: str) -> str:
    text = str(text).strip()
    boxed = extract_boxed_answer(text)
    if boxed is not None:
        text = boxed
    text = text.strip().strip("$").strip()
    if text.startswith(r"\(") and text.endswith(r"\)"):
        text = text[2:-2].strip()
    if text.startswith(r"\[") and text.endswith(r"\]"):
        text = text[2:-2].strip()
    return text.replace(r"\left", "").replace(r"\right", "").strip()


def _canonical_simple_number(text: str) -> Optional[Decimal]:
    text = _strip_answer_wrappers(text)
    text = _DEGREE_SUFFIX_RE.sub("", text.replace(" ", "").replace(",", "").replace("−", "-"))
    if not _SIMPLE_NUMBER_RE.fullmatch(text):
        return None
    try:
        return Decimal(text)
    except InvalidOperation:
        return None


def _simple_numeric_answers_match(predicted: str, ground_truth: str) -> Optional[bool]:
    pred_number = _canonical_simple_number(predicted)
    gt_number = _canonical_simple_number(ground_truth)
    if pred_number is None or gt_number is None:
        return None
    return pred_number == gt_number


def grade_boxed_answer(predicted: Optional[str], ground_truth: str) -> bool:
    """Grade a boxed answer: exact for simple numbers, else math_verify (5 s timeout), else normalised strings."""
    if predicted is None:
        return False

    numeric_match = _simple_numeric_answers_match(predicted, ground_truth)
    if numeric_match is not None:
        return numeric_match

    try:
        from math_verify import parse, verify
    except ImportError as exc:
        raise ModuleNotFoundError(
            "math_verify is required for OPSD-aligned grading. Install `math-verify` in the training env."
        ) from exc

    try:
        pred_text = predicted if "$" in predicted else f"${predicted}$"
        gt_text = ground_truth if "$" in str(ground_truth) else f"${ground_truth}$"
        pred_parsed = parse(pred_text, fallback_mode="no_fallback")
        gt_parsed = parse(gt_text, fallback_mode="no_fallback")
        return bool(verify(gt_parsed, pred_parsed, timeout_seconds=5))
    except Exception:
        return _normalize_fallback_string(predicted) == _normalize_fallback_string(ground_truth)
