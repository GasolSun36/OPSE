# Adapted from E2-OPSD (https://github.com/orionfei/E2-OPSD), MIT License, see licenses/E2-OPSD-MIT.txt.
"""Boxed-answer reward of veRL rollouts and validation (veRL ``reward.custom_reward_function``).

veRL loads this file by path (scripts/lib/run_verl.sh passes ``reward.custom_reward_function.path``), so it needs
$OPSE_ROOT on PYTHONPATH for the absolute import below.

The 38k evaluation reads ``acc`` from this function. In distillation training the score is computed but has no effect
on the update: the synthetic rows carry an empty ground truth, and none of the distillation losses uses the GRPO
advantages (OPSD + EOPD's advantage is the teacher-student log-prob gap).
"""

from typing import Optional

from opse.common.prompts import extract_boxed_answer, grade_boxed_answer


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: Optional[dict] = None,
    **kwargs,
) -> dict:
    """Score a completion by its final boxed answer: {"score", "acc", "formatted"} in {0, 1}."""
    del data_source, extra_info, kwargs
    predicted = extract_boxed_answer(solution_str)
    correct = grade_boxed_answer(predicted, ground_truth) if predicted is not None else False
    return {
        "score": 1.0 if correct else 0.0,
        "acc": 1.0 if correct else 0.0,
        "formatted": 1.0 if predicted is not None else 0.0,
    }
