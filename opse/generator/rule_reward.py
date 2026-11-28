"""Null rule-based reward of the generator RL (custom_reward_function.path of the trainer).

veRL always runs a rule-based reward function next to the reward model, keyed on data_source, and raises
NotImplementedError for an unknown data_source. A generated question has no ground truth to check, so this returns 0
and the whole learning signal is the reward worker's rm_scores.
"""


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    return 0.0
