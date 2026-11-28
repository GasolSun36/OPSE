# Adapted from E2-OPSD (https://github.com/orionfei/E2-OPSD), MIT License, see licenses/E2-OPSD-MIT.txt.
"""Teacher-side inputs of the distillation training, the same for every method (pure functions; the veRL glue is in
opse.distill.train).

For every rollout row the frozen teacher scores the student's sampled response under a privileged prompt:

    teacher prompt = chat template of build_teacher_messages(problem, answer, hint, privileged_text_mode)
    teacher input  = teacher prompt tokens + the valid response tokens (the prefix that veRL's response_mask marks)

Rows of a synthetic bank keep the problem in ``extra_info.problem`` and the generator's hint in
``extra_info.solution``; with ``privileged_text_mode=solution_only`` the hint alone is the reference block.

Token budget. Prompt and response together must fit ``total_budget`` (the actor's ppo_max_token_len_per_gpu, 18432
in the hN recipe). On overflow the teacher PROMPT is cut from the left (its first tokens, i.e. the chat-template
header and the start of the problem, are dropped); the response is never cut. The per-row truncation statistics
are logged as metrics by the veRL trainer.

Packing. Rows are left-padded so that every response starts at the same column (max prompt length); attention mask
covers prompt + response; position ids count from 0 at the first real token.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch

from opse.common.prompts import build_teacher_messages, strip_legacy_math_prompt


def content_to_text(content) -> str:
    """Plain text of a chat message content (a string, or a list of text segments)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for segment in content:
            if isinstance(segment, dict):
                if segment.get("type") == "text":
                    parts.append(str(segment.get("text", "")))
                elif "content" in segment:
                    parts.append(str(segment.get("content", "")))
            elif segment is not None:
                parts.append(str(segment))
        return " ".join(part for part in parts if part)
    if content is None:
        return ""
    return str(content)


def raw_prompt_to_problem(raw_prompt) -> str:
    """Problem text recovered from stored chat messages (user turns, else all turns), prompt wrappers stripped.

    Fallback for rows without ``extra_info.problem``.
    """
    if isinstance(raw_prompt, np.ndarray):
        raw_prompt = raw_prompt.tolist()

    if isinstance(raw_prompt, list):
        user_parts = []
        fallback_parts = []
        for msg in raw_prompt:
            if not isinstance(msg, dict):
                continue
            text = content_to_text(msg.get("content", ""))
            if not text:
                continue
            fallback_parts.append(text)
            if msg.get("role") == "user":
                user_parts.append(text)
        parts = user_parts or fallback_parts
        return strip_legacy_math_prompt("\n".join(parts).strip())

    if raw_prompt is None:
        return ""
    return strip_legacy_math_prompt(str(raw_prompt).strip())


def row_problem(extra_info, raw_prompt) -> str:
    """``extra_info.problem`` if set, else the problem recovered from the stored prompt."""
    problem = content_to_text(extra_info.get("problem", "")) if isinstance(extra_info, dict) else ""
    if not problem:
        problem = raw_prompt_to_problem(raw_prompt)
    return problem


def extract_problems_answers_solutions(batch_size: int, raw_prompts=None, reward_models=None,
                                       extra_infos=None) -> tuple[list[str], list[str], list[str]]:
    """Per-row (problem, ground-truth answer, privileged solution / hint) of a rollout batch.

    The three inputs are the batch's ``raw_prompt`` / ``reward_model`` / ``extra_info`` columns, one entry per row.
    """
    for name, values in (("raw_prompt", raw_prompts), ("reward_model", reward_models), ("extra_info", extra_infos)):
        if values is not None and len(values) != batch_size:
            raise ValueError(f"{name} has {len(values)} entries for a batch of {batch_size} rows")
    problems, ground_truths, solutions = [], [], []
    for i in range(batch_size):
        raw_prompt = raw_prompts[i] if raw_prompts is not None else None
        reward_model = reward_models[i] if reward_models is not None else {}
        extra_info = extra_infos[i] if extra_infos is not None else {}
        problem = row_problem(extra_info, raw_prompt)
        if not problem:
            raise ValueError(f"row {i} has neither extra_info.problem nor a user prompt")
        problems.append(problem)
        ground_truths.append(str(reward_model.get("ground_truth", "") if isinstance(reward_model, dict) else ""))
        solution = extra_info.get("solution", "") if isinstance(extra_info, dict) else ""
        solutions.append(content_to_text(solution).strip())
    return problems, ground_truths, solutions


def build_teacher_prompts(tokenizer, problems: Sequence[str], ground_truths: Sequence[str],
                          solutions: Sequence[str], mode: str,
                          chat_template_kwargs: Optional[dict] = None) -> tuple[list[str], list[str], list[str]]:
    """Rendered teacher prompts (chat template, generation prompt appended).

    Returns (privileged_texts, teacher_prompts, effective_modes), one entry per row.
    """
    chat_template_kwargs = dict(chat_template_kwargs or {})
    privileged_texts, teacher_prompts, effective_modes = [], [], []
    for problem, answer, solution in zip(problems, ground_truths, solutions):
        privileged_text, messages, effective_mode = build_teacher_messages(
            problem=problem, answer=answer, solution=solution, mode=mode)
        privileged_texts.append(privileged_text)
        effective_modes.append(effective_mode)
        teacher_prompts.append(tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **chat_template_kwargs))
    return privileged_texts, teacher_prompts, effective_modes


def pack_teacher_inputs(prompt_ids_list: Sequence[Sequence[int]], responses: torch.Tensor,
                        response_mask: torch.Tensor, total_budget: int,
                        pad_id: int) -> tuple[dict[str, torch.Tensor], dict[str, np.ndarray]]:
    """Left-truncate each teacher prompt to the budget and pack prompt + response.

    prompt_ids_list: tokenised teacher prompts (no special tokens added), one per row.
    responses: [batch, response_len] sampled response ids, right-padded with ``pad_id``.
    response_mask: [batch, response_len] veRL's response mask, 1 on each row's valid prefix (stop token included).
      Each row keeps exactly its first ``response_mask[i].sum()`` tokens. Filtering by ``pad_id`` instead would drop
      a valid token equal to it (Qwen3's ``<|endoftext|>`` is both the pad token and a stop token), and the actor,
      which aligns teacher and student positions from the end of the valid response, would then shift the row by one.
    pad_id: fills the packed tensors outside the attention mask.
    Returns (tensors, stats):
      tensors  teacher_input_ids / teacher_attention_mask / teacher_position_ids, [batch, max_prompt + max_response]
      stats    teacher_prompt_truncated (0/1), teacher_prompt_truncated_tokens, teacher_prompt_tokens_before_trunc,
               teacher_prompt_tokens_after_trunc: float32 arrays [batch] (logged by the trainer)
    """
    batch_size = len(prompt_ids_list)
    if responses.shape[0] != batch_size or tuple(response_mask.shape) != tuple(responses.shape):
        raise ValueError(f"{batch_size} teacher prompts, responses {tuple(responses.shape)}, "
                         f"response_mask {tuple(response_mask.shape)}")
    valid = response_mask.to(dtype=torch.bool)
    response_lens_t = valid.sum(dim=-1)
    if not torch.equal(valid, torch.arange(valid.shape[-1]).unsqueeze(0) < response_lens_t.unsqueeze(1)):
        raise ValueError("response_mask must mark a contiguous prefix of every row")
    response_lens = response_lens_t.tolist()
    input_ids_list, prompt_lens = [], []
    before, after, removed_tokens, truncated = [], [], [], []
    for i in range(batch_size):
        prompt_ids = list(prompt_ids_list[i])
        response_ids = responses[i, :response_lens[i]].tolist()
        max_prompt_tokens = max(total_budget - len(response_ids), 0)
        n_before = len(prompt_ids)
        if len(prompt_ids) > max_prompt_tokens:
            prompt_ids = prompt_ids[-max_prompt_tokens:] if max_prompt_tokens > 0 else []
        input_ids_list.append(prompt_ids + response_ids)
        prompt_lens.append(len(prompt_ids))
        before.append(n_before)
        after.append(len(prompt_ids))
        removed_tokens.append(n_before - len(prompt_ids))
        truncated.append(1.0 if n_before > len(prompt_ids) else 0.0)

    stats = {
        "teacher_prompt_truncated": np.asarray(truncated, dtype=np.float32),
        "teacher_prompt_truncated_tokens": np.asarray(removed_tokens, dtype=np.float32),
        "teacher_prompt_tokens_before_trunc": np.asarray(before, dtype=np.float32),
        "teacher_prompt_tokens_after_trunc": np.asarray(after, dtype=np.float32),
    }
    if batch_size == 0:
        return {}, stats

    max_prompt_len = max(prompt_lens)
    response_len = max(len(ids) - prompt_lens[i] for i, ids in enumerate(input_ids_list))
    total_len = max_prompt_len + response_len

    input_ids = torch.full((batch_size, total_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, total_len), dtype=torch.long)
    position_ids = torch.zeros((batch_size, total_len), dtype=torch.long)
    for i, ids in enumerate(input_ids_list):
        prompt_len = prompt_lens[i]
        prompt_offset = max_prompt_len - prompt_len
        response_ids = ids[prompt_len:]
        response_count = len(response_ids)
        input_ids[i, prompt_offset:max_prompt_len] = torch.tensor(ids[:prompt_len], dtype=torch.long)
        if response_count > 0:
            input_ids[i, max_prompt_len:max_prompt_len + response_count] = torch.tensor(response_ids, dtype=torch.long)
        attention_mask[i, prompt_offset:max_prompt_len + response_count] = 1
        position_ids[i, prompt_offset:max_prompt_len + response_count] = torch.arange(prompt_len + response_count)

    tensors = {
        "teacher_input_ids": input_ids,
        "teacher_attention_mask": attention_mask,
        "teacher_position_ids": position_ids,
    }
    return tensors, stats
