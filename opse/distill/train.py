# Adapted from E2-OPSD (https://github.com/orionfei/E2-OPSD), MIT License, see licenses/E2-OPSD-MIT.txt.
"""Distillation entry point (stage 4): on-policy self-distillation of the student into itself, with the frozen
initial model as a hint-conditioned teacher, on the selected synthetic (problem, hint) rows. One entry for the three
methods; the method is the policy loss (``actor_rollout_ref.actor.policy_loss.loss_mode``):

    opsd    OPSD (the default; opse.distill.opsd_loss)            E2-OPSD: src/self_distill_main.py
    e2opsd  EAD (opse.distill.ead_loss)                           E2-OPSD: src/self_distill_main.py
    eopd    OPSD + EOPD (opse.distill.eopd_loss)                  E2-OPSD: src/eopd_main.py

Normally launched through scripts/stage4_distill.sh -> scripts/lib/run_verl.sh, which builds the Hydra overrides from
configs/distill_qwen3_4b_instruct.yaml + configs/distill_methods/<method>.yaml:

    python -m opse.distill.train <Hydra overrides of veRL's ppo_trainer config>

with PYTHONPATH=$OPSE_ROOT:$VERL_DISTILL (third_party/verl_distill, the E2-OPSD veRL fork).

One training round (veRL RayPPOTrainer, legacy FSDP2 workers), the same for the three methods:
 1. Student rollout. vLLM samples ``rollout.n`` responses per row. Rows of a ``syn_*`` bank are rendered with the
    benchmark prompt (opse.common.prompts.build_rollout_messages), installed here as
    ``RLHFDataset._build_messages``.
 2. Teacher inputs (``RayPPOTrainer._compute_teacher_log_probs``, installed here). Each response is appended to
    the teacher prompt "problem + reference block = the hint" (opse.distill.teacher); the prompt is
    left-truncated to the actor token budget.
 3. Actor update (fork: dp_actor.py). The frozen teacher (the actor's shadow copy of the initial weights,
    ``teacher_mode=frozen``) runs first and picks its top-k token ids per position (k = top_k_distill: 100 for OPSD
    and EAD, 16 for EOPD); the student's log-probs are gathered at those ids; then the method's policy loss.

The reward function (opse.distill.reward) still runs, but its score enters none of the losses.

Checkpoints are the same for every method: veRL's full FSDP checkpoints (scripts/merge_watch.sh converts them, and a
run resumes from them). E2-OPSD's EOPD entry (src/eopd_main.py) instead installs a best-validation-checkpoint-only
Hugging Face export (src/hf_best_checkpoint.py); that changes only what is written to disk, not the training, and it
cannot resume, so it is not installed here.
"""

import json
import os

from omegaconf import open_dict

import verl
from verl.protocol import DataProto
from verl.trainer.main_ppo import TaskRunner
from verl.trainer.ppo.ray_trainer import RayPPOTrainer
from verl.utils.dataset.rl_dataset import RLHFDataset

from opse.common.prompts import build_rollout_messages, is_eval_prompt_source, normalize_privileged_text_mode
from opse.distill import teacher as T


# ------------------------------------------------------------------ #
# Config helpers
# ------------------------------------------------------------------ #

def _custom_cfg(config):
    """``actor_rollout_ref.rollout.custom`` (set by run_verl.sh: privileged_text_mode, teacher_enable_thinking)."""
    custom = config.actor_rollout_ref.get("rollout", {}).get("custom", None)
    return custom if custom is not None else {}


def _custom_bool(config, key, default):
    value = _custom_cfg(config).get(key, default)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def teacher_token_budget(config) -> int:
    """Teacher prompt + response budget: the actor's ppo_max_token_len_per_gpu (else max prompt + max response)."""
    budget = config.actor_rollout_ref.actor.get("ppo_max_token_len_per_gpu", None)
    if budget is not None:
        return int(budget)
    return int(config.data.max_prompt_length) + int(config.data.max_response_length)


def teacher_chat_template_kwargs(config) -> dict:
    """The student's chat-template kwargs with enable_thinking = rollout.custom.teacher_enable_thinking."""
    kwargs = dict(config.data.get("apply_chat_template_kwargs", {}))
    kwargs["enable_thinking"] = _custom_bool(config, "teacher_enable_thinking", True)
    return kwargs


def teacher_privileged_text_mode(config) -> str:
    # an unset or empty mode is solution_only (the synthetic rows have no verified answer); normalize_privileged_text_mode
    # alone would map an empty mode to E2-OPSD's solution_answer
    return normalize_privileged_text_mode(_custom_cfg(config).get("privileged_text_mode") or "solution_only")


# ------------------------------------------------------------------ #
# veRL hooks (installed by apply_patches)
# ------------------------------------------------------------------ #

_ORIGINAL_RLHF_BUILD_MESSAGES = None


def build_student_messages(self, example: dict):
    """``RLHFDataset._build_messages``: benchmark and ``syn_*`` rows get the evaluation prompt; others unchanged."""
    messages = _ORIGINAL_RLHF_BUILD_MESSAGES(self, example)
    data_source = str(example.get("data_source", "")).lower()
    if not is_eval_prompt_source(data_source):
        return messages
    problem = T.row_problem(example.get("extra_info") or {}, messages)
    return build_rollout_messages(problem, data_source=data_source)


def compute_teacher_inputs(self, batch: DataProto) -> DataProto:
    """``RayPPOTrainer._compute_teacher_log_probs``: teacher input tensors for every rollout row.

    Adds the truncation statistics to ``batch.non_tensor_batch`` (the trainer logs them) and keeps the rendered
    teacher context for the optional train-rollout dump.
    """
    batch_size = batch.batch.batch_size[0]
    nt = batch.non_tensor_batch
    problems, ground_truths, solutions = T.extract_problems_answers_solutions(
        batch_size, raw_prompts=nt.get("raw_prompt"), reward_models=nt.get("reward_model"),
        extra_infos=nt.get("extra_info"))
    privileged_texts, teacher_prompts, effective_modes = T.build_teacher_prompts(
        self.tokenizer, problems, ground_truths, solutions, teacher_privileged_text_mode(self.config),
        teacher_chat_template_kwargs(self.config))
    self._aligned_teacher_rollout_details = {
        "privileged_texts": privileged_texts, "teacher_prompts": teacher_prompts, "effective_modes": effective_modes}

    pad_id = self.tokenizer.pad_token_id or 0
    prompt_ids = [self.tokenizer.encode(prompt, add_special_tokens=False) for prompt in teacher_prompts]
    tensors, stats = T.pack_teacher_inputs(prompt_ids, batch.batch["responses"], batch.batch["response_mask"],
                                           teacher_token_budget(self.config), pad_id)
    batch.non_tensor_batch.update(stats)
    return DataProto.from_dict(tensors=tensors)


def save_train_rollout(self, batch: DataProto):
    """``RayPPOTrainer._save_train_rollout`` (trainer.save_train_rollouts=True only; off in the recipe):
    <run dir>/rollout_details/train_step_<N>.jsonl with each row's prompt, response, score, teacher prompt and
    truncation statistics, aligned with the batch order of the update."""
    log_dir = self._get_rollout_log_dir()
    os.makedirs(log_dir, exist_ok=True)
    filename = os.path.join(log_dir, f"train_step_{self.global_steps}.jsonl")

    batch_size = batch.batch.batch_size[0]
    prompts = self.tokenizer.batch_decode(batch.batch["prompts"], skip_special_tokens=True)
    responses = self.tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True)
    score_tensor = batch.batch["token_level_scores"]
    scores = (score_tensor.sum(dim=-1) if score_tensor.dim() > 1 else score_tensor).cpu().tolist()
    context = getattr(self, "_aligned_teacher_rollout_details", None) or {}
    reward_models = batch.non_tensor_batch.get("reward_model")

    def column(name):
        values = batch.non_tensor_batch.get(name)
        return [] if values is None else list(values)

    trunc, trunc_tokens = column("teacher_prompt_truncated"), column("teacher_prompt_truncated_tokens")
    before, after = column("teacher_prompt_tokens_before_trunc"), column("teacher_prompt_tokens_after_trunc")
    lines = []
    for i in range(batch_size):
        rm = reward_models[i] if reward_models is not None else {}
        entry = {"step": self.global_steps, "sample_idx": i, "prompt": prompts[i], "response": responses[i],
                 "score": scores[i],
                 "ground_truth": str(rm.get("ground_truth", "") if isinstance(rm, dict) else "")}
        for key, src in (("privileged_text", "privileged_texts"), ("teacher_prompt", "teacher_prompts"),
                         ("privileged_text_mode", "effective_modes")):
            if i < len(context.get(src, [])):
                entry[key] = context[src][i]
        if i < len(trunc):
            entry["teacher_prompt_truncated"] = bool(trunc[i])
            entry["teacher_prompt_truncated_tokens"] = int(trunc_tokens[i])
            entry["teacher_prompt_tokens_before_trunc"] = int(before[i])
            entry["teacher_prompt_tokens_after_trunc"] = int(after[i])
        lines.append(json.dumps(entry, ensure_ascii=False))
    with open(filename, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved train rollout details to {filename} ({batch_size} samples)")
    return {}


def apply_patches():
    """Install the hooks on veRL's dataset and trainer classes (idempotent).

    Must run in the process that builds the datasets and the trainer, i.e. inside the Ray TaskRunner actor.
    """
    global _ORIGINAL_RLHF_BUILD_MESSAGES
    if _ORIGINAL_RLHF_BUILD_MESSAGES is None:
        _ORIGINAL_RLHF_BUILD_MESSAGES = RLHFDataset._build_messages
    RLHFDataset._build_messages = build_student_messages
    RayPPOTrainer._compute_teacher_log_probs = compute_teacher_inputs
    RayPPOTrainer._save_train_rollout = save_train_rollout


# ------------------------------------------------------------------ #
# Entry point
# ------------------------------------------------------------------ #

# loss_mode -> method name (DISTILL_METHOD of scripts/stage4_distill.sh)
METHODS = {"opsd": "OPSD", "e2opsd": "EAD", "eopd": "OPSD + EOPD"}


def validate_config(config):
    """A distillation method of this entry (policy loss opsd / e2opsd / eopd) with the frozen initial model as
    teacher; EOPD also needs the sparse teacher top-k (full_logit_distill, top_k_distill > 0)."""
    policy = config.actor_rollout_ref.actor.policy_loss
    loss_mode = policy.get("loss_mode", "vanilla")
    if loss_mode not in METHODS:
        raise ValueError("opse.distill.train needs actor_rollout_ref.actor.policy_loss.loss_mode = "
                         f"{' | '.join(f'{k} ({v})' for k, v in METHODS.items())}, got {loss_mode!r}")
    if policy.get("teacher_mode", "fixed") != "frozen":
        raise ValueError(f"{METHODS[loss_mode]} uses the frozen initial teacher (policy_loss.teacher_mode=frozen)")
    sparse_topk = policy.get("full_logit_distill", True) and int(policy.get("top_k_distill", 0) or 0) > 0
    if loss_mode == "eopd" and not sparse_topk:
        raise ValueError("OPSD + EOPD needs the teacher's sparse top-k: policy_loss.full_logit_distill=true and "
                         "top_k_distill > 0")
    teacher_privileged_text_mode(config)   # raises on an unknown mode
    return METHODS[loss_mode]


def ensure_legacy_worker_impl(config):
    """The teacher forward and the top-k distillation exist only in the legacy actor worker path."""
    if config.trainer.get("use_legacy_worker_impl", "auto") == "disable":
        with open_dict(config):
            config.trainer.use_legacy_worker_impl = "enable"
        print("[opse.distill] Overriding trainer.use_legacy_worker_impl=disable -> enable (teacher forward and "
              "top-k distillation are implemented only in the legacy actor worker).")
    return config


class DistillTaskRunner(TaskRunner):
    """veRL TaskRunner that installs the distillation hooks inside the Ray actor before building the trainer."""

    def run(self, config):
        from opse.distill.train import apply_patches as _apply, validate_config as _validate

        _validate(config)
        _apply()
        return super().run(config)


def veRL_config_dir() -> str:
    """veRL's Hydra config directory of the fork on PYTHONPATH."""
    return os.path.join(os.path.dirname(os.path.abspath(verl.__file__)), "trainer", "config")


def main():
    import hydra
    import ray
    from verl.trainer.main_ppo import migrate_legacy_reward_impl, run_ppo
    from verl.utils.device import auto_set_device

    @hydra.main(config_path=veRL_config_dir(), config_name="ppo_trainer", version_base=None)
    def _main(config):
        auto_set_device(config)
        config = migrate_legacy_reward_impl(config)
        config = ensure_legacy_worker_impl(config)
        print(f"[opse.distill] method: {validate_config(config)}")
        apply_patches()
        run_ppo(config, task_runner_class=ray.remote(num_cpus=1)(DistillTaskRunner))

    _main()


if __name__ == "__main__":
    main()
