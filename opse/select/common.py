"""Pieces of the selection's GPU scoring pass (score_kl.py).

Every row of the bank parquet is scored with the base model itself (Qwen3-4B-Instruct-2507), using the exact
prompts of the distillation stage:

  student  build_rollout_messages(problem, data_source)   a syn_* data_source gets the benchmark (eval) prompt
  teacher  build_teacher_messages(problem, answer="", solution=hint, mode="solution_only")
           the generator's hint is the reference block; synthetic rows have no verified answer

both rendered through the chat template with thinking off. Student samples use the distillation's rollout sampling
(T 1.0, top_p 0.95, top_k 20) with fixed per-request seeds: sample j of bank row i has seed i * 1000 + j, so a given
row is sampled with the same seeds whatever shard it lands in. The teacher prompt is only used for teacher forcing.

Bit-for-bit reruns are still not guaranteed: vLLM is not batch-invariant, so a sample also depends on which requests
share its batch (rows_per_call rows of one shard per generate call) and on the engine seed 1234 + shard. Keep
--nshards 48 and the default --rows_per_call so reruns batch identically; a rerun with them gives a statistically
equivalent, not an identical, selection.
"""
import os

# stage-4 rollout sampling (configs/distill_qwen3_4b_instruct.yaml: temperature / top_p / top_k)
SAMPLING = dict(temperature=1.0, top_p=0.95, top_k=20)
ENGINE_SEED_BASE = 1234        # vLLM engine seed = ENGINE_SEED_BASE + shard
PROMPT_BUDGET = 2560           # max_model_len = PROMPT_BUDGET + the student generation budget (K, or --max_s if K = 0)


def default_model():
    """$BASE_MODEL, else $MODEL_DIR/Qwen3-4B-Instruct-2507, else <repo>/models/Qwen3-4B-Instruct-2507."""
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.environ.get("BASE_MODEL") or os.path.join(os.environ.get("MODEL_DIR") or os.path.join(repo, "models"),
                                                        "Qwen3-4B-Instruct-2507")


def student_seed(row, j):
    return row * 1000 + j


def sampling_params(max_tokens, seed):
    """Keyword arguments of vllm.SamplingParams for one request."""
    return dict(SAMPLING, max_tokens=max_tokens, seed=seed)


def engine_kwargs(model, shard, max_gen, gpu_mem):
    """Keyword arguments of vllm.LLM. gpu_memory_utilization 0.6 leaves room for the HF model used for teacher
    forcing."""
    return dict(model=model, dtype="bfloat16", seed=ENGINE_SEED_BASE + shard, gpu_memory_utilization=gpu_mem,
                max_model_len=PROMPT_BUDGET + max_gen, enable_prefix_caching=True, enable_chunked_prefill=True,
                max_num_seqs=256, max_num_batched_tokens=16384)


def shard_rows(n, shard, nshards, limit=0):
    """Bank rows of one shard: shard, shard + nshards, ... (the first `limit` of them if limit > 0)."""
    rows = list(range(shard, n, nshards))
    return rows[:limit] if limit else rows


def prompt_ids(tok, problem, hint, data_source):
    """(student prompt token ids, teacher prompt token ids) of one bank row, as the stage-4 trainer builds them."""
    from opse.common.prompts import build_rollout_messages, build_teacher_messages
    msgs = build_rollout_messages(problem, data_source=data_source)
    sp = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, enable_thinking=False)
    _, msgs, _ = build_teacher_messages(problem=problem, answer="", solution=hint, mode="solution_only")
    tp = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, enable_thinking=False)
    return list(sp), list(tp)


def row_prompts(tok, df, i):
    """prompt_ids for row i of the bank DataFrame (problem / hint from extra_info.problem / extra_info.solution)."""
    r = df.iloc[i]
    ex = r.extra_info
    return prompt_ids(tok, ex["problem"], ex["solution"], r.data_source)


def record_kl_tokens(rec):
    """The --kl_tokens K a score_kl jsonl record was scored with (0 = full responses); None for a line without the
    field, which score_kl never writes."""
    return rec.get("kl_tokens")


def load_tokenizer(model):
    """The HF tokenizer of `model` (what vllm.LLM.get_tokenizer() wraps); used by the --dry_run listing."""
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model)
