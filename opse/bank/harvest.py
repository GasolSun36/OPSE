"""Harvest (problem, hint) pairs from the trained generator: one shard on one GPU.

The generator is sampled with its RL conditioning (the fixed prompt of stage 1, qh_format.generator_messages,
non-thinking chat template, T 1.0, top_p 1.0, at most 3072 new tokens). A sample is kept only if it passes
the same gates as the reward's first stage (opse.common.qh_format), in this order:

    gen_trunc   the generation hit max_tokens (finish_reason == "length")
    parse       not exactly one <problem>...</problem><hint>...</hint> pair (parse_qh)
    problem_gate  q_len (20..3000 characters), q_think, and with GENRL_QGATE=1 q_proof / q_multi
    hint_gate     hint_len: 16..1536 hint tokens (generator tokenizer, no special tokens)
    hint_answer_gate  hint_leak (\\boxed or an answer statement)

Defaults are the hN recipe even when run standalone: question gate on. It follows the same environment variable as the
generator RL (GENRL_QGATE; unset = hN) so that stage 1 and the harvest share the gates; the CLI flag takes
precedence.

Request i of shard s has its own sampling seed 1_000_003*s + i (+ --seed). One seed per request matters: every request
has the same prompt, so a single SamplingParams(seed=...) would give them all the same random stream and the shard
would collapse onto one sample. vLLM is not batch-invariant, so a re-run reproduces the statistics of a shard, not its
bytes.

    python -m opse.bank.harvest --model <hf dir> --out step30_n6000_s0.jsonl --n 6000 --shard 0

Writes ``--out`` (rows: problem, hint, htok) and ``<out>.stats.json`` (model, n, kept, gate counts, mean hint tokens,
fraction of hints containing \\boxed).
"""
import argparse
import json
import os

from opse.common import qh_format as qf

SHARD_SEED_STRIDE = 1_000_003


def env_qgate():
    """GENRL_QGATE as 0/1, unset -> 1 (as in opse.common.qh_format)."""
    return int(os.environ.get("GENRL_QGATE", "1") == "1")


def request_seeds(seed, shard, n):
    """vLLM sampling seed of each of the n requests of a shard."""
    base = seed + SHARD_SEED_STRIDE * shard
    return [base + j for j in range(n)]


def render_prompt(tok):
    """The generator's prompt, chat-templated, non-thinking (the same for every request)."""
    return tok.apply_chat_template(qf.generator_messages(), tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)


def gate_sample(text, finish_reason, count_tokens, qgate=1):
    """(reason, problem, hint, hint_tokens): reason is None for a kept sample, else the first failed gate.

    count_tokens(hint) -> number of hint tokens; it is only called for a parsed sample."""
    if finish_reason == "length":
        return "gen_trunc", None, None, None
    q, h = qf.parse_qh(text)
    if q is None:
        return "parse", None, None, None
    htok = count_tokens(h)
    w = qf.problem_gate(q, qgate=bool(qgate)) or qf.hint_gate(htok) or qf.hint_answer_gate(h)
    return w, q, h, htok


def summarize(model, n, rows, why):
    """The <out>.stats.json record of a shard."""
    return {"model": model, "n": n, "kept": len(rows), "gates": {str(k): v for k, v in why.items()},
            "hint_tok_mean": sum(r["htok"] for r in rows) / max(len(rows), 1),
            "hint_boxed_frac": sum("\\boxed" in r["hint"] for r in rows) / max(len(rows), 1)}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="HF directory of the generator (merged step-30 checkpoint)")
    ap.add_argument("--out", required=True, help="output jsonl of this shard")
    ap.add_argument("--n", type=int, default=6000, help="samples (requests) in this shard")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--maxnew", type=int, default=3072, help="max new tokens of the generator")
    ap.add_argument("--qgate", type=int, choices=(0, 1), default=env_qgate(),
                    help="proof / multi-part question gate (default: $GENRL_QGATE, unset -> 1)")
    return ap.parse_args(argv)


def main(a):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    print(f"harvest shard {a.shard}: n {a.n}, qgate {a.qgate}", flush=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    prompts = [render_prompt(tok)] * a.n
    llm = LLM(model=a.model, dtype="bfloat16", gpu_memory_utilization=0.85, max_model_len=a.maxnew + 1024,
              seed=a.seed + a.shard, enable_prefix_caching=True)
    sps = [SamplingParams(n=1, temperature=a.temp, top_p=1.0, max_tokens=a.maxnew, seed=s)
           for s in request_seeds(a.seed, a.shard, len(prompts))]
    outs = llm.generate(prompts, sps)

    def count_tokens(h):
        return len(tok(h, add_special_tokens=False)["input_ids"])

    rows, why = [], {}
    for o in outs:
        c = o.outputs[0]
        w, q, h, htok = gate_sample(c.text, c.finish_reason, count_tokens, a.qgate)
        why[w] = why.get(w, 0) + 1
        if w is None:
            rows.append({"problem": q, "hint": h, "htok": htok})
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    st = summarize(a.model, a.n, rows, why)
    print(json.dumps(st), flush=True)
    # the stats file is written last: the stage-2 script treats it as the shard's completion marker
    with open(a.out + ".stats.json", "w") as f:
        json.dump(st, f)


if __name__ == "__main__":
    main(parse_args())
    os._exit(0)  # vLLM's EngineCore process can keep the interpreter alive after generate()
