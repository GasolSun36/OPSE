"""Selection scoring (one GPU per shard): the teacher-student KL of every bank row.

Per bank row of this shard:
  1. K_S = 4 student samples with the stage-4 student prompt (T 1.0 / top_p 0.95 / top_k 20, seeds row * 1000 + j).
     Default --kl_tokens K = 512: each sample is GENERATED for only K tokens (vLLM max_tokens = K, max_model_len =
     prompt budget 2560 + K), so the pass is cheap. --kl_tokens 0: full responses up to --max_s (16384) tokens.
  2. Every eligible sample is teacher-forced with an HF bf16 copy of the model, once under the student prompt and once
     under the hinted-teacher prompt, and scored per token (opse.common.divergence.per_token, top-k 16):
       delta_t = KL(p~_T || p~_S) on the union of both top-16 supports (renormalised)
     sample KL = mean_t delta_t over all of the sample's tokens (at most K of them when K > 0).
     Eligible: >= 2 tokens. With K > 0 a sample ended by EOS before K tokens and one cut at K both count; with K = 0
     the sample must also have finished (a response cut at --max_s does not count).
  3. Row kl = mean over the eligible samples (absent when there is none; such rows never enter the pool).

One jsonl line per row: {"row", "kl_tokens", "n_fin", "n_trunc", "lens"} plus, if n_fin > 0, {"kl", "kl_each"}
(kl_tokens: K, 0 = full responses; n_fin: eligible samples; n_trunc: samples cut at the budget, K or --max_s; lens:
the token count of every sample; kl_each: the per-sample KL of the eligible samples, in sample order).

    python -m opse.select.score_kl --data BANK.parquet --shard i --nshards 48 --out DIR [--kl_tokens K]
    python -m opse.select.score_kl --data BANK.parquet --shard i --nshards 48 --out DIR --dry_run 3

Output <out>/shard<i>.jsonl is append-only and resumable: rows with a parseable line are skipped; a line cut by a
killed run is ignored (and terminated with a newline) and that row is redone. A shard file holding lines of another
kl_tokens is refused (exit with an error, nothing written): scores of different K must not be mixed, use another --out.
--dry_run N prints the engine arguments and the requests of the first N rows of the shard (CPU, no output files).
"""
import argparse
import json
import os
import time

from opse.common.divergence import per_token
from opse.select import common as C

KL_TOKENS = 512          # default K: tokens generated (and scored) per student sample (the paper's L)
ROWS_PER_CALL = 128      # default rows per generate call (K-token samples: one or two calls per shard)
ROWS_PER_CALL_FULL = 24  # default rows per generate call for full responses (K = 0)


def budget(a):
    """Student generation budget (vLLM max_tokens): K, or --max_s for full responses (K = 0)."""
    return a.kl_tokens or a.max_s


def build_requests(row_ids, prompts, k_s, max_tokens):
    """The vLLM requests of one generate call: K_S student samples per row, in row order.

    Returns [(k, prompt_ids, sampling_kwargs)], k = index into row_ids."""
    return [(k, sp, C.sampling_params(max_tokens, C.student_seed(i, j)))
            for k, (i, (sp, _)) in enumerate(zip(row_ids, prompts)) for j in range(k_s)]


def row_record(i, samples, kl_tokens):
    """samples: [(token_count, cut_at_budget, sample KL or None)] for one row -> the jsonl record."""
    vals = [v for _, _, v in samples if v is not None]
    rec = dict(row=i, kl_tokens=kl_tokens, n_fin=len(vals), n_trunc=sum(1 for _, tr, _ in samples if tr),
               lens=[n for n, _, _ in samples])
    if vals:
        rec.update(kl=sum(vals) / len(vals), kl_each=vals)
    return rec


def eligible(ntok, trunc, kl_tokens):
    """A sample enters the row's KL iff it has >= 2 tokens and, for full responses (K = 0), was not cut at the
    budget."""
    return ntok >= 2 and (kl_tokens > 0 or not trunc)


def done_rows(path, kl_tokens):
    """Row ids with a parseable line in a shard jsonl (a line cut by a killed run does not count). Raises SystemExit
    if a line was scored with another kl_tokens (or has none)."""
    done, other = set(), set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                k = C.record_kl_tokens(r)
                if k == kl_tokens:
                    done.add(r["row"])
                else:
                    other.add(k)
    if other:
        raise SystemExit(f"[score_kl] {path} holds rows scored with kl_tokens {sorted(other, key=str)}, this run uses "
                         f"{kl_tokens}: use another --out")
    return done


def make_scorer(model, topk, chunk, device="cuda"):
    """kl_one(sp, tp, y) -> mean_t delta_t of response y teacher-forced under both prompts.

    One forward pass of the decoder per context; the lm_head is applied in chunks of `chunk` positions to bound the
    [chunk, vocab] float32 buffers of the divergence."""
    import torch

    @torch.inference_mode()
    def hidden(ctx, y):
        ids = torch.tensor([ctx + y], device=device)
        return model.model(input_ids=ids).last_hidden_state[0, len(ctx) - 1:len(ctx) - 1 + len(y)]

    @torch.inference_mode()
    def kl_one(sp, tp, y):
        hs, ht = hidden(sp, y), hidden(tp, y)
        Ds = [per_token(model.lm_head(hs[s:s + chunk]), model.lm_head(ht[s:s + chunk]), topk)[0]
              for s in range(0, len(y), chunk)]
        return float(torch.cat(Ds).mean())

    return kl_one


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="bank parquet (opse.bank.build_parquet)")
    ap.add_argument("--out", required=True, help="KL score dir; writes <out>/shard<i>.jsonl")
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--nshards", type=int, required=True,
                    help="48 (with the default --rows_per_call it fixes the batching)")
    ap.add_argument("--model", default=C.default_model())
    ap.add_argument("--k_s", type=int, default=4, help="student samples per row")
    ap.add_argument("--kl_tokens", type=int, default=KL_TOKENS, metavar="K",
                    help=f"generate and score only the first K tokens of each student sample (default {KL_TOKENS}); "
                         "0 = full responses up to --max_s")
    ap.add_argument("--max_s", type=int, default=16384, help="student budget when K = 0 (stage-4 response length)")
    ap.add_argument("--topk", type=int, default=16, help="top-k of the union support (the reward's GENRL_TOPK)")
    ap.add_argument("--chunk", type=int, default=128, help="lm_head chunk (the reward's GENRL_CHUNK)")
    ap.add_argument("--rows_per_call", type=int, default=None,
                    help=f"rows per llm.generate call (default {ROWS_PER_CALL}; {ROWS_PER_CALL_FULL} when K = 0)")
    ap.add_argument("--gpu_mem", type=float, default=0.6, help="vLLM share; the rest holds the HF scoring model")
    ap.add_argument("--limit", type=int, default=0, help="pilot: only the first n rows of the shard")
    ap.add_argument("--dry_run", type=int, default=0, metavar="N",
                    help="print the engine arguments and the requests of the first N rows, then exit (CPU)")
    a = ap.parse_args(argv)
    if a.kl_tokens < 0 or a.kl_tokens == 1:
        ap.error("--kl_tokens must be 0 (full responses) or >= 2")
    if a.rows_per_call is None:
        a.rows_per_call = ROWS_PER_CALL if a.kl_tokens else ROWS_PER_CALL_FULL
    return a


def dry_run(a, df, rows):
    tok = C.load_tokenizer(a.model)
    print(json.dumps(dict(engine=C.engine_kwargs(a.model, a.shard, budget(a), a.gpu_mem), kl_tokens=a.kl_tokens)))
    ii = rows[:a.dry_run]
    P = [C.row_prompts(tok, df, i) for i in ii]
    for k, ids, sp in build_requests(ii, P, a.k_s, budget(a)):
        print(json.dumps(dict(row=ii[k], role="s", prompt_len=len(ids), sampling=sp)))


def main(argv=None):
    a = parse_args(argv)
    import pandas as pd

    df = pd.read_parquet(a.data)
    rows = C.shard_rows(len(df), a.shard, a.nshards, a.limit)
    if a.dry_run:
        return dry_run(a, df, rows)
    os.makedirs(a.out, exist_ok=True)
    path = f"{a.out}/shard{a.shard}.jsonl"
    done = done_rows(path, a.kl_tokens)
    rows = [i for i in rows if i not in done]
    mode = f"first {a.kl_tokens} tokens" if a.kl_tokens else f"full responses (<= {a.max_s} tokens)"
    print(f"[score_kl] shard {a.shard}/{a.nshards}, kl_tokens {a.kl_tokens} ({mode}): {len(rows)} rows to do "
          f"({len(done)} done)", flush=True)
    if not rows:
        return

    import torch
    from transformers import AutoModelForCausalLM
    from vllm import LLM, SamplingParams, TokensPrompt
    llm = LLM(**C.engine_kwargs(a.model, a.shard, budget(a), a.gpu_mem))
    tok = llm.get_tokenizer()
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).cuda().eval()
    kl_one = make_scorer(model, a.topk, a.chunk)

    with open(path, "a") as fh:
        if fh.tell():
            with open(path, "rb") as f:
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    fh.write("\n")            # end a cut line so the next record starts on its own line
        for b in range(0, len(rows), a.rows_per_call):
            t0 = time.time()
            ii = rows[b:b + a.rows_per_call]
            P = [C.row_prompts(tok, df, i) for i in ii]
            reqs = build_requests(ii, P, a.k_s, budget(a))
            outs = llm.generate([TokensPrompt(prompt_token_ids=ids) for _, ids, _ in reqs],
                                [SamplingParams(**sp) for _, _, sp in reqs], use_tqdm=False)
            t_gen = time.time() - t0
            for k, i in enumerate(ii):
                sp, tp = P[k]
                samples = []
                for o in outs[k * a.k_s:(k + 1) * a.k_s]:
                    c = o.outputs[0]
                    y = list(c.token_ids)
                    tr = c.finish_reason == "length"
                    samples.append((len(y), tr, kl_one(sp, tp, y) if eligible(len(y), tr, a.kl_tokens) else None))
                fh.write(json.dumps(row_record(i, samples, a.kl_tokens)) + "\n")
                fh.flush()
            print(f"[score_kl] shard {a.shard}: {b + len(ii)}/{len(rows)} rows, gen {t_gen:.0f}s, "
                  f"forced {time.time() - t0 - t_gen:.0f}s", flush=True)


if __name__ == "__main__":
    main()
