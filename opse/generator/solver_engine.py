"""vLLM sampler of the frozen model inside the reward worker (student and hinted-teacher answer samples).

One in-process vLLM engine per reward rank, created before the HF scoring copy so vLLM profiles an otherwise empty
card. Sampling:
  * temperature / top_p from the worker (GENRL_TEMP / GENRL_TOPP)
  * top_k: GENRL_SAMPLE_TOPK if > 0, disabled if < 0, otherwise the model's generation_config top_k
  * repetition_penalty 1.0
  * stop tokens: the generation_config eos ids plus the tokenizer eos (HF generate stops on all of them)
  * prompt ids: tokenizer(prompt, add_special_tokens=True)
  * seed: GENRL_VLLM_SEED (default 1234) + reward rank
Post-processing: a rollout is cut before the first TOKENIZER eos (<|im_end|> for Qwen3); it counts as truncated iff
that eos never appears. A rollout that stopped on another generation_config eos (Qwen's <|endoftext|>) is therefore
also flagged truncated (its answer is not used); such stops are counted and logged.

Env:
  GENRL_VLLM_UTIL   fraction of the card for vLLM (weights + KV), default 0.30 (hN: 0.5)
  GENRL_VLLM_EAGER  1 = no CUDA graphs (default 0)
  GENRL_VLLM_SEED   base seed, + rank (default 1234)
"""
import os


class VLLMSolver:
    def __init__(self, model_path, tok, max_model_len, temp, top_p, sample_topk, rank=0):
        # In-process engine: the Ray actor already owns its single GPU and CUDA context; a separate engine-core
        # process would have to re-acquire both.
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        from transformers import GenerationConfig
        from vllm import LLM
        gc = GenerationConfig.from_pretrained(model_path)
        if sample_topk > 0:
            top_k = sample_topk
        elif sample_topk < 0:
            top_k = -1
        else:
            top_k = int(gc.top_k) if gc.top_k else -1
        eos = gc.eos_token_id
        eos = [eos] if isinstance(eos, int) else list(eos or [])
        if tok.eos_token_id is not None and tok.eos_token_id not in eos:
            eos.append(tok.eos_token_id)
        self.tok = tok
        self.tok_eos = tok.eos_token_id
        self.params = dict(temperature=temp, top_p=top_p, top_k=top_k,
                           repetition_penalty=1.0, stop_token_ids=eos, ignore_eos=False)
        util = float(os.environ.get("GENRL_VLLM_UTIL", "0.30"))
        self.llm = LLM(model=model_path, dtype="bfloat16", max_model_len=max_model_len,
                       gpu_memory_utilization=util,
                       enforce_eager=os.environ.get("GENRL_VLLM_EAGER", "0") == "1",
                       seed=int(os.environ.get("GENRL_VLLM_SEED", "1234")) + int(rank),
                       trust_remote_code=True, enable_prefix_caching=False)
        self.n_calls = self.n_other_eos = self.n_rollouts = 0
        print(f"[solver_engine] vllm solver={model_path} util={util} max_model_len={max_model_len} "
              f"sampling={self.params}", flush=True)

    def generate(self, prompts, rolls, max_new):
        """prompts: rendered prompt strings. Returns, per prompt, `rolls` (token ids, truncated) tuples, in order."""
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        sp = SamplingParams(n=rolls, max_tokens=max_new, **self.params)
        ins = [TokensPrompt(prompt_token_ids=self.tok(p, add_special_tokens=True)["input_ids"]) for p in prompts]
        mml = self.llm.llm_engine.model_config.max_model_len
        for x in ins:
            # vLLM would cap the rollout at max_model_len and it would silently read as truncated: fail loudly.
            if len(x["prompt_token_ids"]) + max_new > mml:
                raise ValueError(f"[solver_engine] prompt {len(x['prompt_token_ids'])} + max_new "
                                 f"{max_new} > max_model_len {mml}; set GENRL_VLLM_MAXLEN")
        outs = self.llm.generate(ins, sp, use_tqdm=False)
        res, other_eos = [], 0
        for o in outs:
            per = []
            for c in o.outputs:
                ids = list(c.token_ids)
                trunc = self.tok_eos not in ids          # truncated iff the tokenizer eos never appears
                other_eos += int(trunc and c.finish_reason == "stop")
                if not trunc:
                    ids = ids[:ids.index(self.tok_eos)]
                per.append((ids, trunc))
            res.append(per)
        self.n_calls += 1
        self.n_other_eos += other_eos
        self.n_rollouts += sum(len(p) for p in res)
        if other_eos or self.n_calls % 50 == 0:
            print(f"[solver_engine] non-tokenizer-eos stops: {self.n_other_eos}/{self.n_rollouts} "
                  f"rollouts so far", flush=True)
        return res
