# Evaluation

The evaluation protocol of the paper (its Appendix B.3), how to run it on checkpoints, the base model or any Hugging
Face model dir, and how the reported checkpoint is chosen. Every command has an `opse` form: `opse eval ...` runs
`scripts/stage5_eval.sh ...`, `opse table ...` runs `python -m opse.eval.table ...` (README, Quick Start).

## Running the evaluation

```bash
opse data                                  # once: the eval sets -> $DATA_DIR/verl (docs/INSTALL.md)
opse eval base                             # once: the base model, the reference of the paired differences
opse eval syn_opsd_hN                      # AMC23 on steps 10, 20, .., 200, then the test sets on the best one; local queue (resumable, shareable)
opse eval --model <HF model dir> NAME      # any model dir (below: Evaluating a released model)
opse table syn_opsd_hN                     # or syn_ead_hN / syn_eopd_hN; no argument: every such run with evals
```

The table pairs every row with the base model's eval in `$OUT_DIR/base/eval` once its 12 cells are finished. No base
result is shipped with the repository: without it the table prints the absolute scores and says how to get the paired
differences. `--base DIR|FILE.json` pairs against another eval. `EVAL_REF_DIR=<dir>` makes `@NAME` tags read compacted
curves `<dir>/NAME_38k.json` (written by `python -m opse.eval.compact --steps`), and `--ref` adds the curve
`<dir>/hN_38k.json` of an EAD run next to `syn_ead_hN`, for example a run of your own kept for comparison.

This is the paper's protocol (its Appendix B.3; the sampling is that of E2-OPSD's Table 5):
- AMC23 (83 problems: AI-MO/aimo-validation-amc, AMC 12 problems from 2022 and 2023 with integer answers; its 2023
  part is the 40-problem math-ai/amc23, which is not what is evaluated), AIME24, AIME25 and HMMT25 (30 each);
- 16 samples per problem, T 0.6, top_p 0.95, top_k 20, up to 38,912 tokens, non-thinking;
- seeds 17, 42 and 1234;
- AMC23 is the validation set and AIME24, AIME25, HMMT25 are the test sets (the paper's checkpoint rule). A stage-4
  run is evaluated in two phases
  (`stage5_eval.sh RUN`, `run_pipeline.sh EVAL=local`): AMC23 on every 10th checkpoint, steps 10, 20, .., 200 (3 cells
  per step), then, once every AMC23 cell is done, the three test sets on the step with the highest AMC23 score
  (mean@16 over the 3 seeds; an exact tie goes to the earlier step; 9 cells). `EVAL_SCOPE=all` (`opse eval --scope
  all`) evaluates the four benchmarks on every step instead: the paper evaluated every intermediate checkpoint on all
  four benchmarks (its training-dynamics figures plot the four-benchmark average over training), which this
  reproduces at ~60 GPU-h per step; the reported (selected) checkpoint and its numbers are the same either way. The
  base model and an `EVAL_MODEL` dir always get the four benchmarks (12 cells);
- a score is mean@16 in %, given as the mean ± population SD over the 3 seeds; avg4 is the unweighted mean of the four
  benchmarks, AMC23 included;
- `python -m opse.eval.table <run>` shows the steps evaluated on AMC23 only as "AMC23 only" rows, the selected step in
  full, and, once two or more steps have their AMC23 cells, names it as `selected <run>:<step>` below the table
  (`--select RUN STEP ...` prints only the step).

A cell is one seed x one benchmark. Every finished cell is checked against the reference seed manifest
`opse/eval/seed_manifest.json` (hashes only: of the protocol, of each benchmark's ordered prompts and answers,
and of the per-request seeds) and marked `MANIFEST_OK`; a mismatch means the cell did not run the reference protocol.
The eval sets come from `python scripts/setup/download_eval_data.py`; a cell, `stage5_eval.sh` and stage 4 refuse to
start without them (exit 2).

A cell (`scripts/lib/eval_cell.sh`) runs from its own output dir `eval/step-N/seed_S_DS/`, which also receives its
`metrics.jsonl`, `tensorboard_log/` and `hydra/`. Run by hand it needs `EVAL_PORT_KEY`, an integer distinct per
concurrent cell (`stage5_eval.sh` sets it per GPU); `EVAL_NUM_CPUS` (default 16) sets the CPUs of its Ray head. veRL
loads a train parquet even when it only evaluates, and its loader must hold one full train batch (32 rows); a cell
gives it the combined benchmark file `$DATA_DIR/verl/amc23+aime24+aime25+hmmt25/val.parquet` (173 rows, never
trained on), so evaluation needs no training data.

## Results and reruns

The paper's results are in the README (Performance). The repository ships no result files. For a run of your own,
`opse table <run>` (`<run>` = `syn_opsd_hN`, `syn_ead_hN` or `syn_eopd_hN`) prints every evaluated step against your
base evaluation and names the selected step, to compare with the paper's numbers in the README.

**What to expect from a rerun.**
- The recipe is not bit-reproducible: every stage samples with vLLM, which is not batch-invariant. Stage 4 alone, on
  a fixed training set, landed within about ±1 point of the original run at each step (measured with EAD, before the
  teacher-input fix of docs/DEVIATIONS.md).
- A full run also draws a new generator, bank and training set, which adds variance on top of that.
- About 0.4% of stored answers flip when re-graded (math-verify timing inside the reward workers), so even re-scoring
  the same responses moves cells slightly.

**Contamination check.** `scripts/contamination_check.py` measures how much selected training sets overlap with the
173 eval questions of `$DATA_DIR/verl` (word 13-gram and 8-gram hits with and without template phrases, 50-character
substrings, coverage, TF-IDF neighbours), calibrated against MATH, DAPO-Math-17k and AIME 1983-2023, with the AIME
2024 rows of gneubig/aime-1983-2024 as a positive control. Each `--synth NAME=PATH` is a selected training set: the
stage-3 parquet (`$DATA_DIR/verl/syn_hN/train.parquet`) or a JSONL with the fields `problem` and `solution` (the
hint). The three reference corpora are read from the Hugging Face cache (`HF_HUB_CACHE` / `HF_HOME`); fetch them once:

```bash
for d in qwedsacf/competition_math BytedTsinghua-SIA/DAPO-Math-17k gneubig/aime-1983-2024; do
  huggingface-cli download --repo-type dataset "$d"
done
source env.sh    # DATA_DIR, where download_eval_data.py put the eval sets (else pass --data DIR/verl)
opse contamination --out /path/outside/the/checkout/contamination --synth syn_hN=$DATA_DIR/verl/syn_hN/train.parquet
```

It needs numpy, pandas, pyarrow and scikit-learn. Besides the overlap metrics it writes, per set,
`judge_candidates.json`: the closest synthetic questions of every eval question (with the question texts), as input
to a semantic (paraphrase) review. Its output therefore contains the benchmark questions and answers: write it to a
directory outside the checkout (the default `OUT_DIR`, `<repository>/outputs`, is inside it) and do not package it
with the code. The repository ships no contamination outputs.

## Evaluating a released model

The OPSE student of Qwen3-4B-Instruct-2507 (the paper's main result: one round, OPSD; README, Released Models and
Data) is on Hugging Face:

- **`<hf-org>/OPSE-Qwen3-4B-Instruct-2507`** (placeholder id; link to be added)

It has the architecture, tokenizer and chat template of Qwen3-4B-Instruct-2507, so it loads like the base model.

**Prompt and sampling of the evaluation.**
- One user message, no system prompt, formatted with the model's chat template:
  `"{problem}\n\nPlease reason step by step, and put your final answer within \boxed{}."`
  (`opse.common.prompts.build_eval_rollout_prompt`).
- Non-thinking. The Qwen3-4B-Instruct-2507 chat template has no thinking mode, so no `enable_thinking` switch is
  needed.
- Sampling: temperature 0.6, top_p 0.95, top_k 20, up to 38,912 new tokens (prompt up to 2,048 tokens), 16 samples per
  problem. Pass these settings explicitly instead of relying on the generation defaults stored with the model.
- Grading: the last `\boxed{}` of the answer (`opse.common.prompts.extract_boxed_answer`), compared with
  `grade_boxed_answer` (exact for plain numbers, else math-verify, else normalised strings).

With transformers:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "<hf-org>/OPSE-Qwen3-4B-Instruct-2507"        # or a local download
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, torch_dtype="auto", device_map="auto")

problem = "Find the number of positive divisors of 2026^2."
messages = [{"role": "user", "content": problem + "\n\nPlease reason step by step, and put your final answer within \\boxed{}."}]
text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tok(text, return_tensors="pt").to(model.device)
out = model.generate(**inputs, do_sample=True, temperature=0.6, top_p=0.95, top_k=20, max_new_tokens=38912)
print(tok.decode(out[0, inputs.input_ids.shape[1]:], skip_special_tokens=True))
```

With vLLM:

```python
from vllm import LLM, SamplingParams

llm = LLM("<hf-org>/OPSE-Qwen3-4B-Instruct-2507", max_model_len=40960)
params = SamplingParams(n=16, temperature=0.6, top_p=0.95, top_k=20, max_tokens=38912)
messages = [{"role": "user", "content": problem + "\n\nPlease reason step by step, and put your final answer within \\boxed{}."}]
answers = [o.text for o in llm.chat(messages, params)[0].outputs]
```

**Evaluating it with this repository.** `opse eval --model <dir> NAME` (`EVAL_MODEL=<dir> bash
scripts/stage5_eval.sh NAME`) takes any Hugging Face model dir and runs the full protocol above (12 cells: seeds 17 /
42 / 1234 x AMC23 / AIME24 / AIME25 / HMMT25, one cell per GPU). It needs the distillation environment
(docs/INSTALL.md), the base model (`opse models`) and the eval sets (`opse data`), but no training data and no
product of stages 1-4.

```bash
source env.sh
eval "$DISTILL_ACTIVATE"           # the distillation env (docs/INSTALL.md): huggingface_hub and the opse.eval commands
opse data                                            # the four benchmarks -> $DATA_DIR/verl (once)
python -c "from huggingface_hub import snapshot_download as d; d('<hf-org>/OPSE-Qwen3-4B-Instruct-2507', local_dir='$MODEL_DIR/OPSE-Qwen3-4B-Instruct-2507')"
opse eval --model $MODEL_DIR/OPSE-Qwen3-4B-Instruct-2507 --dry-run released      # list the cells
opse eval --model $MODEL_DIR/OPSE-Qwen3-4B-Instruct-2507 released                # resumable
opse eval base                                       # the base model, once: the reference of the paired differences
opse table released                                  # row released:0 vs. base
```

- `released` is a free name, and the step label defaults to 0: the results go to
  `$OUT_DIR/released/eval/step-0/seed_{17,42,1234}_{amc23,aime24,aime25,hmmt25}/`, and the table is also written to
  `$OUT_DIR/released/eval_38k_table.txt`.
- The row is paired against the base model in `$OUT_DIR/base/eval`, once its 12 cells are finished
  (`opse eval base`). No base result is shipped; until it exists the table shows the absolute scores only. Compare
  with the paper's OPSE row for Qwen3-4B-Instruct-2507 in the README (Avg 59.0).
- Expect about 60 GPU-h per model: ~10 h on 8 GPUs (docs/PIPELINE.md, Time and resources). The base model is a
  second run of about the same size.
- One cell by hand, e.g. on GPU 0:
  `CUDA_VISIBLE_DEVICES=0 EVAL_PORT_KEY=741 MODEL=<model dir> OUT=<eval dir> SEED=17 DS=amc23 bash scripts/lib/eval_cell.sh`.
