# Pipeline

Every stage of the OPSE recipe for Qwen3-4B-Instruct-2507: what it runs, its settings, its products and its cost.
The paper calls the problem writer the *synthesizer*; the code and its file names call it the *generator*. Each stage
is a script under `scripts/` and a subcommand of `opse` (`opse <subcommand> --help` lists its flags; every flag sets
the environment variable named in brackets, and `--env KEY=VALUE` sets any other one):

| `opse` subcommand | Script | Stage |
|---|---|---|
| `opse run` | `scripts/run_pipeline.sh` | the whole recipe (stages 1-4, and 5 with `--eval local`) |
| `opse synth` | `scripts/stage1_generator_rl.sh` | 1: synthesizer (generator) RL |
| `opse merge-synth` | `scripts/merge_generator.sh` | FSDP -> Hugging Face conversion of a generator checkpoint |
| `opse harvest` | `scripts/stage2_harvest.sh` | 2a: harvest |
| `opse bank` | `scripts/stage2_bank.sh` | 2b: bank |
| `opse select` | `scripts/stage3_select.sh` | 3: selection |
| `opse distill` | `scripts/stage4_distill.sh` | 4: on-policy self-distillation |
| `opse eval` | `scripts/stage5_eval.sh` | 5: evaluation (docs/EVALUATION.md) |
| `opse table` | `python -m opse.eval.table` | results table and the selected checkpoint |
| `opse data`, `opse models` | `scripts/setup/download_eval_data.py`, `scripts/setup/download_models.sh` | downloads (docs/INSTALL.md) |

The commands below use the scripts; `opse` runs the same commands (`opse distill --method ead` =
`DISTILL_METHOD=ead bash scripts/stage4_distill.sh`).

## The recipe at a glance

The settings are the recipe's defaults (named `hN`: the hint must Not reveal the answer).

```
[1] generator RL    Qwen3-4B-Instruct-2507, GRPO 30 steps (one fixed prompt, 8 x 8 samples per step)
                    reward: the frozen same model as student (problem only) vs. teacher (problem + hint)
                                                                         -> generator checkpoint, step 30
[2] bank            harvest 8 shards x 6000 samples -> the reward's format / question / hint gates
                    -> embedding + Jaccard dedup -> Ask-to-Distill simple filters   (banks/hN30_i4, verl/syn_hN_i4)
[3] selection       teacher-student KL of every row on 4 student samples, each generated for only 512 tokens
                    -> the 1,600 rows with the SMALLEST KL                           (verl/syn_hN)
[4] distillation    on-policy self-distillation, 200 optimizer steps on the 1,600 rows (4 sequential passes);
                    teacher = frozen initial model + hint; loss OPSD (default), EAD or OPSD + EOPD (DISTILL_METHOD)
                                                                         -> hf/step-{10,20,..,200}
[5] evaluation      AMC23 / AIME24 / AIME25 / HMMT25, n=16, T 0.6, 38,912 tokens, seeds 17/42/1234
```

| Stage | Script | Environment | Hardware | Product |
|---|---|---|---|---|
| 1 generator RL | `scripts/stage1_generator_rl.sh` | generator | 8 GPUs (4 actor + 4 reward) | `$CKPT_DIR/e2hN_i4/global_step_30` |
| 2a harvest | `scripts/stage2_harvest.sh` | generator | 8 GPUs, one shard each | `$GEN_OUT/e2hN_i4/harvest/` |
| 2b bank | `scripts/stage2_bank.sh` | generator (dedup, 1 GPU) + distillation (CPU) | 1 GPU | `$DATA_DIR/banks/hN30_i4.jsonl`, `$DATA_DIR/verl/syn_hN_i4` |
| 3 selection | `scripts/stage3_select.sh` | distillation | 1-8 GPUs (48 one-GPU shards) | `$OUT_DIR/filt/score_kl_hN`, `$DATA_DIR/verl/syn_hN` |
| 4 distillation | `scripts/stage4_distill.sh` (+ `scripts/merge_watch.sh`) | distillation | 8 GPUs | `$OUT_DIR/syn_<method>_hN/hf/step-N` |
| 5 evaluation | `scripts/stage5_eval.sh` | distillation | 1 GPU per cell | `$OUT_DIR/syn_<method>_hN/eval/step-N` |

`scripts/run_pipeline.sh` chains all of them and skips every stage whose product already exists. `<method>` is the
stage-4 method, `DISTILL_METHOD`: `opsd` (default), `ead` or `eopd`.

## Running the whole recipe

1. Install the two environments (docs/INSTALL.md).
2. Download the two models: `opse models` (`bash scripts/setup/download_models.sh`).
3. Download the evaluation benchmarks: `opse data` (`python scripts/setup/download_eval_data.py`, in either env).
   Stage 4 and stage 5 need them, and the pipeline checks for them at start (exit 2 if missing).
4. Run the whole recipe on one 8-GPU machine, from generator RL to the distilled checkpoints (~28 h on 8 x A100):

```bash
cd OPSE && source env.sh
opse run --dry-run                                   # = DRY_RUN=1 bash scripts/run_pipeline.sh: plan, run nothing
mkdir -p $LOG_DIR && nohup bash scripts/run_pipeline.sh > $LOG_DIR/pipeline.out 2>&1 &
tail -f $LOG_DIR/pipeline/pipeline_syn_opsd_hN.log   # progress; per-stage logs are named there
```

Stage 4 uses OPSD by default. To distill with one of the two optional methods instead, set `DISTILL_METHOD`:

```bash
DISTILL_METHOD=ead bash scripts/run_pipeline.sh      # EAD (opse run --method ead)
DISTILL_METHOD=eopd bash scripts/run_pipeline.sh     # OPSD + EOPD
```

The three methods train on the same selection, so a second method with the same `TAG` reuses stages 1-3 and runs
only stage 4 (into its own run `syn_<method>_hN`). It must use the `KL_TOKENS` the selection
was built with (otherwise it is refused; a different selection needs another `TAG`). Start it once the first run has
finished stage 3: while stages 1-3 are still running, a second pipeline of the same `TAG` exits 1.

No scheduler is needed. On a cluster, submit the same command as one 8-GPU job. The selection's share of the time is
an estimate (Time and resources, below).

**What it runs and writes** (default names; Stage by stage, below, describes each stage):

| Stage | Product |
|---|---|
| 1 generator RL `e2hN_i4` | train file `$DATA_DIR/prompts/GENRL_HINT_NOANS.parquet` (built first if missing), `$CKPT_DIR/e2hN_i4/global_step_{5,..,30}` |
| 2a harvest | `$GEN_OUT/e2hN_i4/harvest/step30_n6000_s{0..7}.jsonl` |
| 2b bank `hN30_i4` | `$DATA_DIR/banks/hN30_i4{.raw,}.jsonl`, bank parquet `$DATA_DIR/verl/syn_hN_i4/train.parquet` |
| 3 selection `syn_hN` | scores `$OUT_DIR/filt/score_kl_hN/`, training set `$DATA_DIR/verl/syn_hN/{train.parquet,rows.txt}` (+ `selection_settings.txt`, written by the pipeline) |
| 4 distillation `syn_opsd_hN` (`syn_ead_hN`, `syn_eopd_hN`) | `$OUT_DIR/syn_opsd_hN/hf/step-{10,20,..,200}` |
| 5 evaluation (optional, `EVAL=local`) | base model `$OUT_DIR/base/eval/`, `$OUT_DIR/syn_opsd_hN/eval/step-N/`, `$OUT_DIR/syn_opsd_hN/eval_38k_table.txt` |

**Resuming.**
- If the run stops for any reason, rerun the same command: every stage resumes where it stopped. A stage counts as
  done only when its product is complete: for training stages, when veRL's `latest_checkpointed_iteration.txt`
  reaches the final step.
- Skip rules: stages 1-2 are skipped when `$DATA_DIR/verl/syn_hN_i4/train.parquet` or the selection
  `$DATA_DIR/verl/syn_hN/rows.txt` exists (stages 1 and 2a already when the raw bank `$DATA_DIR/banks/hN30_i4.raw.jsonl`
  exists), stage 3 when `$DATA_DIR/verl/syn_hN/rows.txt` exists, stage 4 when
  `$OUT_DIR/syn_<method>_hN/hf/step-200/.merged` exists. A bank or training set already in `DATA_DIR` under these names is
  therefore used as is; a training set alone needs neither the embedding model nor the generator env.
- Settings are recorded at the first start and checked at every later one; a mismatch is refused (exit 2), so
  neither a resumed run nor a second method mixes settings:
  - the selection's settings (`KL_TOKENS` as `kl_tokens=<K>`) in
    `$DATA_DIR/verl/syn_hN/selection_settings.txt`, written before stage 1 when the pipeline builds the selection.
    They hold for every run of the same `TAG`, whatever its method. A selection already in `DATA_DIR` without this
    file (for example one built with `stage3_select.sh` directly) is used as is, checked only against the
    `pipeline_settings.txt` of the other methods' runs and the `kl_tokens` of its scores in
    `$OUT_DIR/filt/score_kl_hN/`, where these exist;
  - the run's settings (`DISTILL_METHOD` as `distill_method=<method>` plus the selection's settings) in
    `$OUT_DIR/<run>/pipeline_settings.txt`. `stage4_distill.sh` also records the method in
    `$OUT_DIR/<run>/distill_method` and refuses to continue a run with another method.
- One process per run name: `run_pipeline.sh`, `stage4_distill.sh` and the stage-3 shards hold lock dirs whose owner is
  "host pid". While stages 1-3 still have to run, `run_pipeline.sh` also holds a lock on the selection
  (`$LOG_DIR/pipeline/.selection_syn_hN.lock`), so two methods of one `TAG` never build it twice. A lock whose process
  died on the same host is taken over automatically; a lock held from another host is never taken over.

**Options** (environment variables of `run_pipeline.sh`):

| Variable | Effect |
|---|---|
| `DISTILL_METHOD` | the stage-4 loss: `opsd` (default, OPSD), `ead` (EAD) or `eopd` (OPSD + EOPD); the run is `syn_<method>_hN`. Any other value is refused (exit 2) |
| `TAG=<letters/digits>` | a second, independent run: every name gets the suffix `_<TAG>` (`e2hN_i4_<TAG>`, `hN30_i4_<TAG>`, `syn_hN_i4_<TAG>`, `score_kl_hN_<TAG>`, `syn_hN_<TAG>`, `syn_<method>_hN_<TAG>`) |
| `KL_TOKENS` | the selection's tokens per student sample, K (default 512, the paper's L: each sample is generated for only 512 tokens); `0` or `all` = KL over the full responses (up to 16,384 tokens) |
| `EVAL=local` | after training, evaluate on the same machine the base model (see `EVAL_BASE`), AMC23 on the steps in `EVAL_STEPS` and the test sets on the step with the highest AMC23, then print the table with the selected checkpoint (docs/EVALUATION.md). Default `EVAL_STEPS`: every merged checkpoint, `10 20 .. 200` |
| `EVAL_SCOPE=all` | with `EVAL=local`, evaluate the four benchmarks on every step instead (~60 GPU-h per step; a four-benchmark curve over training, as in the paper's training-dynamics figures) |
| `EVAL_BASE=0` | with `EVAL=local`, skip the base model's evaluation (default `1`: evaluate it first, once, ~60 GPU-h; it is the reference of the paired differences and no base result is shipped) |
| `GPUS` | GPU ids for stages 2a, 3 and 5 (default: all); stages 1 and 4 use the machine's 8 GPUs |

**Exit codes** of `run_pipeline.sh`:
- 0: done.
- 1: a stage failed or is incomplete, or another live process holds the run. Rerun to resume.
- 2: setup error (missing model, environment or eval sets, bad `TAG`, `DISTILL_METHOD` or `KL_TOKENS`, or the run
  was recorded with other settings).

**Evaluation.**
- `EVAL=local bash scripts/run_pipeline.sh` evaluates, after training, the base model (all four benchmarks), then
  AMC23 on the 20 checkpoints 10, 20, .., 200, then AIME24, AIME25 and HMMT25 on the checkpoint with the highest
  AMC23 score, as in the paper (docs/EVALUATION.md). That is ~320 GPU-h, about 2 days on 8 GPUs (AMC23 ~210 GPU-h,
  test sets ~50, base model ~60). The table then shows the AMC23 curve and the selected checkpoint in full. The
  base model is evaluated only once and shared by every run and method; without it the table has no paired
  differences. When
  base cells are claimed by another runner (e.g. a second method's pipeline sharing `OUT_DIR`), the steps are
  evaluated anyway and the pipeline exits 1 at the end; rerun it once the other runner is done.
- A cell that fails `RETRIES` times (default 2) is given up. Delete its `<cell>.lfail` marker to retry it.
- AMC23 costs ~10 GPU-h per step, the test sets of the selected step ~50 GPU-h, the base model ~60 GPU-h (estimates).
  A shorter `EVAL_STEPS` (e.g. `EVAL_STEPS="160 200"`) saves time, but then the selected checkpoint is the best AMC23
  of those steps only, not the paper's protocol.

You can also evaluate later:

```bash
bash scripts/stage5_eval.sh base                     # the base model, once (the reference of the paired differences)
bash scripts/stage5_eval.sh syn_opsd_hN              # AMC23 on steps 10, 20, .., 200, then the test sets on the best step
python -m opse.eval.table syn_opsd_hN                # table vs. base and the selected (highest-AMC23) checkpoint
```

`stage5_eval.sh` is a shareable queue: several invocations, on one or several machines with the same output tree,
split the cells between them. The stage-3 shards can be spread over 1-GPU jobs the same way (header of
`scripts/stage3_select.sh`).

## Stage by stage

The commands below run a single stage by hand. The defaults of every script are the recipe's names and settings;
`run_pipeline.sh` passes the names of a `TAG` run through the variables shown in each script's header.

All commands below assume `source env.sh` in the repository root (it defines `$DATA_DIR`, `$OUT_DIR`, `$BASE_MODEL`, ...).

### Stage 1: generator RL

```bash
bash scripts/stage1_generator_rl.sh                  # -> $CKPT_DIR/e2hN_i4/global_step_{5,..,30}
DRY_RUN=1 bash scripts/stage1_generator_rl.sh        # print the env block and the trainer command
PRINT_CONFIG=1 bash scripts/stage1_generator_rl.sh   # resolved Hydra config, on the CPU
```

**Generator.**
- The generator is Qwen3-4B-Instruct-2507 in non-thinking mode.
- Its input is one fixed prompt: the system prompt `SYS_HINT_NOANS` and the user prompt `USER_HINT` of
  `opse/common/qh_format.py`. The train file `$DATA_DIR/prompts/GENRL_HINT_NOANS.parquet` holds 4096 identical
  rows of it. Stage 1 builds it on the CPU when it is missing (`python -m opse.generator.build_prompts`);
  all variety comes from sampling.
- It must answer with exactly `<problem>q</problem><hint>h</hint>` and nothing else.
- The prompt allows the hint to give key ideas, lemmas, a plan, pitfalls and intermediate results. It must not reveal
  the final answer: no `\boxed{}`, no "the answer is", and the derivation stops before the last computation.

<details><summary>The generator prompt</summary>

```
[system]
Your job has two parts.
PART 1 - PROBLEM. Design one brand-new, non-trivial mathematical reasoning problem. It may come from any field of
mathematics (algebra, geometry, number theory, combinatorics, probability, calculus, ...). Aim for a difficulty such
that fewer than 30% of advanced high-school students could solve it. It must be self-contained, have a single
well-defined final answer, and require several non-obvious reasoning steps that build on each other. Avoid textbook
cliches and famous contest problems. The problem statement itself must not contain the answer or any solution steps.
PART 2 - HINT. A student will attempt the problem WITHOUT seeing your hint. Separately, an expert tutor will read the
problem together with your hint and then check the student's work step by step, deciding at every step what the
student should have written instead. Write the hint that best equips the tutor to spot and correct the student's
mistakes. You decide what it contains, for example the key idea or lemma, the plan of attack, the traps a student is
likely to fall into, or intermediate results, but it must NOT reveal the final answer: do not state the final answer
anywhere, do not write \boxed{}, do not write 'the answer is' or 'final answer', and stop any worked steps before the
last computation that produces the final result. Be precise and correct. Keep the hint under 1000 words.
Output format (nothing before, between, or after the two blocks; no other commentary):
<problem>
...problem statement...
</problem>
<hint>
...hint for the tutor...
</hint>

[user]
Generate one new, challenging mathematical problem and its tutor hint now.
```

Line breaks inside the paragraphs are added here for reading; in the prompt each of the two PART paragraphs is one
line.

</details>

**GRPO.**
- 8 prompts (rows of the train file) x 8 samples per step and one update per step, for 30 steps.
- lr 1e-6, entropy bonus 0.01, low-variance KL loss 0.02, PPO clip 0.2.
- Generator sampling: T 1.0, up to 3072 tokens.
- One 8-GPU node: the actor on 4 GPUs and the reward worker on the other 4. A checkpoint is saved every 5 steps.

**The reward** (`opse/generator/reward_worker.py`, logic in `opsdcons.py`, every setting in
`configs/generator_rl.env`). The frozen base model M plays both the student and the teacher. For each generated
(q, h) the reward goes through six steps.

1. **Format and question gates** (failing any of them gives R = 0):
   - the generator's output is not truncated, and q and h parse;
   - the problem is 20-3000 characters and contains no `<think>`;
   - it is not a proof question ("prove", "show that", ...);
   - it is not a multi-part question (two or more question marks or numbered sub-questions);
   - the hint is 16-1536 tokens;
   - the hint does not leak the answer (`hint_answer_gate`: `\boxed`, "final answer", "answer is/equals/...",
     "answer:"/"answer =").
2. **Sampling.** M answers each problem in two groups, with T 1.0, top_p 0.95, top_k 20 and up to 8192 tokens:
   - 10 **student** samples see only the problem, in the benchmark prompt:
     `"{q}\n\nPlease reason step by step, and put your final answer within \boxed{}."`
   - 10 **teacher** samples see the problem and the hint, in E2-OPSD's teacher template: `Problem: q`, "Here is a
     reference solution to this problem:", h between `=== Reference Solution Begin/End ===`, a transition sentence
     and the boxed instruction.

   Answers are the last `\boxed{}`; a truncated sample has no answer. Answers are clustered by mathruler equivalence.
3. **Consistency gate.** Let n_S, n_T be the finished (untruncated) samples of each group, c_T the size of the
   teacher's largest answer cluster (answer a_T; a tie goes to the answer the student gives most often), c_S the number
   of student samples equivalent to a_T, and c_S^max the size of the student's largest cluster. The gate requires all
   of:
   - n_S, n_T >= 8 (at most 20% truncated);
   - c_S^max >= 2;
   - c_T / n_T > c_S^max / n_S: the teacher is more consistent than the student.
4. **Same-answer gate.** c_S >= 1 and c_S = c_S^max: the teacher's majority answer a_T is also (one of) the student's
   majority answer(s). The hint may make the student's answer more certain, but it may not change it.
5. **Score: A2D**, Ask-to-Distill's student-teacher divergence. It is computed only for rows that pass steps 3 and 4.
   The first 4 finished student rollouts of at least 10 tokens are teacher-forced under both prompts, and per token:
   ```
   U_t   = top16(p_S) ∪ top16(p_T)
   δ_t   = KL(p̃_T ‖ p̃_S)              p̃ = renormalised on U_t
   ω_t   = Σ_{v ∈ top16(p_S)} p_T(v)
   A2D   = mean over rollouts of mean_t δ_t · ω_t
   ```
6. **Anti-collapse.**
   ```
   R = 1[gates 1, 3, 4] · A2D · max(0, 1 − share) · (1 − nov)
   ```
   - `share`: within a group of 8 rows, problems are clustered by embedding (average linkage, cosine distance 0.1).
     `share` is the fraction of the group in this problem's cluster.
   - `nov`: the fraction of the last 256 valid problems of this reward rank with cosine similarity >= 0.9 to this one.

The reward is very sparse: most generated rows get R = 0, throughout training.

**Products.**
- `$CKPT_DIR/<exp>/global_step_{5,10,..,30}`.
- The reward dump `$GEN_OUT/<exp>/genrl_dump.jsonl.r<rank>`, with one line per scored row: gates, answer counts,
  A2D, share, novelty, R.

Only the paper's full reward is implemented; the reward ablations of the paper are not part of this repository.

### Stage 2a: harvest

```bash
bash scripts/stage2_harvest.sh                       # 8 shards x 6000 on GPUs 0-7, from $CKPT_DIR/e2hN_i4
```

1. The step-30 FSDP checkpoint is merged to Hugging Face format once (`scripts/merge_generator.sh` writes
   `$CKPT_DIR/<exp>/eval_hf/step30`; this needs more than 24 GB of CPU memory).
2. Each GPU samples one shard of 6000 requests (`python -m opse.bank.harvest`), all with the generator's fixed
   prompt of stage 1:
   - request j of shard s has seed `1000003·s + j`, so no two requests of a harvest share a seed;
   - sampling: T 1.0, top_p 1.0, up to 3072 tokens.
3. A sample is kept only if it passes the reward's step-1 gates (the same code and settings, read from
   `configs/generator_rl.env`) and is not truncated.

Products: `$GEN_OUT/<exp>/harvest/step30_n6000_s<k>.jsonl` and `.stats.json`. The `.stats.json` is written last and
marks a finished shard.

### Stage 2b: bank

```bash
bash scripts/stage2_bank.sh                          # e2hN_i4 harvest -> bank hN30_i4 -> parquet syn_hN_i4
```

1. **Dedup** (`opse.bank.build_bank`, generator env, 1 GPU):
   - greedy dedup in shard order: the first occurrence of a problem is kept, with its hint;
   - first Qwen3-Embedding-4B cosine >= 0.95, then token-set Jaccard > 0.7;
   - at most 12,000 rows are kept.

   Output `$DATA_DIR/banks/<bank>.raw.jsonl`.
2. **Simple filters** (`opse.bank.simple_filter`, the Ask-to-Distill `comp_filter` + `strong_filter`).
   - A problem is rejected for: bad format; length outside 80-2000 characters; an answer inside the problem
     (`answer:` / `\boxed`); multiple problems; references to figures; not ending in a question or a period; no
     question word; unbalanced brackets or `$`; leftover meta-commentary; Jaccard > 0.7 to an earlier problem.
   - Trailing meta-commentary is trimmed.
   - A hint is rejected only for `<think>` or token loops.

   Output `$DATA_DIR/banks/<bank>.jsonl` and `.simple_filter.json` (the reasons).
3. **Parquet** (`opse.bank.build_parquet`) → `$DATA_DIR/verl/<ds>/train.parquet`.
   - The problem goes in the prompt and the hint in `extra_info.solution`; `ground_truth` is empty.
   - `data_source` is the dataset name, which must start with `syn_`. That prefix tells the selection and distillation
     code to give the student the benchmark prompt.

Safeguard: if fewer than 2,200 rows survive (`MIN_ROWS`), shards 8-15 are harvested and the bank is rebuilt. No run of
this recipe has needed it.

### Stage 3: selection

```bash
bash scripts/stage3_select.sh                        # bank syn_hN_i4 -> scores $OUT_DIR/filt/score_kl_hN -> syn_hN
KL_TOKENS=all TAG=hN_full NAME=syn_hN_full bash scripts/stage3_select.sh   # KL over the full responses instead
STAGES=pick bash scripts/stage3_select.sh            # CPU only: (re-)pick from complete scores
```

The selection keeps the rows on which the hint changes the base model's next-token distribution the least, by
default measured at the start of the student's answer (its first 512 tokens; `KL_TOKENS=0` uses the full responses).
One GPU pass scores every row with the base model, using the student and teacher
prompts of the reward; a CPU step picks the rows.

1. **KL on short student samples** (`python -m opse.select.score_kl`):
   - Each row gets 4 student samples with the stage-4 rollout sampling (T 1.0, top_p 0.95, top_k 20; sample j of row
     i has seed `1000·i + j`).
   - By default each sample is **generated for only 512 tokens** (`KL_TOKENS` / `--kl_tokens`, default 512: vLLM
     `max_tokens` = 512, `max_model_len` = 2,560 + 512), so the pass is cheap.
   - Each sample is teacher-forced with an HF copy of the model, once under the student prompt and once under the
     hinted teacher prompt. Its score is the mean over its tokens of the per-token KL δ_t of the reward (top-16
     supports, stage 1, step 5): KL(p̃_T ‖ p̃_S) on the union of both top-16 sets, renormalised.
   - A sample counts if it has at least 2 tokens, whether it ended at EOS before 512 tokens or was cut at 512. The row's
     KL is the mean over its samples; a row without any counting sample has no KL and is never selected.
   - **Full responses** (`KL_TOKENS=0`, or `KL_TOKENS=all` in the scripts; `--kl_tokens 0`): the samples are generated
     up to 16,384 tokens (`--max_s`) and the KL is averaged over every response token. Only finished samples count:
     a response cut at 16,384 tokens does not.
   - The pass is split into 48 shards of one GPU each (`--nshards 48`, 128 rows per generate call; 24 for full
     responses), and a shard resumes row by row. Every score line records the K it was scored with (`kl_tokens`, 0 =
     full responses). A shard file scored with another K is refused, so each K needs its own score dir (`TAG` /
     `KL_DIR`).
   - Scores go to `$OUT_DIR/filt/score_kl_<TAG>/shard<i>.jsonl` (default `TAG` `hN`), one line per row:
     `{"row", "kl_tokens", "n_fin", "n_trunc", "lens"}` and, when `n_fin` > 0, `{"kl", "kl_each"}` (`n_fin`: counting
     samples; `n_trunc`: samples cut at the budget; `lens`: the token count of each sample; `kl_each`: the KL of each
     counting sample).
2. **Pick** (`python -m opse.select.pick --kl <score dir>`): the **1,600 rows with the smallest KL** (ties: bank
   order), written in bank order to `$DATA_DIR/verl/<name>/{train.parquet,rows.txt}`. `pick` refuses a score dir that
   mixes values of `kl_tokens`, and with `--kl_tokens K` (which `stage3_select.sh` passes from `KL_TOKENS`, also for
   `STAGES=pick`) one scored with another K. If `rows.txt` already exists, `stage3_select.sh` does not overwrite it: it picks again
   into a temp dir and prints `REPRODUCED` or `DIFFERS`.

| | |
|---|---|
| student samples per row | 4, stage-4 rollout sampling (T 1.0, top_p 0.95, top_k 20), fixed per-request seeds |
| tokens per sample K | 512 tokens, the only ones generated (`KL_TOKENS` / `--kl_tokens`); `0` / `all` = full responses up to 16,384 tokens, where a sample cut at that budget does not count |
| counting sample | >= 2 tokens |
| score | per-token KL δ_t of the reward (top-16 union, renormalised), mean over tokens, then over samples |
| kept | the 1,600 smallest KL (`--n_keep`) |
| sharding | 48 shards (`NSH`; keep it: engine seeds and batching depend on it) |

With K = 512 at most 512 tokens per sample are generated and teacher-forced, a small fraction of a full response, so
a shard takes minutes (an estimate, not measured). K = 0 (full responses) costs ~0.8 h per shard on one A100.

The generator is rewarded for *large* A2D after its gates; among the problems it writes, the selection keeps those with
the *smallest* KL.

A rerun of the GPU pass gives a statistically equivalent selection, not the same one bit for bit, because vLLM is not
batch-invariant.

### Stage 4: on-policy self-distillation

```bash
bash scripts/stage4_distill.sh                       # OPSD (default): run syn_opsd_hN on syn_hN, 200 optimizer steps on one 8-GPU node
DISTILL_METHOD=ead bash scripts/stage4_distill.sh    # EAD: run syn_ead_hN
DISTILL_METHOD=eopd bash scripts/stage4_distill.sh   # OPSD + EOPD: run syn_eopd_hN
DRY_RUN=1 DISTILL_METHOD=eopd bash scripts/stage4_distill.sh   # render the config, print the commands; run nothing
```

`DISTILL_METHOD` selects the loss: `opsd` (default), `ead` or `eopd`; any other value exits 2. All three methods are
E2-OPSD's implementations, run on the same data with the same settings. Only the loss settings differ: the shared
settings are in `configs/distill_qwen3_4b_instruct.yaml`, and the loss settings of each method are in
`configs/distill_methods/<method>.yaml`. `stage4_distill.sh` joins the two files (a key set in both is an error) into
`$OUT_DIR/<run>/distill_config.yaml`. `RUN` and `TRAIN_DATASET` (defaults `syn_<method>_hN`, `syn_hN`) name the run
and its training set. One entry point, `python -m opse.distill.train`, trains all three methods; the method is
veRL's policy loss (`opsd`, `e2opsd` or `eopd`).

A run keeps the method it was started with. `stage4_distill.sh` writes it to `$OUT_DIR/<run>/distill_method` at the
first start and refuses (exit 2) to continue the run with another `DISTILL_METHOD`.

**Roles** (all methods).
- **Student:** the trained model π_θ. It sees only the benchmark prompt of the problem and rolls out on-policy.
- **Teacher:** the frozen initial model. It sees `Problem: q`, the hint framed as a reference solution, and the boxed
  instruction (`privileged_text_mode: solution_only`). It scores the student's rollouts by teacher forcing, at
  temperature 1.0.
- The teacher's prompt + response budget is 18,432 tokens; on overflow its prompt is truncated from the left.
- The synthetic problems have no answers, so there is no reward term: the loss is pure distillation.

**Losses.** Notation, per response token t of a student rollout y: p_S = π_θ(· | x, y<t) and p_T = the teacher's
distribution under the hinted prompt; H_S, H_T their full-vocabulary entropies (no gradient); π_old the student that
sampled the round (the round's 5 optimizer steps update π_θ away from it). "mean_t" is the mean over the response
tokens of a micro-batch. Gradients flow only through the student's log-probabilities. No rollout importance weights
enter any of the losses (see "rollout correction" below).

1. **OPSD** (`DISTILL_METHOD=opsd`, default; policy loss `opsd`, `opse/distill/opsd_loss.py`).
   - Support: the teacher's top-100 tokens at position t plus one tail bucket with the remaining mass. The student's
     log-probabilities are gathered on the same ids, so both p̄_S and p̄_T are distributions over 101 buckets.
   - Forward KL with every entry clipped at c = 0.05 before the sum (β = 0 of the generalised JSD):
     ```
     FKL_t = Σ_b min(c, p̄_T(b) · (log p̄_T(b) − log p̄_S(b)))
     L     = mean_t  FKL_t
     ```
2. **EAD** (`DISTILL_METHOD=ead`; policy loss `e2opsd`, `opse/distill/ead_loss.py`): E2-OPSD's entropy-aware
   distillation without exemplar retrieval. OPSD's support and per-entry clip, plus:
   - **BER (bidirectional entropy routing).** g_t = H_S − H_T. If g_t > 0 (the student is less certain) the token
     gets the reverse KL, otherwise the forward KL:
     `RKL_t = Σ_b min(c, p̄_S(b) · (log p̄_S(b) − log p̄_T(b)))`, `D_t = RKL_t if g_t > 0 else FKL_t`.
   - **AGD (adaptive gap damping).** The routed KL is weighted by a_t = g_t² / (g_t² + rms²), where rms is the root
     mean square of g over the micro-batch, all-reduced over data-parallel ranks.
     ```
     L = mean_t  a_t · D_t
     ```
3. **OPSD + EOPD** (`DISTILL_METHOD=eopd`; policy loss `eopd`, `opse/distill/eopd_loss.py`): E2-OPSD's port of
   EOPD to the frozen self-teacher. A sampled reverse KL as a PPO-clipped policy gradient, plus a forward KL on the
   teacher's renormalised top-16 at the tokens where the teacher is uncertain:
   ```
   A_t = log p_T(y_t) − log π_old(y_t)                (no gradient)
   r_t = π_θ(y_t) / π_old(y_t)
   L_R = mean_t  max(−A_t · r_t, −A_t · clip(r_t, 1 − 0.2, 1 + 0.2))
   q_t(v) = p_T(v) / Σ_{u ∈ top16(p_T)} p_T(u)          for v in the teacher's top-16
   L_F = mean_t  1[H_T ≥ 0.8] · Σ_v q_t(v) · (log q_t(v) − log p_S(v))
   L   = L_R + 1.0 · L_F
   ```
   No tail bucket and no per-entry clip; the student's top-16 log-probabilities are not renormalised. The clip
   ratios are the actor's (0.2 / 0.2), the threshold τ = 0.8 is `eopd_entropy_threshold` and the coefficient 1.0 is
   `eopd_fkl_coef`.

| loss settings (`configs/distill_methods/`) | `opsd.yaml` (default) | `ead.yaml` | `eopd.yaml` |
|---|---|---|---|
| policy loss (`method`) | `opsd` | `e2opsd` | `eopd` |
| teacher support (`top_k_distill`, `distill_add_tail`) | top-100 + tail | top-100 + tail | top-16, renormalised |
| per-entry clip (`jsd_token_clip`) | 0.05 | 0.05 | – (0.0) |
| divergence | forward KL (`beta` 0.0) | forward / reverse KL by the sign of H_S − H_T, AGD weight | PPO-clipped sampled reverse KL + entropy-gated forward KL |
| EOPD keys | – | – | `eopd_entropy_threshold` 0.8, `eopd_fkl_coef` 1.0, `teacher_temperature` 1.0 |
| teacher (`teacher_mode`) | frozen initial model | frozen initial model | frozen initial model |
| E2-OPSD release config (Qwen3-1.7B; same loss keys here) | `configs/release/qwen3_1_7b_thinking/opsd.yaml` | `configs/release/qwen3_1_7b_thinking/e2opsd.yaml`, without exemplar retrieval | `configs/release/qwen3_1_7b_thinking/eopd.yaml` |

`beta`, `jsd_token_clip` and `distill_add_tail` in `eopd.yaml` are read by no EOPD code; they are kept as in E2-OPSD's
config.

**Shared hyperparameters** (`configs/distill_qwen3_4b_instruct.yaml`).

| | |
|---|---|
| batch | 160 prompts x 8 rollouts per round; mini-batch 32 → 5 optimizer steps per round |
| length | 200 optimizer steps = 40 rounds; the 1,600 rows are read in order, one pass per 50 steps |
| optimiser | lr 1e-6, warmup 5 steps then constant, weight decay 0.01, grad clip 0.1 |
| rollout | T 1.0, top_p 0.95, top_k 20, prompt <= 2048, response <= 16,384 tokens |
| rollout correction | none. The config sets `rollout_is: token` / `rollout_is_threshold: 2.0` (as the reported runs did), but veRL computes these weights only from rollout log-probs, which the rollout does not return (`actor_rollout_ref.rollout.calculate_log_probs` stays false), so no weights are applied |
| reference KL | off (`use_kl_loss: false`; its coefficient is 0 for every method) |
| memory | vLLM 0.5 of each GPU, sleep mode off, actor micro-batches packed to 18,432 tokens |

Keep `actor_max_token_len_per_gpu` at 18,432. It is also the teacher's token budget, and for EAD, whose rms is computed
per micro-batch, it changes the loss scale, not only memory use.

**Checkpoints** (all methods). `save_best_only` keeps only step 5 and the latest FSDP checkpoint (model, optimizer and
dataloader state). `scripts/merge_watch.sh` therefore runs next to training and converts steps 10, 20, .., 200 to
`$OUT_DIR/<run>/hf/step-N` (marked by `.merged`). `stage4_distill.sh` starts it, and also handles resume (up to 3
launches per call) and a private Ray head. The head listens on `DISTILL_RAY_PORT` (default 21000 + a hash of the run
name mod 3000); set it if two runs on one machine clash.

Two launch settings of E2-OPSD's EOPD are not used, because they change only what is written and computed, not the loss:
- E2-OPSD's EOPD entry keeps only the best-validation checkpoint as a Hugging Face export (`save_contents [hf_model]`).
  That cannot resume, leaves nothing for `merge_watch.sh`, and needs in-training validation, which this recipe does not
  run. Here EOPD saves the same full checkpoints as the other two methods.
- Its launcher leaves the reference-policy KL term on for EOPD with coefficient 0. That term adds exactly 0 to the loss,
  so here it is off for every method, as E2-OPSD's 4B launcher does for OPSD and EAD.

Output: `$OUT_DIR/<run>/{distill_method, distill_config.yaml, ckpt/ (train_log.txt, metrics.jsonl, tensorboard_log/,
hydra/), hf/step-N/}`. Ray and the trainer run with `$OUT_DIR/<run>` as their working directory, so nothing is written
next to the code. To see the resolved Hydra config on the CPU, pass the command that `RUN_VERL_DRY_RUN=1 bash
scripts/lib/run_verl.sh <distill_config.yaml>` prints, without `python3 -m opse.distill.train`, to
`python -m opse.distill.train <overrides> --cfg job` (in the distillation env, with
`PYTHONPATH=$OPSE_ROOT:$VERL_DISTILL`).

## Time and resources

Measured on 8 x A100-80GB.

| Stage | Wall time | GPU-h | Notes |
|---|---|---|---|
| 1 generator RL | ~4 h (30 steps x ~7.7 min) | ~31 | 6 checkpoints x ~47 GB |
| 2a+2b harvest + bank | ~1 h | ~8 | includes the step-30 merge |
| 3 selection | small next to stage 4 (estimate; mostly loading vLLM and the HF model per shard) | a few (estimate) | `KL_TOKENS=512`: at most 512 generated tokens per sample. Full responses (`KL_TOKENS=0`): ~0.8 h per shard on one GPU, ~6 h on 8 GPUs, ~40 GPU-h |
| 4 distillation | ~22 h (40 rounds x ~33 min; measured with EAD) | ~180 | 2 FSDP checkpoints x ~23 GB + ~8 GB per merged step |
| 5 evaluation | ~26-28 h for AMC23 on 20 steps, then ~10 h for the test sets of the selected step; the base model ~10 h (once) | ~210 + ~50; base ~60 | per cell on one GPU: AMC23 ~3.5 h, AIME ~5 h, HMMT25 ~6.5 h. `EVAL_SCOPE=all` (the four benchmarks on every step) costs ~60 GPU-h per step |

The whole recipe (stages 1-4) takes about 28 h on one 8-GPU node. The evaluation adds ~320 GPU-h, about 2 days on 8
GPUs: AMC23 on the default 20 checkpoints (~210 GPU-h), the test sets on the selected one (~50 GPU-h) and the base
model once (~60 GPU-h). Downloading the models and the eval sets takes minutes. The stage-4
time was measured with EAD. OPSD and OPSD + EOPD run the same rollouts and the same teacher and student forwards, so a
similar time is expected, but it was not measured.

About 9-19% of 38k answers keep looping after their `\boxed{}` until the 38,912-token limit. These answers take 75-88%
of the evaluation compute.
