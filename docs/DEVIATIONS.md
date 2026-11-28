# Implementation notes and known behaviours

Implementation details that a reader of the paper might not expect, what this repository leaves out, and behaviours
of the recipe kept on purpose.

## Implementation notes

1. **No rollout importance sampling.** `configs/distill_qwen3_4b_instruct.yaml` sets `rollout_is: token` and
   `rollout_is_threshold: 2.0`, as the reported runs did, but veRL computes these weights only from rollout
   log-probs, which the rollout does not return (`actor_rollout_ref.rollout.calculate_log_probs` stays false). No
   importance weights reach any of the three losses, in this code as in the reported runs.
2. **Teacher inputs keep every valid response token.** The teacher scores the student's response under the hinted
   prompt; the packed teacher row keeps exactly the tokens that veRL's `response_mask` marks valid
   (`opse/distill/teacher.py`). The original code, which produced the reported runs, removed every token equal to the
   pad id. For Qwen3-4B-Instruct-2507 the pad token `<|endoftext|>` is also a stop token, and the actor aligns teacher
   and student positions from the end of the valid response, so in a row that contains `<|endoftext|>` every teacher
   target was shifted by one position. This release fixes that, so stage 4 differs from the reported runs on such
   rows (rows that stop on `<|im_end|>`, the usual stop token, are unchanged). How often such rows occurred in the
   reported runs was not measured.
3. **The synthesizer is called the generator in the code** (`opse/generator/`, `stage1_generator_rl.sh`); its
   reward is described term by term in docs/PIPELINE.md (stage 1).
4. **Checkpoint selection and evaluation cost.** The reported checkpoint follows the paper's rule (the highest AMC23
   score among every 10th step). By default only AMC23 is evaluated on every step and the test sets AIME24, AIME25
   and HMMT25 only on the selected step; the paper evaluated every intermediate checkpoint on all four benchmarks,
   which `EVAL_SCOPE=all` reproduces (docs/EVALUATION.md). The selected checkpoint and its reported numbers are the
   same either way.

## Not included

The repository contains one round of the method for Qwen3-4B-Instruct-2507 with the three distillation losses
(OPSD, EAD, OPSD + EOPD). It does not contain:

- the reward ablations of the paper (only the full reward is implemented);
- the multi-round (iterative) training. A next round starts from the checkpoint chosen by the AMC23 rule, which
  becomes both the new base model and the new synthesizer initialisation (the paper's Section 3);
- the pass@k / maj@k analysis with 256 samples per problem (the evaluation here draws 16 per seed);
- the baselines (OPSD and GRPO on DeepMath, R-Zero, G-Zero) and the OLMo-3-7B and Ministral-3-8B runs.

## Known behaviours of the recipe

These properties of the code are kept on purpose, because changing them would change the results:

1. **The diversity groups are not GRPO groups.** veRL's `balance_batch` (on by default) reorders the batch by length
   before the reward is computed. So each group of 8 rows that `share` clusters mixes samples of different train rows
   (GRPO groups), interleaved by length, not the 8 samples of one row. Rows rejected by gate 1 also take part in the
   clustering. `share` >= 1/8, so the diversity factor is at most 0.875.
2. **The reward's novelty memory and step counter live in process memory.** They restart empty on a resume, and the
   dump then repeats step numbers.
3. **Reward and selection score differently.** The reward scores A2D (δ_t · ω_t) on the first 4 finished student
   rollouts of at least 10 tokens over their full length; the selection scores KL (δ_t alone) on 4 student samples
   generated for only K = 512 tokens, each with at least 2 tokens. δ_t is the same per-token quantity in both.
4. **The OPSD and EAD clip is per entry** (token x vocabulary bucket), not per token, so a single token's loss can be
   negative.
5. **Stage-4 rollout seeds** are hashed from (42, step, sample index, n, data source). A resumed run continues the
   same sequence because the dataloader state is restored.
6. **Answer equivalence quirk.** Two answers that both contain "no " are judged equal. This rule is in
   `opse/common/answers.py` (inherited from R-Zero's voting code) and is applied before mathruler.
7. **Teacher prompt left-truncation.** When the teacher's prompt + the student's response exceed 18,432 tokens, the
   teacher prompt is cut from the left, so the problem statement is lost first. This can only happen when a response
   is close to the 16,384-token limit.

The hint is not a solution. An external check of the 1,600 training problems of the reference run found that many of
them are ill-posed. The gain comes from the teacher having solution-like text in its context, combined with the
distillation loss, not from correct answers in the hints.
