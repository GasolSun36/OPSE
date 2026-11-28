# Tests

The tests run on the CPU (`python -m pytest -q tests`). Each module is compared with the code and the data of the original run. That reference code,
its intermediate artifacts and its synthetic data are not part of this repository, so the comparison tests skip unless
pointed at them; the self-contained tests always run. The variables the tests read:

| Variable | Points to |
|---|---|
| `BASE_MODEL` / `MODEL_DIR` | the Qwen3-4B-Instruct-2507 tokenizer (from `env.sh`) |
| `OO_ROOT` | the original research code (not included) |
| `HN_REWARD_DUMP_DIR` | the original stage-1 reward dump `genrl_dump.jsonl.r*` (not included) |
| `HN_HARVEST_DIR` | the original harvest shards `step30_n6000_s{0..7}.jsonl` + `.stats.json` (not included) |
| `E2_ROOT` | the E2-OPSD research checkout (not included): its configs and launcher (the OPSD and OPSD + EOPD launch comparisons), its unmodified veRL fork (the OPSD and EOPD loss comparisons), and the printed configs of the original EAD (`syn_ead_hN`) and OPSD (`syn_opsd_gA2`) runs |
| `E2_OUTPUTS` | the original EAD run's eval outputs (not included) |
| `OPSE_REF_DATA` | the reference run's data (not included), a dir laid out as `prompts/GENRL_HINT_NOANS.parquet`, `banks/hN30_i4{.raw,}.jsonl` (+ `.simple_filter.json`), `verl/syn_hN_i4/train.parquet`, `filt/score_kl_hN/shard<i>.jsonl` (scored with `kl_tokens` 10), `verl/syn_hN/{train.parquet,rows.txt}`, the eval sets `verl/{amc23,aime24,aime25,hmmt25,amc23+aime24+aime25+hmmt25}/val.parquet`, and the original run's compacted evals `reference/{base_38k,hN_38k,seed_manifest}.json` (read through `EVAL_REF_DIR`). A test that needs one of these files skips when it is missing |

The tests that read the eval benchmarks take them from `$DATA_DIR/verl`, the repository's `data/verl` (where
`download_eval_data.py` puts them by default) or `$OPSE_REF_DATA/verl`, and skip when none holds them. The
launcher tests use placeholder files instead. `tests/test_eval_data_download.py` checks the download script offline
(conversion on small fixtures, and a rebuild from the downloaded files when available); it runs in either env.

```bash
source env.sh
# generator env
( eval "$GEN_ACTIVATE"; PYTHONPATH=$OPSE_ROOT:$VERL_GENERATOR python -m pytest -q tests/test_generator_*.py tests/test_bank_harvest.py tests/test_bank_build.py )
# distillation env
( eval "$DISTILL_ACTIVATE"; PYTHONPATH=$OPSE_ROOT:$VERL_DISTILL python -m pytest -q tests/test_bank_simple_filter.py tests/test_bank_parquet.py tests/test_select_*.py tests/test_distill_*.py tests/test_eval_*.py tests/test_pipeline_*.py tests/test_cli.py )
```

What they establish, with the reference code and data available:

| Area | Equivalence checked |
|---|---|
| generator | <ul><li>The reward worker gives byte-identical scores, metrics and dumps to the original over 5 hN steps (fake vLLM / LM, real tokenizer and graders), apart from the hint-leak gate metric, which the original did not log.</li><li>Replaying the original run's 2000-row reward dump reproduces every R.</li><li>`build_prompts` rebuilds the reference `GENRL_HINT_NOANS.parquet` byte for byte.</li></ul> |
| bank | <ul><li>The reference `hN30_i4.raw.jsonl`, `hN30_i4.jsonl` and `syn_hN_i4/train.parquet` are rebuilt byte for byte from the original harvest shards.</li><li>The harvest requests use the stage-1 prompt, and no seed repeats over 8 x 6000 requests.</li></ul> |
| selection | <ul><li>`KL_TOKENS=0`: the vLLM requests are those of the original full-response scorer, and every row's KL equals the original's mean per-token δ_t, also after resuming a cut shard.</li><li>`KL_TOKENS` > 0: the requests (max_tokens K, max_model_len 2560 + K) and every row's KL match the original scorer run with a K-token budget; samples ended by EOS before K and samples cut at K both count. Sample eligibility, the record fields and the refusal of mixed `kl_tokens` are also checked on a synthetic bank.</li><li>`pick` writes the same files as the original pick on the same KL values; on the reference scores it rewrites the reference `syn_hN` byte for byte, and `KL_TOKENS=10 STAGES=pick bash scripts/stage3_select.sh` reports `REPRODUCED` (the reference scores were made with `kl_tokens` 10).</li><li>`stage3_select.sh` passes `KL_TOKENS` (default 512, `all` = 0) to every shard and to `pick`, refuses a bad value, and `STAGES=pick` refuses scores made with another `KL_TOKENS`.</li></ul> |
| distillation | <ul><li>The losses, metrics and gradients are bit-identical to the fork's original code: OPSD vs `compute_policy_loss_opsd` (11 cases x 4 seeds: sparse top-k with and without tail, dense fallbacks, non-full-logit branch, β 0 / 1 / mixture, clip on / off), EAD vs `compute_policy_loss_e2opsd` (6 cases x 4 seeds, and with the data-parallel all-reduce), OPSD + EOPD vs `compute_policy_loss_eopd` (6 cases x 4 seeds, incl. bfloat16 inputs).</li><li>Student and teacher prompts match on all 1,600 reference training rows and 173 eval rows (the same for every method). The packed teacher input keeps exactly the valid response tokens (veRL's `response_mask`), including a stop token equal to the pad id, so teacher and student positions stay aligned. This is the one intended difference from the original teacher inputs, which removed every pad-id token (docs/DEVIATIONS.md); the equivalence test therefore uses responses without a pad id in the valid prefix.</li><li>For each method the resolved training config equals E2-OPSD's launch of the corresponding config (OPSD: `syn_opsd_gA2.yaml` on `syn_hN`; EAD: `syn_ead_hN.yaml`; OPSD + EOPD: the 4B port of the release `eopd.yaml`), except paths, logging names and dead switches, and for OPSD + EOPD the checkpoint format and the zero-weighted reference KL (docs/PIPELINE.md, stage 4). The EAD and OPSD configs also match the printed configs of the original `syn_ead_hN` and `syn_opsd_gA2` runs, and the three methods differ only in their loss keys.</li><li>`DRY_RUN=1 bash scripts/stage4_distill.sh` renders each method's config, refuses a bad `DISTILL_METHOD`, a key set in both config files, and a run started with another method (exit 2); `merge_watch.sh` without run names refuses a bad `DISTILL_METHOD` (exit 2).</li></ul> |
| evaluation | <ul><li>`download_eval_data.py` rebuilds the five eval files row for row from their two source files, verifies the content hashes and the seed manifest's per-benchmark hashes, and writes nothing when a file does not verify.</li><li>Without a base eval the table shows absolute scores only; with `$OUT_DIR/base/eval` it adds the paired differences.</li><li>Tables are byte-identical to the original, apart from the reference rows (the paper's) and the `selected` line; on the reference EAD curve the table selects step 200.</li><li>Re-grading the 8,304 stored responses of step 160 gives the same score as the original grader, row by row (both flip the same 35 stored 0s to 1).</li><li>The cell command matches the original 111-argument veRL command, plus the three arguments that keep its outputs in the run dir.</li><li>A cell started from the repository root writes nothing outside its output dir.</li><li>For every benchmark, a cell's (unused) veRL train file holds at least one train batch of 32 rows.</li><li>`EVAL_MODEL=<dir> bash scripts/stage5_eval.sh released 160`, with its cells stubbed by the original step-160 outputs and the original base eval in `$OUT_DIR/base/eval`, prints the reference row (60.7, +5.1 ± 1.0).</li><li>`stage5_eval.sh RUN` evaluates AMC23 on every step first and the test sets only on the step with the highest AMC23 (an exact tie: the earlier step); the table shows the other steps as AMC23-only rows and names the selected step (stub cells, no GPU).</li><li>A cell, `stage5_eval.sh` and `stage4_distill.sh` exit 2 without the eval sets (dry runs only report them).</li></ul> |
| pipeline | <ul><li>`DRY_RUN=1 bash scripts/run_pipeline.sh` from a `DATA_DIR` holding only the eval sets plans stages 1-4 and exits 0, with the KL selection on 512-token samples and OPSD as stage 4; with the bank parquet or the training set already there it skips the stages that made them. Without the eval sets a real run exits 2 at start. `EVAL=local` evaluates the base model first (`EVAL_BASE=0` skips it). With a stub cell script (`tests/test_eval_scripts.py`, distillation env): base cells claimed by another live runner do not stop the steps' eval; the pipeline evaluates its steps and exits 1, and a rerun evaluates the base model and exits 0.</li><li>`DISTILL_METHOD=ead` / `eopd` plan the same stages 1-3 and their own stage-4 run; a bad value, or a run recorded with other settings, is refused (exit 2).</li><li>A second method of the same `TAG` reuses the selection only with the `KL_TOKENS` it was built with (its `selection_settings.txt`, or for a selection without one the other methods' run records and the `kl_tokens` of its scores); otherwise exit 2. While stages 1-3 still have to run, a live selection lock makes a second pipeline exit 1.</li><li>`KL_TOKENS=all` is recorded and passed on as 0; a bad value is refused (exit 2).</li><li>Stage 3 gets `KL_DIR`, `STAGES`, `SHARDS` and `NSH` explicitly, so values exported for a standalone stage-3 run do not leak in.</li></ul> |
| command line | <ul><li>Every `opse` subcommand runs an existing script; its flags become the script's environment variables, every other argument reaches the script unchanged and in order, and `--dry-run` sets `DRY_RUN=1` (or only prints the command for scripts without a dry run).</li><li>`opse run --method ead --eval local --dry-run` plans exactly what `DISTILL_METHOD=ead EVAL=local DRY_RUN=1 bash scripts/run_pipeline.sh` plans.</li></ul> |

GPU smoke tests (each runs in a few minutes to ~2.5 h):

```bash
GEN_TOTAL_STEPS=2 GEN_SAVE_FREQ=2 bash scripts/stage1_generator_rl.sh smoke
MODEL=$BASE_MODEL N=16 SHARDS=0 GEN_EXP=smoke bash scripts/stage2_harvest.sh
CUDA_VISIBLE_DEVICES=0 EVAL_PORT_KEY=741 MODEL=$BASE_MODEL OUT=$OUT_DIR/smoke/eval SEED=17 DS=aime24 bash scripts/lib/eval_cell.sh
# these read the bank parquet and the training set, so run them once stages 2b and 3 have written them
GPUS=0 SHARDS=0 STAGES=kl TAG=smoke bash scripts/stage3_select.sh
RUN=smoke_opsd TOTAL_STEPS=5 MERGE_STEPS=5 bash scripts/stage4_distill.sh                       # 5 steps + merge, per method
DISTILL_METHOD=ead RUN=smoke_ead TOTAL_STEPS=5 MERGE_STEPS=5 bash scripts/stage4_distill.sh
DISTILL_METHOD=eopd RUN=smoke_eopd TOTAL_STEPS=5 MERGE_STEPS=5 bash scripts/stage4_distill.sh
```
