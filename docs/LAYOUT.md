# Repository layout

```
opse/                          the Python package (all method code)
  cli.py, __main__.py          the `opse` command: one subcommand per stage (`python -m opse`)
  common/                      shared by several stages
    prompts.py                 student (benchmark) and teacher (problem + reference solution) prompts, answer extraction
    qh_format.py               the generator's prompts, <problem>/<hint> parsing, question / hint / answer-leak gates
    answers.py                 \boxed{} extraction, mathruler equivalence, answer clustering and voting
    divergence.py              per-token delta_t (top-16 union KL) and omega_t: the reward's A2D, the selection's KL
    embedding.py               Qwen3-Embedding-4B: embeddings, diversity clusters, greedy dedup
    text.py                    normalisation, Jaccard, <think> stripping
  generator/                   stage 1
    reward_worker.py           the veRL reward worker: samples the frozen model, computes the reward
    opsdcons.py                the reward logic (gates, A2D, diversity, novelty) as pure functions
    solver_engine.py           the reward's vLLM engine
    main.py                    veRL PPO entry point that swaps in the reward worker
    build_prompts.py           builds the generator's train file prompts/GENRL_HINT_NOANS.parquet from qh_format.py
    rule_reward.py             placeholder rule reward (veRL requires one; the worker's score is the reward)
  bank/                        stage 2: harvest.py, build_bank.py, simple_filter.py, build_parquet.py,
                               ask2distill/ (vendored Ask-to-Distill question filters)
  select/                      stage 3: score_kl.py (KL on 512-token student samples), pick.py, common.py
  distill/                     stage 4
    opsd_loss.py               the OPSD loss (forward KL over teacher top-100 + tail, clip 0.05); its support is shared
    ead_loss.py                the EAD loss (BER routing + AGD weighting on OPSD's support)
    eopd_loss.py               the OPSD + EOPD loss (clipped sampled reverse KL + entropy-gated top-16 forward KL)
    teacher.py                 teacher inputs: prompt with the hint, left truncation to the token budget
    train.py                   veRL entry point of the three methods, with the self-distillation hooks
    reward.py                  answer grader used by the evaluation
  eval/                        stage 5: table.py (results table), compact.py, manifest.py (seed manifest check),
                               seed_manifest.json (the reference eval protocol's hashes; no data)
scripts/
  run_pipeline.sh              the whole recipe on one 8-GPU machine (resumable)
  stage1_generator_rl.sh  stage2_harvest.sh  stage2_bank.sh  stage3_select.sh  stage4_distill.sh  stage5_eval.sh
  merge_generator.sh  merge_watch.sh   FSDP -> Hugging Face checkpoint conversion
  lib/                         run_verl.sh (stage-4 / eval launcher), distill_env.sh, eval_cell.sh (one eval cell),
                               common.sh (checkpoint, lock and run-method helpers)
  setup/                       setup_gen_env.sh, setup_distill_env.sh, download_models.sh, download_eval_data.py
  contamination_check.py       n-gram overlap of selected training problems and hints with the 173 eval questions
configs/
  generator_rl.env             every setting of the generator reward (stage 1 and the harvest gates)
  distill_qwen3_4b_instruct.yaml  stage-4 settings shared by the three methods
  distill_methods/             the loss settings of each method: opsd.yaml (default), ead.yaml, eopd.yaml
  eval_qwen3_4b_instruct.yaml  38k evaluation (stage 5)
  models.txt                   model ids and pinned revisions
third_party/
  verl_generator/              veRL 0.7.0.dev0 copy, used by stage 1
  verl_distill/                the E2-OPSD fork of veRL 0.8.0.dev0, used by stages 3-5 (MODIFICATIONS.md)
data/                          README.md only: the default DATA_DIR, where download_eval_data.py puts the eval sets and
                               the pipeline writes its datasets (data/README.md)
tests/                         CPU tests (docs/TESTS.md)
docs/                          the documentation (README, Repository Layout)
assets/                        the overview figure of the README
requirements/                  gen.txt, distill_overlay.txt, frozen/ (exact environments of the original run)
env.sh                         paths and environment activation; site settings go in env.local.sh
env.local.sh.example           template of env.local.sh (not tracked)
pyproject.toml                 package metadata and the `opse` entry point (editable install only)
README.md                      overview, quick start, results
LICENSE, NOTICE, licenses/     the MIT license of this code, third-party notices and licenses
.gitignore                     the run directories of env.sh and everything under data/ except its README
```

The tests (`tests/`): one module per area, `test_<area>_<topic>.py` (generator, bank, select, distill, eval,
pipeline), plus `test_cli.py` for the `opse` command; `_ref_data.py` and `_gen_helpers.py` locate the optional
reference code and data (docs/TESTS.md).

Neither veRL copy is installed. Each job puts exactly one of them first on `PYTHONPATH`, together with the repository
root: `$VERL_GENERATOR:$OPSE_ROOT` for stage 1, and `$OPSE_ROOT:$VERL_DISTILL` for stages 3-5. The paths are
exported before `ray start`, so Ray workers import the same trees.
