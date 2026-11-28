# Modifications to veRL

This directory is a modified copy of [veRL](https://github.com/volcengine/verl)
at commit [`59f53cc4c92dee9609701bbb10d71238bd9ca86e`](https://github.com/volcengine/verl/commit/59f53cc4c92dee9609701bbb10d71238bd9ca86e),
licensed under the Apache License 2.0 (see [LICENSE](LICENSE) and [Notice.txt](Notice.txt)).
Modules not used by E²-OPSD, together with tests, examples and docs, were removed.

## Modified files

Each modified file carries the notice
`Modified by the E2-OPSD authors, 2026; see third_party/verl/MODIFICATIONS.md.`
The path `third_party/verl` in these notices is the E²-OPSD repository's layout; in OPSE the same directory
is `third_party/verl_distill`, and the file it names is this one.

- `pyproject.toml`
- `requirements.txt`
- `setup.py`
- `verl/experimental/agent_loop/agent_loop.py`
- `verl/experimental/agent_loop/single_turn_agent_loop.py`
- `verl/trainer/config/actor/actor.yaml`
- `verl/trainer/config/data/legacy_data.yaml`
- `verl/trainer/config/ppo_trainer.yaml`
- `verl/trainer/main_ppo.py`
- `verl/trainer/ppo/core_algos.py`
- `verl/trainer/ppo/ray_trainer.py`
- `verl/utils/chat_template.py`
- `verl/utils/dataset/rl_dataset.py`
- `verl/utils/model.py`
- `verl/utils/torch_functional.py`
- `verl/utils/tracking.py`
- `verl/workers/actor/dp_actor.py`
- `verl/workers/config/actor.py`
- `verl/workers/config/rollout.py`
- `verl/workers/engine_workers.py`
- `verl/workers/fsdp_workers.py`
- `verl/workers/rollout/vllm_rollout/vllm_async_server.py`
- `verl/workers/rollout/vllm_rollout/vllm_rollout.py`
- `verl/workers/utils/losses.py`

## Added files

- `verl/utils/canonical_eval.py`
- `verl/utils/reproducibility.py`

## OPSE modifications

This copy is the E²-OPSD fork above, vendored into OPSE as `third_party/verl_distill`. OPSE changed two
files; each carries the additional notice
`Modified by the OPSE authors, 2026; see third_party/verl_distill/MODIFICATIONS.md.`

- `verl/trainer/ppo/core_algos.py`: the three policy losses of OPSE's stage 4 delegate their loss math to
  `opse.distill`, imported lazily inside each function (the other policy losses work without the package):
  - `opsd` (`compute_policy_loss_opsd`, OPSD): top-k + tail support, generalized JSD with the per-element clip, IS
    weights and token mean in `opse.distill.opsd_loss`;
  - `e2opsd` (`compute_policy_loss_e2opsd`, EAD): the support from `opse.distill.opsd_loss`, then per-element
    clipped forward / reverse KL, BER routing, AGD weighting and token mean in `opse.distill.ead_loss`;
  - `eopd` (`compute_policy_loss_eopd`, OPSD + EOPD): the clipped sampled reverse KL, the entropy-gated top-k forward
    KL and the metrics in `opse.distill.eopd_loss`.

  Config reading, the dense top-k fallbacks, OPSD's non-full-logit branch and the OPSD / EAD metrics stay here.
  Losses, metrics and gradients are bit-identical to the original inline code (`tests/test_distill_opsd_loss.py`,
  `tests/test_distill_ead_loss.py`, `tests/test_distill_eopd_loss.py`).
- `verl/utils/dataset/rl_dataset.py`: the OPSD math prompts are imported from `opse.common.prompts` instead of
  the E²-OPSD repository's `src.opsd_format` (same functions). The import is now mandatory: the original silently
  kept the stored prompts when it failed, which would change the benchmark prompts.
